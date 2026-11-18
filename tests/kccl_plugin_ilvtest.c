/**
 * kccl_plugin_ilvtest.c - test-only interleaved-device plugin (see the .h).
 * Host arenas stand in for device memory; the framework only ever sees
 * addresses in a PROT_NONE reservation.
 */

#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"
#include "kccl_plugin_ilvtest.h"
#include "kccl_test_half.h"

#define CH         ILVTEST_CHANNELS
#define WORD       ILVTEST_WORD
#define GRANULE    ILVTEST_GRANULE
#define MAX_DEV    8
#define MAX_ALLOCS 256
#define MAX_RANKS  64

/* A live allocation: its channel-0 offset and its bytes in each channel. */
typedef struct { size_t off, per_ch; } ilv_alloc_t;

typedef struct {
    uint8_t*    arena;                 /* CH * g_stride bytes: the device's memory */
    ilv_alloc_t allocs[MAX_ALLOCS];    /* sorted by off */
    int         nallocs;
} ilv_dev_t;

typedef struct kccl_memory_s {
    void*  ptr;            /* first field: the framework reads it */
    size_t size;
    int    registered;
} ilv_mem_t;

typedef struct kccl_channel_s {
    int peer_rank, local_rank;
} ilv_channel_t;

typedef struct kccl_semaphore_s {
    atomic_uint_fast64_t count[MAX_RANKS];   /* per sending rank */
} ilv_sem_t;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int       g_refs;
static size_t    g_stride;   /* bytes of one channel image; set once */
static uintptr_t g_va;       /* PROT_NONE: device d's addresses start at g_va + d * span */
static ilv_dev_t g_dev[MAX_DEV];
static __thread int tl_dev = -1;

static atomic_int g_errors;
static atomic_int g_reject_dtype = -1, g_reject_op = -1;
static struct {
    atomic_long put, get, mem_copy, reduce, signal, wait, alloc_device, alloc_host;
} g_cnt;

static size_t dev_span(void) { return (size_t)CH * g_stride; }

static kccl_result_t refuse(const char* what, const void* p, size_t len, const char* why) {
    atomic_fetch_add(&g_errors, 1);
    fprintf(stderr, "[ilvtest] %s refused: ptr=%p len=%zu: %s\n", what, p, len, why);
    return KCCL_ERR_INVALID_ARGUMENT;
}

/* Device of address p and its channel-0 offset, or -1. */
static int resolve(const void* p, size_t* off) {
    const uintptr_t a = (uintptr_t)p;
    if (!g_va || a < g_va || a >= g_va + (size_t)MAX_DEV * dev_span()) return -1;
    const size_t rel = a - g_va;
    *off = rel % dev_span();
    if (*off >= g_stride) return -1;   /* only channel-0 addresses are handed out */
    return (int)(rel / dev_span());
}

/* Host image of channel 0 for the len logical bytes at p, after checking they
 * are whole granules starting on a word inside one live allocation. */
static kccl_result_t check(const char* what, const void* p, size_t len, uint8_t** host) {
    size_t off;
    const int d = resolve(p, &off);
    if (d < 0) return refuse(what, p, len, "not a device address");
    if (len % GRANULE) return refuse(what, p, len, "length is not whole granules");
    if (off % WORD) return refuse(what, p, len, "not on a word boundary");

    int inside = 0;
    pthread_mutex_lock(&g_lock);
    const ilv_dev_t* dv = &g_dev[d];
    for (int i = 0; i < dv->nallocs; i++) {
        const ilv_alloc_t* al = &dv->allocs[i];
        if (off >= al->off && off < al->off + al->per_ch) {
            inside = off - al->off + len / CH <= al->per_ch;
            break;
        }
    }
    uint8_t* arena = dv->arena;
    pthread_mutex_unlock(&g_lock);
    if (!inside) return refuse(what, p, len, "outside every live allocation");
    *host = arena + off;
    return KCCL_SUCCESS;
}

static kccl_result_t copy(const char* what, void* dst, const void* src, size_t len) {
    if (len == 0) return KCCL_SUCCESS;
    uint8_t *hd, *hs;
    kccl_result_t r = check(what, dst, len, &hd);
    if (r == KCCL_SUCCESS) r = check(what, src, len, &hs);
    if (r != KCCL_SUCCESS) return r;
    for (int c = 0; c < CH; c++)
        memmove(hd + (size_t)c * g_stride, hs + (size_t)c * g_stride, len / CH);
    return KCCL_SUCCESS;
}

/* ── Lifecycle ─────────────────────────────────────────────────────────── */

static kccl_result_t ilv_init(kccl_config_t* cfg) {
    if (!cfg || cfg->device_id < 0 || cfg->device_id >= MAX_DEV)
        return KCCL_ERR_INVALID_ARGUMENT;
    pthread_mutex_lock(&g_lock);
    if (!g_va) {
        const char* e = getenv("ILVTEST_CH_BYTES");
        size_t s = (e && *e) ? (size_t)strtoull(e, NULL, 0) : (size_t)16 << 20;
        g_stride = s / WORD * WORD;
        if (!g_stride) g_stride = (size_t)16 << 20;
        void* va = mmap(NULL, (size_t)MAX_DEV * dev_span(), PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (va == MAP_FAILED) {
            pthread_mutex_unlock(&g_lock);
            return KCCL_ERR_OUT_OF_MEMORY;
        }
        g_va = (uintptr_t)va;
    }
    g_refs++;
    pthread_mutex_unlock(&g_lock);
    tl_dev = cfg->device_id;   /* per thread, like a device runtime's current device */
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_finalize(void) {
    pthread_mutex_lock(&g_lock);
    if (g_refs > 0 && --g_refs == 0) {
        for (int d = 0; d < MAX_DEV; d++) {
            if (g_dev[d].arena && g_dev[d].nallocs == 0) {
                free(g_dev[d].arena);
                g_dev[d].arena = NULL;
            }
        }
    }
    pthread_mutex_unlock(&g_lock);
    return KCCL_SUCCESS;
}

/* ── Memory ────────────────────────────────────────────────────────────── */

static kccl_result_t ilv_mem_alloc(kccl_memory_t* out, size_t size, kccl_mem_flags_t flags) {
    atomic_fetch_add(flags & KCCL_MEM_DEVICE ? &g_cnt.alloc_device : &g_cnt.alloc_host, 1);
    /* As KCCL_PLUGIN_CAP_DEVICE_MEM requires: a core that did not apply the
     * capability asks for host scratch, and must fail here. */
    if (flags & KCCL_MEM_HOST) return KCCL_ERR_NOT_SUPPORTED;
    const int d = tl_dev;
    if (!out || d < 0 || size == 0) return KCCL_ERR_INVALID_ARGUMENT;
    ilv_mem_t* m = calloc(1, sizeof(*m));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;
    const size_t per_ch = (size + GRANULE - 1) / GRANULE * WORD;

    pthread_mutex_lock(&g_lock);
    ilv_dev_t* dv = &g_dev[d];
    if (!dv->arena) dv->arena = calloc(CH, g_stride);
    size_t at = 0;
    int i = 0;
    for (; i < dv->nallocs; i++) {   /* first fit */
        if (dv->allocs[i].off - at >= per_ch) break;
        at = dv->allocs[i].off + dv->allocs[i].per_ch;
    }
    if (!dv->arena || dv->nallocs == MAX_ALLOCS || per_ch > g_stride - at) {
        pthread_mutex_unlock(&g_lock);
        free(m);
        return KCCL_ERR_OUT_OF_MEMORY;
    }
    memmove(&dv->allocs[i + 1], &dv->allocs[i],
            (size_t)(dv->nallocs - i) * sizeof(dv->allocs[0]));
    dv->allocs[i] = (ilv_alloc_t){ at, per_ch };
    dv->nallocs++;
    /* Poison, so a result that was never written cannot pass as correct. */
    for (int c = 0; c < CH; c++)
        memset(dv->arena + (size_t)c * g_stride + at, 0xA5, per_ch);
    pthread_mutex_unlock(&g_lock);

    m->ptr  = (void*)(g_va + (size_t)d * dev_span() + at);
    m->size = size;
    *out = m;
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_mem_free(kccl_memory_t h) {
    ilv_mem_t* m = (ilv_mem_t*)h;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
    if (!m->registered) {
        size_t off;
        const int d = resolve(m->ptr, &off);
        pthread_mutex_lock(&g_lock);
        ilv_dev_t* dv = d >= 0 ? &g_dev[d] : NULL;
        for (int i = 0; dv && i < dv->nallocs; i++) {
            if (dv->allocs[i].off == off) {
                memmove(&dv->allocs[i], &dv->allocs[i + 1],
                        (size_t)(dv->nallocs - i - 1) * sizeof(dv->allocs[0]));
                dv->nallocs--;
                break;
            }
        }
        pthread_mutex_unlock(&g_lock);
    }
    free(m);
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_mem_register(kccl_memory_t* out, void* ptr, size_t size,
                                      kccl_mem_flags_t flags) {
    (void)flags;
    if (!out || !ptr) return KCCL_ERR_INVALID_ARGUMENT;
    ilv_mem_t* m = calloc(1, sizeof(*m));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;
    m->ptr = ptr;
    m->size = size;
    m->registered = 1;
    *out = m;
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_mem_deregister(kccl_memory_t h) {
    free(h);
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_mem_copy(void* dst, const void* src, size_t size) {
    atomic_fetch_add(&g_cnt.mem_copy, 1);
    return copy("mem_copy", dst, src, size);
}

/* ── Channels and semaphores ───────────────────────────────────────────── */

static kccl_result_t ilv_channel_create(kccl_channel_t* out, kccl_comm_t comm,
                                        int peer, kccl_transport_t transport) {
    (void)transport;
    const int dev = kccl_comm_get_rank_device(comm, peer);
    const int me  = kccl_comm_get_rank(comm);
    if (!out || dev < 0 || dev >= MAX_DEV || me < 0 || me >= MAX_RANKS)
        return KCCL_ERR_INVALID_ARGUMENT;
    ilv_channel_t* c = calloc(1, sizeof(*c));
    if (!c) return KCCL_ERR_OUT_OF_MEMORY;
    c->peer_rank  = peer;
    c->local_rank = me;
    *out = c;
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_channel_destroy(kccl_channel_t ch) {
    free(ch);
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_sem_create(kccl_semaphore_t* out, kccl_comm_t comm) {
    (void)comm;
    ilv_sem_t* s = calloc(1, sizeof(*s));
    if (!s) return KCCL_ERR_OUT_OF_MEMORY;
    *out = s;
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_sem_destroy(kccl_semaphore_t sem) {
    free(sem);
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_sem_get_value(kccl_semaphore_t sem, uint64_t* val) {
    if (!sem || !val) return KCCL_ERR_INVALID_ARGUMENT;
    uint64_t sum = 0;
    for (int i = 0; i < MAX_RANKS; i++)
        sum += atomic_load_explicit(&sem->count[i], memory_order_acquire);
    *val = sum;
    return KCCL_SUCCESS;
}

/* ── Primitives ────────────────────────────────────────────────────────── */

static kccl_result_t ilv_put(kccl_channel_t ch, int dst, kccl_buffer_t* lb,
                             kccl_buffer_t* rb, size_t size, kccl_stream_t st) {
    (void)ch; (void)dst; (void)st;
    atomic_fetch_add(&g_cnt.put, 1);
    if (!lb || !rb) return KCCL_ERR_INVALID_ARGUMENT;
    return copy("put", rb->ptr, lb->ptr, size);
}

static kccl_result_t ilv_get(kccl_channel_t ch, int src, kccl_buffer_t* lb,
                             kccl_buffer_t* rb, size_t size, kccl_stream_t st) {
    (void)ch; (void)src; (void)st;
    atomic_fetch_add(&g_cnt.get, 1);
    if (!lb || !rb) return KCCL_ERR_INVALID_ARGUMENT;
    return copy("get", lb->ptr, rb->ptr, size);
}

static void* ilv_ptr_add(kccl_comm_t comm, void* base, size_t off) {
    (void)comm;
    return (char*)base + off / CH;
}

static kccl_result_t ilv_read(kccl_channel_t ch, int src, kccl_buffer_t* lb,
                              kccl_buffer_t* rb, size_t offset, size_t size,
                              kccl_stream_t st) {
    (void)ch; (void)src; (void)st;
    if (!lb || !rb || offset % GRANULE) return KCCL_ERR_INVALID_ARGUMENT;
    return copy("read", lb->ptr, ilv_ptr_add(NULL, rb->ptr, offset), size);
}

static kccl_result_t ilv_write(kccl_channel_t ch, int dst, kccl_buffer_t* lb,
                               kccl_buffer_t* rb, size_t offset, size_t size,
                               kccl_stream_t st) {
    (void)ch; (void)dst; (void)st;
    if (!lb || !rb || offset % GRANULE) return KCCL_ERR_INVALID_ARGUMENT;
    return copy("write", ilv_ptr_add(NULL, rb->ptr, offset), lb->ptr, size);
}

/* The channel-less form has no rank to credit; refuse it rather than
 * collapsing every sender into one slot. */
static kccl_result_t ilv_signal(kccl_channel_t ch, int dst, kccl_semaphore_t sem,
                                kccl_stream_t st) {
    (void)dst; (void)st;
    atomic_fetch_add(&g_cnt.signal, 1);
    if (!ch || !sem) return KCCL_ERR_INVALID_ARGUMENT;
    atomic_fetch_add_explicit(&sem->count[ch->local_rank], 1, memory_order_release);
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_wait(kccl_channel_t ch, int src, kccl_semaphore_t sem,
                              uint64_t expected, uint64_t timeout_us, kccl_stream_t st) {
    (void)st;
    atomic_fetch_add(&g_cnt.wait, 1);
    if (!ch || !sem || src < 0 || src >= MAX_RANKS) return KCCL_ERR_INVALID_ARGUMENT;
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        if (atomic_load_explicit(&sem->count[src], memory_order_acquire) >= expected)
            return KCCL_SUCCESS;
        if (timeout_us) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            int64_t ns = (int64_t)(now.tv_sec - t0.tv_sec) * 1000000000LL
                       + (int64_t)now.tv_nsec - (int64_t)t0.tv_nsec;
            if (ns >= 0 && (uint64_t)(ns / 1000) >= timeout_us) {
                fprintf(stderr, "[ilvtest] wait timeout: src=%d expected=%llu\n",
                        src, (unsigned long long)expected);
                return KCCL_ERR_TIMEOUT;
            }
        }
        sched_yield();
    }
}

static kccl_result_t ilv_reduce_supported(kccl_dtype_t dt, kccl_reduce_op_t op) {
    if ((int)dt == atomic_load(&g_reject_dtype) && (int)op == atomic_load(&g_reject_op))
        return KCCL_ERR_NOT_SUPPORTED;
    if (kccl_dtype_size(dt) == 0 || (int)op < KCCL_REDUCE_SUM || (int)op > KCCL_REDUCE_AVG)
        return KCCL_ERR_NOT_SUPPORTED;
    return KCCL_SUCCESS;
}

static float op_f(float a, float b, kccl_reduce_op_t op) {
    switch (op) {
        case KCCL_REDUCE_PROD: return a * b;
        case KCCL_REDUCE_MAX:  return b > a ? b : a;
        case KCCL_REDUCE_MIN:  return b < a ? b : a;
        default:               return a + b;   /* SUM, and AVG's partial sums */
    }
}

/* d[i] = op(d[i], s[i]) over n elements of one channel image. */
static void reduce_run(uint8_t* d, const uint8_t* s, size_t n, kccl_dtype_t dt,
                       kccl_reduce_op_t op) {
#define RUN(T)                                                                  \
    do {                                                                        \
        for (size_t i = 0; i < n; i++) {                                        \
            T a, b;                                                             \
            memcpy(&a, d + i * sizeof(T), sizeof(T));                           \
            memcpy(&b, s + i * sizeof(T), sizeof(T));                           \
            T r = op == KCCL_REDUCE_PROD ? (T)(a * b)                           \
                : op == KCCL_REDUCE_MAX  ? (b > a ? b : a)                      \
                : op == KCCL_REDUCE_MIN  ? (b < a ? b : a) : (T)(a + b);        \
            memcpy(d + i * sizeof(T), &r, sizeof(T));                           \
        }                                                                       \
    } while (0)
    switch (dt) {
        case KCCL_DTYPE_INT8:    RUN(int8_t);  break;
        case KCCL_DTYPE_INT32:   RUN(int32_t); break;
        case KCCL_DTYPE_INT64:   RUN(int64_t); break;
        case KCCL_DTYPE_FLOAT32: RUN(float);   break;
        case KCCL_DTYPE_FLOAT64: RUN(double);  break;
        case KCCL_DTYPE_FLOAT16:
        case KCCL_DTYPE_BFLOAT16:
            for (size_t i = 0; i < n; i++) {
                uint16_t a, b;
                memcpy(&a, d + 2 * i, 2);
                memcpy(&b, s + 2 * i, 2);
                const int h = dt == KCCL_DTYPE_FLOAT16;
                const float r = op_f(h ? kccl_test_h2f(a) : kccl_test_bf2f(a),
                                     h ? kccl_test_h2f(b) : kccl_test_bf2f(b), op);
                const uint16_t o = h ? kccl_test_f2h(r) : kccl_test_f2bf(r);
                memcpy(d + 2 * i, &o, 2);
            }
            break;
        default: break;
    }
#undef RUN
}

static kccl_result_t ilv_reduce(kccl_channel_t ch, int dst_rank, kccl_buffer_t* db,
                                kccl_buffer_t* sb, size_t count, kccl_dtype_t dt,
                                kccl_reduce_op_t op, kccl_stream_t st) {
    (void)ch; (void)dst_rank; (void)st;
    atomic_fetch_add(&g_cnt.reduce, 1);
    if (!db || !sb) return KCCL_ERR_INVALID_ARGUMENT;
    if (ilv_reduce_supported(dt, op) != KCCL_SUCCESS) return KCCL_ERR_NOT_SUPPORTED;
    const size_t esz = kccl_dtype_size(dt), len = count * esz;
    if (len == 0) return KCCL_SUCCESS;
    uint8_t *hd, *hs;
    kccl_result_t r = check("reduce", db->ptr, len, &hd);
    if (r == KCCL_SUCCESS) r = check("reduce", sb->ptr, len, &hs);
    if (r != KCCL_SUCCESS) return r;
    for (int c = 0; c < CH; c++)
        reduce_run(hd + (size_t)c * g_stride, hs + (size_t)c * g_stride,
                   len / CH / esz, dt, op);
    return KCCL_SUCCESS;
}

static kccl_result_t ilv_broadcast(kccl_channel_t ch, int root, kccl_buffer_t* buf,
                                   size_t count, kccl_dtype_t dt, kccl_stream_t st) {
    (void)ch; (void)root; (void)buf; (void)count; (void)dt; (void)st;
    return KCCL_ERR_NOT_SUPPORTED;   /* the framework fans out with put/signal */
}

static kccl_result_t ilv_device_sync(kccl_stream_t st) {
    (void)st;
    return KCCL_SUCCESS;   /* every primitive above completes before returning */
}

/* ── Registration ──────────────────────────────────────────────────────── */

static kccl_plugin_ops_t g_ops = {
    .name            = "ilvtest",
    .version         = KCCL_VERSION_STRING,
    .device_type     = KCCL_DEVICE_KNPU,
    .init            = ilv_init,
    .finalize        = ilv_finalize,
    .mem_alloc       = ilv_mem_alloc,
    .mem_free        = ilv_mem_free,
    .mem_register    = ilv_mem_register,
    .mem_deregister  = ilv_mem_deregister,
    .channel_create  = ilv_channel_create,
    .channel_destroy = ilv_channel_destroy,
    .put             = ilv_put,
    .get             = ilv_get,
    .signal          = ilv_signal,
    .wait            = ilv_wait,
    .read            = ilv_read,
    .write           = ilv_write,
    .reduce          = ilv_reduce,
    .broadcast       = ilv_broadcast,
    .mem_copy        = ilv_mem_copy,
    .sem_create      = ilv_sem_create,
    .sem_destroy     = ilv_sem_destroy,
    .sem_get_value   = ilv_sem_get_value,
    .device_sync     = ilv_device_sync,
};

kccl_plugin_ops_t* kccl_plugin_register(void) { return &g_ops; }

static const kccl_plugin_ext_t g_ext = {
    .size             = sizeof(kccl_plugin_ext_t),
    .caps             = KCCL_PLUGIN_CAP_DEVICE_MEM,
    .align_bytes      = GRANULE,
    .ptr_add          = ilv_ptr_add,
    .reduce_supported = ilv_reduce_supported,
};

const kccl_plugin_ext_t* kccl_plugin_ext(void) { return &g_ext; }

/* ── Test helpers ──────────────────────────────────────────────────────── */

/* Host address of logical byte p of the buffer whose channel-0 image starts at base. */
static uint8_t* host_byte(uint8_t* base, size_t p) {
    return base + (p / WORD) % CH * g_stride + p / GRANULE * WORD + p % WORD;
}

kccl_result_t ilvtest_h2d(void* dev, size_t off, const void* host, size_t len) {
    uint8_t* base;
    const size_t span = (off + len + GRANULE - 1) / GRANULE * GRANULE;
    if (len && check("ilvtest_h2d", dev, span, &base) != KCCL_SUCCESS)
        return KCCL_ERR_INVALID_ARGUMENT;
    for (size_t i = 0; i < len; i++) *host_byte(base, off + i) = ((const uint8_t*)host)[i];
    return KCCL_SUCCESS;
}

kccl_result_t ilvtest_d2h(void* host, const void* dev, size_t off, size_t len) {
    uint8_t* base;
    const size_t span = (off + len + GRANULE - 1) / GRANULE * GRANULE;
    if (len && check("ilvtest_d2h", dev, span, &base) != KCCL_SUCCESS)
        return KCCL_ERR_INVALID_ARGUMENT;
    for (size_t i = 0; i < len; i++) ((uint8_t*)host)[i] = *host_byte(base, off + i);
    return KCCL_SUCCESS;
}

void* ilvtest_ptr(void* dev, size_t off) { return ilv_ptr_add(NULL, dev, off); }

void ilvtest_reject(int dtype, int op) {
    atomic_store(&g_reject_dtype, dtype);
    atomic_store(&g_reject_op, op);
}

int ilvtest_errors(void) { return atomic_load(&g_errors); }

void ilvtest_get_counts(ilvtest_counts_t* out) {
    out->put      = atomic_load(&g_cnt.put);
    out->get      = atomic_load(&g_cnt.get);
    out->mem_copy = atomic_load(&g_cnt.mem_copy);
    out->reduce   = atomic_load(&g_cnt.reduce);
    out->signal   = atomic_load(&g_cnt.signal);
    out->wait     = atomic_load(&g_cnt.wait);
    out->alloc_device = atomic_load(&g_cnt.alloc_device);
    out->alloc_host   = atomic_load(&g_cnt.alloc_host);
}

void ilvtest_reset_counts(void) {
    atomic_store(&g_cnt.put, 0);
    atomic_store(&g_cnt.get, 0);
    atomic_store(&g_cnt.mem_copy, 0);
    atomic_store(&g_cnt.reduce, 0);
    atomic_store(&g_cnt.signal, 0);
    atomic_store(&g_cnt.wait, 0);
    atomic_store(&g_cnt.alloc_device, 0);
    atomic_store(&g_cnt.alloc_host, 0);
    atomic_store(&g_errors, 0);
}
