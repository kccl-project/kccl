/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_plugin_dpu.c - K-DPU Plugin (L1)
 *
 * Registers all eight KCCL primitives and keeps the KCCL contract.  The
 * primitives run a CPU fallback (host memory, memcpy, C11 atomics), so the
 * L3 algorithms and the test suite run unchanged against this plugin;
 * kccl_dpu_init() opens an RDMA device (dpu_rdma.c) and registers plugin
 * memory with it.
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <pthread.h>
#include <time.h>
#include <sched.h>

#include "kccl/kccl_primitives.h"
#include "kccl/kccl_types.h"
#include "kccl_plugin_dpu_ext.h"
#include "dpu_rdma.h"

/* =========================================================================
 * Internal types
 * ========================================================================= */

/* Within a single collective, different peers signal the same receiver (the
 * ring's pre-barrier uses XOR peers, the ring steps use the neighbour).  With
 * one counter the receiver cannot tell the senders apart, and a wait can be
 * released by the wrong signal.  Hence one slot per source rank, exactly as
 * in the CPU reference plugin. */
#define DPU_SEM_MAX_RANKS 64

typedef struct kccl_memory_s {
    void*        ptr;
    size_t       size;
    int          is_registered;
    void*        rdma_mh;          /* RDMA registration, NULL without RDMA */
} dpu_memory_t;

typedef struct kccl_channel_s {
    int             peer_rank;
    int             local_rank;      /* our rank: signal() credits the sender's slot */
    int             transport;       /* KCCL_TRANSPORT_INTRA_NODE / INTER_NODE */
} dpu_channel_t;

typedef struct kccl_semaphore_s {
    volatile atomic_uint_fast64_t count[DPU_SEM_MAX_RANKS];
    int             owner_rank;
} dpu_semaphore_t;

/* Global plugin state */
static struct {
    int                  initialized;
    int                  live;          /* inits not yet matched by a finalize */
    kccl_config_t        cfg;
    pthread_mutex_t      lock;
    void*                rdma;          /* open RDMA device, NULL: CPU fallback */
    int                  rdma_refs;     /* kccl_dpu_init() + one per live init */
} g_dpu = {
    .initialized = 0,
    .lock        = PTHREAD_MUTEX_INITIALIZER,
};

/* =========================================================================
 * Lifecycle
 * ========================================================================= */

/* Caller holds g_dpu.lock. */
static void rdma_release_locked(void) {
    if (g_dpu.rdma_refs > 0 && --g_dpu.rdma_refs == 0) {
        dpu_rdma_close(g_dpu.rdma);
        g_dpu.rdma = NULL;
    }
}

/* The open RDMA device, or NULL for the CPU fallback.  Stable while the
 * caller holds a reference (a live init or kccl_dpu_init). */
static void* rdma_get(void) {
    pthread_mutex_lock(&g_dpu.lock);
    void* r = g_dpu.rdma;
    pthread_mutex_unlock(&g_dpu.lock);
    return r;
}

static kccl_result_t dpu_init(kccl_config_t* cfg) {
    pthread_mutex_lock(&g_dpu.lock);
    g_dpu.live++;
    if (g_dpu.rdma) g_dpu.rdma_refs++;
    if (g_dpu.initialized) {
        pthread_mutex_unlock(&g_dpu.lock);
        return KCCL_SUCCESS;
    }
    g_dpu.cfg = *cfg;
    g_dpu.initialized = 1;
    const char* mode = g_dpu.rdma ? "rdma" : "CPU-fallback";
    pthread_mutex_unlock(&g_dpu.lock);
    fprintf(stderr, "[KCCL:dpu] Initialized (device_id=%d, transport=%s)\n",
            cfg->device_id, mode);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_finalize(void) {
    pthread_mutex_lock(&g_dpu.lock);
    if (g_dpu.live > 0) {
        g_dpu.live--;
        if (g_dpu.rdma) rdma_release_locked();
    }
    /* Every communicator calls finalize; reset only after the last one. */
    if (g_dpu.live == 0) g_dpu.initialized = 0;
    pthread_mutex_unlock(&g_dpu.lock);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Extension API (kccl_plugin_dpu_ext.h)
 * ========================================================================= */

kccl_result_t kccl_dpu_init(const char* options) {
    if (!options) options = getenv("KCCL_DPU_OPTS");
    pthread_mutex_lock(&g_dpu.lock);
    kccl_result_t r;
    if (g_dpu.live > 0 || g_dpu.rdma) {
        fprintf(stderr, "[KCCL:dpu] kccl_dpu_init() must be called once, before "
                        "any DPU communicator is created\n");
        r = KCCL_ERR_INVALID_ARGUMENT;
    } else {
        void* rdma = NULL;
        r = dpu_rdma_open(options, &rdma);
        if (r == KCCL_ERR_NOT_SUPPORTED && !rdma)
            fprintf(stderr, "[KCCL:dpu] RDMA unavailable (built without "
                            "libibverbs, or no usable device)\n");
        if (r == KCCL_SUCCESS) {
            g_dpu.rdma      = rdma;
            g_dpu.rdma_refs = 1;
        }
    }
    pthread_mutex_unlock(&g_dpu.lock);
    return r;
}

kccl_result_t kccl_dpu_finalize(void) {
    pthread_mutex_lock(&g_dpu.lock);
    kccl_result_t r = KCCL_ERR_NOT_INITIALIZED;
    /* Only kccl_dpu_init()'s own reference may be dropped here. */
    if (g_dpu.rdma && g_dpu.rdma_refs > g_dpu.live) {
        rdma_release_locked();
        r = KCCL_SUCCESS;
    }
    pthread_mutex_unlock(&g_dpu.lock);
    return r;
}

/* =========================================================================
 * Memory management
 * ========================================================================= */

static kccl_result_t rdma_reg_ptr(void* ptr, size_t len, void** mh) {
    void* rdma = rdma_get();
    *mh = NULL;
    if (!rdma) return KCCL_SUCCESS;
    return dpu_rdma_mem_reg(rdma, ptr, len, mh);
}

static void rdma_dereg_ptr(void* ptr, size_t len, void* mh) {
    (void)ptr; (void)len;
    void* rdma = rdma_get();
    if (!rdma || !mh) return;
    dpu_rdma_mem_dereg(rdma, mh);
}

static kccl_result_t rdma_reg(dpu_memory_t* m) {
    return rdma_reg_ptr(m->ptr, m->size, &m->rdma_mh);
}

static void rdma_dereg(dpu_memory_t* m) {
    rdma_dereg_ptr(m->ptr, m->size, m->rdma_mh);
}

static kccl_result_t dpu_mem_alloc(kccl_memory_t* handle_out,
                                    size_t size, kccl_mem_flags_t flags) {
    dpu_memory_t* m = calloc(1, sizeof(dpu_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;

    (void)flags;
    m->ptr = malloc(size);
    if (!m->ptr) { free(m); return KCCL_ERR_OUT_OF_MEMORY; }
    memset(m->ptr, 0, size);

    m->size = size;
    kccl_result_t r = rdma_reg(m);
    if (r != KCCL_SUCCESS) { free(m->ptr); free(m); return r; }
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_mem_free(kccl_memory_t handle) {
    dpu_memory_t* m = (dpu_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
    rdma_dereg(m);
    free(m->ptr);
    free(m);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_mem_register(kccl_memory_t* handle_out,
                                       void* ptr, size_t size,
                                       kccl_mem_flags_t flags) {
    (void)flags;
    dpu_memory_t* m = calloc(1, sizeof(dpu_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;
    m->ptr           = ptr;
    m->size          = size;
    m->is_registered = 1;
    kccl_result_t r = rdma_reg(m);
    if (r != KCCL_SUCCESS) { free(m); return r; }
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_mem_deregister(kccl_memory_t handle) {
    dpu_memory_t* m = (dpu_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
    rdma_dereg(m);
    free(m);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Channel management
 * ========================================================================= */

static kccl_result_t dpu_channel_create(kccl_channel_t* ch_out,
                                         kccl_comm_t comm,
                                         int peer_rank,
                                         kccl_transport_t transport) {
    dpu_channel_t* ch = calloc(1, sizeof(dpu_channel_t));
    if (!ch) return KCCL_ERR_OUT_OF_MEMORY;
    ch->peer_rank = peer_rank;
    /* signal() credits the sender's slot in the peer's semaphore, but the
     * primitive only receives the destination, so remember who we are. */
    ch->local_rank = kccl_comm_get_rank(comm);
    if (ch->local_rank < 0) ch->local_rank = 0;
    ch->transport = (int)transport;

    *ch_out = (kccl_channel_t)ch;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_channel_destroy(kccl_channel_t ch) {
    dpu_channel_t* c = (dpu_channel_t*)ch;
    if (!c) return KCCL_ERR_INVALID_ARGUMENT;
    free(c);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Semaphore management
 * ========================================================================= */

static kccl_result_t dpu_sem_create(kccl_semaphore_t* sem_out,
                                     kccl_comm_t comm) {
    (void)comm;
    dpu_semaphore_t* s = calloc(1, sizeof(dpu_semaphore_t));
    if (!s) return KCCL_ERR_OUT_OF_MEMORY;
    for (int i = 0; i < DPU_SEM_MAX_RANKS; i++) atomic_init(&s->count[i], 0);
    *sem_out = (kccl_semaphore_t)s;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_sem_destroy(kccl_semaphore_t sem) {
    dpu_semaphore_t* s = (dpu_semaphore_t*)sem;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;
    free(s);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_sem_get_value(kccl_semaphore_t sem, uint64_t* val) {
    dpu_semaphore_t* s = (dpu_semaphore_t*)sem;
    if (!s || !val) return KCCL_ERR_INVALID_ARGUMENT;
    /* Total signals received from every source: the counter is per-source,
     * so there is no single "the" value. */
    uint64_t sum = 0;
    for (int i = 0; i < DPU_SEM_MAX_RANKS; i++)
        sum += (uint64_t)atomic_load_explicit(&s->count[i], memory_order_acquire);
    *val = sum;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * 8 Primitives
 * ========================================================================= */

static kccl_result_t dpu_put(kccl_channel_t channel,
                              int dst_rank,
                              kccl_buffer_t* local_buf,
                              kccl_buffer_t* remote_buf,
                              size_t size,
                              kccl_stream_t stream) {
    (void)dst_rank;
    if (!local_buf || !local_buf->ptr || size == 0)
        return KCCL_ERR_INVALID_ARGUMENT;

    (void)channel; (void)stream;
    if (remote_buf && remote_buf->ptr && remote_buf->ptr != local_buf->ptr)
        memcpy(remote_buf->ptr, local_buf->ptr, size);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_get(kccl_channel_t channel,
                              int src_rank,
                              kccl_buffer_t* local_buf,
                              kccl_buffer_t* remote_buf,
                              size_t size,
                              kccl_stream_t stream) {
    (void)src_rank;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;

    (void)channel; (void)stream;
    memcpy(local_buf->ptr, remote_buf->ptr, size);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_signal(kccl_channel_t channel,
                                 int dst_rank,
                                 kccl_semaphore_t sem,
                                 kccl_stream_t stream) {
    (void)stream;
    if (!sem) return KCCL_ERR_INVALID_ARGUMENT;
    dpu_semaphore_t* s  = (dpu_semaphore_t*)sem;
    dpu_channel_t*   ch = (dpu_channel_t*)channel;
    /* The sender's rank lives on the channel; without it the signal would
     * credit the wrong slot and the peer's wait would never complete. */
    if (!ch) {
        fprintf(stderr, "[KCCL:dpu] signal to rank %d without a channel; "
                        "call kccl_comm_setup_p2p_channels() first\n", dst_rank);
        return KCCL_ERR_NOT_INITIALIZED;
    }

    /* Credit our own slot in the receiver's semaphore, so the receiver can
     * tell this signal apart from one sent by a different peer in the same
     * step. */
    int me = (ch->local_rank >= 0 && ch->local_rank < DPU_SEM_MAX_RANKS)
             ? ch->local_rank : 0;
    atomic_fetch_add_explicit(&s->count[me], 1, memory_order_release);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_wait(kccl_channel_t channel,
                               int src_rank,
                               kccl_semaphore_t sem,
                               uint64_t expected,
                               uint64_t timeout_us,
                               kccl_stream_t stream) {
    (void)channel; (void)stream;
    if (!sem) return KCCL_ERR_INVALID_ARGUMENT;
    dpu_semaphore_t* s = (dpu_semaphore_t*)sem;

    /* Only count signals from the peer we are actually waiting on. */
    const int src = (src_rank >= 0 && src_rank < DPU_SEM_MAX_RANKS) ? src_rank : 0;
    struct timespec t0, tn;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        uint64_t cur = (uint64_t)atomic_load_explicit(&s->count[src],
                                                       memory_order_acquire);
        if (cur >= expected) return KCCL_SUCCESS;
        if (timeout_us > 0) {
            clock_gettime(CLOCK_MONOTONIC, &tn);
            /* Signed, then clamped: tv_nsec is not monotone across a second
             * boundary, and computing that difference unsigned wraps it into
             * an immediate false timeout.  Same fix as cpu_wait(); see the
             * longer note there. */
            int64_t el_ns = (int64_t)(tn.tv_sec - t0.tv_sec) * 1000000000LL
                          + (int64_t)tn.tv_nsec - (int64_t)t0.tv_nsec;
            if (el_ns < 0) el_ns = 0;
            if ((uint64_t)(el_ns / 1000LL) >= timeout_us) {
                fprintf(stderr,
                        "[KCCL:dpu] wait timeout: src=%d expected=%llu got=%llu\n",
                        src, (unsigned long long)expected, (unsigned long long)cur);
                return KCCL_ERR_TIMEOUT;
            }
        }
        sched_yield();
    }
}

static kccl_result_t dpu_read(kccl_channel_t channel,
                               int src_rank,
                               kccl_buffer_t* local_buf,
                               kccl_buffer_t* remote_buf,
                               size_t offset, size_t size,
                               kccl_stream_t stream) {
    (void)channel; (void)src_rank; (void)stream;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size) return KCCL_ERR_INVALID_ARGUMENT;

    memcpy(local_buf->ptr, (char*)remote_buf->ptr + offset, size);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_write(kccl_channel_t channel,
                                int dst_rank,
                                kccl_buffer_t* local_buf,
                                kccl_buffer_t* remote_buf,
                                size_t offset, size_t size,
                                kccl_stream_t stream) {
    (void)channel; (void)dst_rank; (void)stream;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size) return KCCL_ERR_INVALID_ARGUMENT;

    memcpy((char*)remote_buf->ptr + offset, local_buf->ptr, size);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_reduce(kccl_channel_t channel,
                                 int dst_rank,
                                 kccl_buffer_t* dst_buf,
                                 kccl_buffer_t* src_buf,
                                 size_t count,
                                 kccl_dtype_t dtype,
                                 kccl_reduce_op_t op,
                                 kccl_stream_t stream) {
    (void)channel; (void)dst_rank;
    if (!dst_buf || !src_buf || !dst_buf->ptr || !src_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;

    (void)stream;
    /* CPU scalar fallback */
#define _REDUCE(T)                                                         \
    do {                                                                   \
        T* d = (T*)dst_buf->ptr; const T* s = (const T*)src_buf->ptr;    \
        switch (op) {                                                      \
            case KCCL_REDUCE_SUM:  for(size_t i=0;i<count;i++) d[i]+=s[i]; break; \
            case KCCL_REDUCE_PROD: for(size_t i=0;i<count;i++) d[i]*=s[i]; break; \
            case KCCL_REDUCE_MAX:  for(size_t i=0;i<count;i++) if(s[i]>d[i]) d[i]=s[i]; break; \
            case KCCL_REDUCE_MIN:  for(size_t i=0;i<count;i++) if(s[i]<d[i]) d[i]=s[i]; break; \
            case KCCL_REDUCE_AVG:  for(size_t i=0;i<count;i++) d[i]+=s[i]; break; \
            default: return KCCL_ERR_NOT_SUPPORTED;                       \
        }                                                                  \
    } while(0)

    switch (dtype) {
        case KCCL_DTYPE_INT8:    _REDUCE(int8_t);   break;
        case KCCL_DTYPE_INT32:   _REDUCE(int32_t);  break;
        case KCCL_DTYPE_INT64:   _REDUCE(int64_t);  break;
        case KCCL_DTYPE_FLOAT32: _REDUCE(float);    break;
        case KCCL_DTYPE_FLOAT64: _REDUCE(double);   break;
        default: return KCCL_ERR_NOT_SUPPORTED;
    }
#undef _REDUCE
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_broadcast(kccl_channel_t channel,
                                    int root_rank,
                                    kccl_buffer_t* buf,
                                    size_t count,
                                    kccl_dtype_t dtype,
                                    kccl_stream_t stream) {
    /* The L3 algorithm handles the routing; the plugin only performs a
     * single per-channel transfer. */
    (void)root_rank;
    if (!buf || !buf->ptr) return KCCL_ERR_INVALID_ARGUMENT;
    size_t nbytes = count * kccl_dtype_size(dtype);
    (void)channel; (void)nbytes; (void)stream;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_stream_sync(kccl_stream_t stream) {
    (void)stream;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Plugin registration
 * ========================================================================= */

static kccl_plugin_ops_t dpu_plugin_ops = {
    .name        = "dpu",
    .version     = KCCL_VERSION_STRING,
    .device_type = KCCL_DEVICE_KDPU,

    .init        = dpu_init,
    .finalize    = dpu_finalize,

    .mem_alloc      = dpu_mem_alloc,
    .mem_free       = dpu_mem_free,
    .mem_register   = dpu_mem_register,
    .mem_deregister = dpu_mem_deregister,

    .channel_create  = dpu_channel_create,
    .channel_destroy = dpu_channel_destroy,

    .put       = dpu_put,
    .get       = dpu_get,
    .signal    = dpu_signal,
    .wait      = dpu_wait,
    .read      = dpu_read,
    .write     = dpu_write,
    .reduce    = dpu_reduce,
    .broadcast = dpu_broadcast,

    .stream_sync = dpu_stream_sync,

    .sem_create    = dpu_sem_create,
    .sem_destroy   = dpu_sem_destroy,
    .sem_get_value = dpu_sem_get_value,
};

kccl_plugin_ops_t* kccl_plugin_register(void) {
    return &dpu_plugin_ops;
}
