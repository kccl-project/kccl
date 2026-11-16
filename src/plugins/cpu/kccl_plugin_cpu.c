/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_plugin_cpu.c - CPU Reference Plugin (L1)
 *
 * Implements all 8 KCCL primitives using:
 *   - intra-node: POSIX shared memory + eventfd (zero-copy)
 *   - inter-node: MPI (if available) or TCP sockets
 *
 * This plugin serves as:
 *   1. Reference / correctness baseline for all collectives
 *   2. Template for accelerator plugins from other vendors
 *
 * Plugin authors replace the transport layer below with their SDK calls.
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <errno.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdatomic.h>

#include "kccl/kccl.h"

/* =========================================================================
 * Internal types
 * ========================================================================= */

#define CPU_PLUGIN_SHM_PREFIX   "/kccl_cpu_"
#define CPU_PLUGIN_MAX_RANKS    256
#define CPU_PLUGIN_SEM_SLOTS    64   /* Semaphores per rank pair */

typedef struct {
    volatile atomic_uint_fast64_t counter;  /* Signal counter       */
    uint8_t  data[0];                       /* Variable payload      */
} cpu_shm_slot_t;

typedef struct kccl_memory_s {
    void*   ptr;
    size_t  size;
    int     shm_fd;
    char    shm_name[128];
    int     is_registered;   /* 0=allocated here, 1=registered external */
    int     is_mapped;       /* ptr came from mmap, not malloc */
} cpu_memory_t;

typedef struct kccl_channel_s {
    kccl_comm_t comm;   /* NULL for direct primitive use */
    int     peer_rank;
    int     local_rank;
    /* Pointer into peer's shared memory (intra-node) */
    void*   peer_shm_ptr;
    size_t  peer_shm_size;
    int     peer_shm_fd;
    char    peer_shm_name[128];
} cpu_channel_t;

/* Within a single collective, different peers signal the same receiver (the
 * ring's pre-barrier uses XOR peers, the ring steps use the neighbour).  With
 * one counter the receiver cannot tell the senders apart, and a wait can be
 * released by the wrong signal.  Hence one slot per source rank. */
#define CPU_SEM_MAX_RANKS 64

typedef struct kccl_semaphore_s {
    volatile atomic_uint_fast64_t count[CPU_SEM_MAX_RANKS];
    int                            owner_rank;
    /* 1 when the struct lives in a POSIX shm mapping (IPC semaphore) — then
     * destroy must munmap, not free.  Shared with peers that map the same
     * object, which is harmless: only the owner ever destroys it. */
    int                            is_shm;
} cpu_semaphore_t;

typedef struct kccl_stream_s {
    int dummy;
} cpu_stream_t;

/* Global plugin state */
static struct {
    int              initialized;
    kccl_config_t    cfg;
    pthread_mutex_t  lock;
    /* Shared memory region for this rank's receive buffers */
    void*            local_shm;
    size_t           local_shm_size;
    int              local_shm_fd;
    char             local_shm_name[128];
} g_cpu = {
    .initialized = 0,
    .lock        = PTHREAD_MUTEX_INITIALIZER,
};

/* =========================================================================
 * Lifecycle
 * ========================================================================= */

static kccl_result_t cpu_init(kccl_config_t* cfg) {
    pthread_mutex_lock(&g_cpu.lock);
    if (g_cpu.initialized) {
        pthread_mutex_unlock(&g_cpu.lock);
        return KCCL_SUCCESS;
    }
    g_cpu.cfg = *cfg;
    g_cpu.initialized = 1;
    pthread_mutex_unlock(&g_cpu.lock);
    fprintf(stderr, "[KCCL:cpu] Plugin initialized (device_id=%d)\n",
            cfg->device_id);
    return KCCL_SUCCESS;
}

static kccl_result_t cpu_finalize(void) {
    pthread_mutex_lock(&g_cpu.lock);
    if (g_cpu.local_shm) {
        munmap(g_cpu.local_shm, g_cpu.local_shm_size);
        shm_unlink(g_cpu.local_shm_name);
        g_cpu.local_shm = NULL;
    }
    g_cpu.initialized = 0;
    pthread_mutex_unlock(&g_cpu.lock);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Memory management
 * ========================================================================= */

static kccl_result_t cpu_mem_alloc(kccl_memory_t* handle_out,
                                    size_t size,
                                    kccl_mem_flags_t flags) {
    cpu_memory_t* m = calloc(1, sizeof(cpu_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;

    if (flags & KCCL_MEM_PEER_READABLE) {
        /* Use POSIX shm for peer-accessible memory */
        snprintf(m->shm_name, sizeof(m->shm_name),
                 "%s%d_%p", CPU_PLUGIN_SHM_PREFIX, getpid(), (void*)m);
        m->shm_fd = shm_open(m->shm_name, O_CREAT | O_RDWR, 0666);
        if (m->shm_fd < 0) {
            free(m);
            return KCCL_ERR_INTERNAL;
        }
        if (ftruncate(m->shm_fd, (off_t)size) < 0) {
            shm_unlink(m->shm_name);
            free(m);
            return KCCL_ERR_INTERNAL;
        }
        m->ptr = mmap(NULL, size, PROT_READ | PROT_WRITE,
                      MAP_SHARED, m->shm_fd, 0);
        if (m->ptr == MAP_FAILED) {
            shm_unlink(m->shm_name);
            free(m);
            return KCCL_ERR_OUT_OF_MEMORY;
        }
        memset(m->ptr, 0, size);
    } else {
        /* Regular pinned memory via mmap */
        m->ptr = mmap(NULL, size, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_LOCKED, -1, 0);
        if (m->ptr == MAP_FAILED) {
            /* Retry without MAP_LOCKED if RLIMIT_MEMLOCK exceeded */
            m->ptr = malloc(size);
            if (!m->ptr) { free(m); return KCCL_ERR_OUT_OF_MEMORY; }
        } else {
            m->is_mapped = 1;
        }
        memset(m->ptr, 0, size);
        m->shm_fd = -1;
    }

    m->size = size;
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t cpu_mem_free(kccl_memory_t handle) {
    cpu_memory_t* m = (cpu_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
    if (m->shm_fd >= 0) {
        munmap(m->ptr, m->size);
        close(m->shm_fd);
        if (!m->is_registered)
            shm_unlink(m->shm_name);
    } else if (m->is_mapped) {
        munmap(m->ptr, m->size);
    } else {
        free(m->ptr);
    }
    free(m);
    return KCCL_SUCCESS;
}

static kccl_result_t cpu_mem_register(kccl_memory_t* handle_out,
                                       void* ptr, size_t size,
                                       kccl_mem_flags_t flags) {
    (void)flags;
    cpu_memory_t* m = calloc(1, sizeof(cpu_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;
    m->ptr          = ptr;
    m->size         = size;
    m->shm_fd       = -1;
    m->is_registered = 1;
    *handle_out     = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t cpu_mem_deregister(kccl_memory_t handle) {
    cpu_memory_t* m = (cpu_memory_t*)handle;
    if (m) free(m);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Channel management
 * ========================================================================= */

static kccl_result_t cpu_channel_create(kccl_channel_t* ch_out,
                                          kccl_comm_t     comm,
                                          int             peer_rank,
                                          kccl_transport_t transport) {
    (void)transport;
    cpu_channel_t* ch = calloc(1, sizeof(cpu_channel_t));
    if (!ch) return KCCL_ERR_OUT_OF_MEMORY;
    ch->comm         = comm;
    ch->peer_rank    = peer_rank;
    /* signal() credits the sender's slot in the peer's semaphore, but the
     * primitive only receives the destination — so remember who we are. */
    /* -1 when the channel was created without a communicator (direct
     * primitive use): signal() then credits slot 0 and wait() sums every
     * slot, i.e. the semaphore degrades to one shared counter. */
    ch->local_rank   = kccl_comm_get_rank(comm);
    ch->peer_shm_fd  = -1;
    *ch_out = (kccl_channel_t)ch;
    return KCCL_SUCCESS;
}

static kccl_result_t cpu_channel_destroy(kccl_channel_t ch) {
    cpu_channel_t* c = (cpu_channel_t*)ch;
    if (c) {
        if (c->peer_shm_ptr && c->peer_shm_size)
            munmap(c->peer_shm_ptr, c->peer_shm_size);
        if (c->peer_shm_fd >= 0)
            close(c->peer_shm_fd);
        free(c);
    }
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Stream management
 * ========================================================================= */

/* CPU plugin streams are no-ops (synchronous) */

/* =========================================================================
 * Semaphore management
 * ========================================================================= */

static kccl_result_t cpu_sem_create(kccl_semaphore_t* sem_out,
                                     kccl_comm_t comm) {
    (void)comm;
    cpu_semaphore_t* s = calloc(1, sizeof(cpu_semaphore_t));
    if (!s) return KCCL_ERR_OUT_OF_MEMORY;
    for (int i = 0; i < CPU_SEM_MAX_RANKS; i++) atomic_init(&s->count[i], 0);
    *sem_out = (kccl_semaphore_t)s;
    return KCCL_SUCCESS;
}

static kccl_result_t cpu_sem_destroy(kccl_semaphore_t sem) {
    cpu_semaphore_t* s = (cpu_semaphore_t*)sem;
    if (!s) return KCCL_SUCCESS;
    if (s->is_shm) munmap(s, sizeof(*s));   /* mmap'ed, not malloc'ed */
    else           free(s);
    return KCCL_SUCCESS;
}

static kccl_result_t cpu_sem_get_value(kccl_semaphore_t sem, uint64_t* val) {
    cpu_semaphore_t* s = (cpu_semaphore_t*)sem;
    /* Total signals received from every source — the counter is per-source now,
     * so there is no single "the" value. */
    uint64_t sum = 0;
    for (int i = 0; i < CPU_SEM_MAX_RANKS; i++)
        sum += (uint64_t)atomic_load_explicit(&s->count[i], memory_order_acquire);
    *val = sum;
    return KCCL_SUCCESS;
}

/* ── IPC semaphores (multi-process, same node) ────────────────────────────
 *
 * cpu_signal/cpu_wait only ever touch cpu_semaphore_t::value, so backing that
 * struct with a POSIX shared-memory object is enough to make the counter
 * visible to another process — no other state has to cross.
 *
 * Without these the CPU plugin can only be driven by threads of one process;
 * a multi-process launch would have to fall back to MPI as its transport
 * instead of exercising the plugin's own shared-memory path. */
static kccl_result_t cpu_sem_map_shm(kccl_semaphore_t* sem_out,
                                      const char* shm_name, int create) {
    if (!sem_out || !shm_name) return KCCL_ERR_INVALID_ARGUMENT;

    /* Remove any object left behind by an earlier run before creating.
     * shm_open(O_CREAT) happily reuses a surviving object, and a stale counter
     * makes wait() either return immediately or never — which shows up as
     * intermittent failures at varying message sizes. */
    if (create) shm_unlink(shm_name);

    int fd = create ? shm_open(shm_name, O_CREAT | O_EXCL | O_RDWR, 0666)
                    : shm_open(shm_name, O_RDWR, 0666);
    if (fd < 0) return KCCL_ERR_INTERNAL;

    if (create && ftruncate(fd, (off_t)sizeof(cpu_semaphore_t)) < 0) {
        close(fd); shm_unlink(shm_name); return KCCL_ERR_INTERNAL;
    }

    void* p = mmap(NULL, sizeof(cpu_semaphore_t), PROT_READ | PROT_WRITE,
                   MAP_SHARED, fd, 0);
    close(fd);                       /* the mapping keeps the object alive */
    if (p == MAP_FAILED) return KCCL_ERR_INTERNAL;

    /* A freshly created shm object is zero-filled, which is already the
     * initial state of the counter — do not re-init on open, or a peer that
     * has started signalling would lose those increments. */
    if (create) memset(p, 0, sizeof(cpu_semaphore_t));  /* counter starts at 0 */
    ((cpu_semaphore_t*)p)->is_shm = 1;
    *sem_out = (kccl_semaphore_t)p;
    return KCCL_SUCCESS;
}

static kccl_result_t cpu_sem_create_ipc(kccl_semaphore_t* sem_out,
                                         const char* shm_name,
                                         kccl_comm_t comm) {
    (void)comm;
    return cpu_sem_map_shm(sem_out, shm_name, 1);
}

static kccl_result_t cpu_sem_open_ipc(kccl_semaphore_t* sem_out,
                                       const char* shm_name,
                                       kccl_comm_t comm) {
    (void)comm;
    return cpu_sem_map_shm(sem_out, shm_name, 0);
}

/* =========================================================================
 * ─────────────────────────────────────────────────────────────────────────
 *  8 Primitive Implementations  (CPU reference)
 *
 *  NOTE FOR PLUGIN AUTHORS (accelerator / NIC plugins):
 *  Replace the memcpy / atomic ops below with your SDK's DMA / RDMA calls.
 *  The function signatures and semantics must remain identical.
 * ─────────────────────────────────────────────────────────────────────────
 * ========================================================================= */

/* Puts this large are split over the communicator's host threads. */
#define CPU_PUT_PAR_MIN (1u << 20)

typedef struct {
    char*       dst;
    const char* src;
} cpu_copy_job_t;

static void cpu_copy_part(void* arg, size_t lo, size_t hi) {
    const cpu_copy_job_t* j = arg;
    memcpy(j->dst + lo, j->src + lo, hi - lo);
}

/**
 * PUT: write local_buf → remote_buf on dst_rank
 * CPU: memcpy (intra-node) or MPI_Send (inter-node fallback)
 */
static kccl_result_t cpu_put(kccl_channel_t channel,
                               int dst_rank,
                               kccl_buffer_t* local_buf,
                               kccl_buffer_t* remote_buf,
                               size_t size,
                               kccl_stream_t stream) {
    (void)dst_rank; (void)stream;
    if (!local_buf || !local_buf->ptr || size == 0)
        return KCCL_ERR_INVALID_ARGUMENT;

    /* Intra-process: direct memcpy to remote_buf->ptr if available */
    if (remote_buf && remote_buf->ptr && remote_buf->ptr != local_buf->ptr) {
        const cpu_channel_t* c = (const cpu_channel_t*)channel;
        cpu_copy_job_t j = { remote_buf->ptr, local_buf->ptr };
        if (size < CPU_PUT_PAR_MIN || !c || !c->comm ||
            kccl_comm_host_run(c->comm, cpu_copy_part, &j, size, 64) != KCCL_SUCCESS)
            memcpy(remote_buf->ptr, local_buf->ptr, size);
    }
    /* Inter-process / inter-node: handled by bootstrap transport layer */
    return KCCL_SUCCESS;
}

/**
 * GET: read remote_buf from src_rank → local_buf
 * CPU: memcpy (intra-node)
 */
static kccl_result_t cpu_get(kccl_channel_t channel,
                               int src_rank,
                               kccl_buffer_t* local_buf,
                               kccl_buffer_t* remote_buf,
                               size_t size,
                               kccl_stream_t stream) {
    (void)channel; (void)src_rank; (void)stream;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;

    memcpy(local_buf->ptr, remote_buf->ptr, size);
    return KCCL_SUCCESS;
}

/**
 * SIGNAL: increment remote semaphore counter
 * CPU: atomic fetch-add on shared semaphore
 */
static kccl_result_t cpu_signal(kccl_channel_t channel,
                                  int dst_rank,
                                  kccl_semaphore_t sem,
                                  kccl_stream_t stream) {
    (void)dst_rank; (void)stream;
    if (!sem) return KCCL_ERR_INVALID_ARGUMENT;
    cpu_channel_t*   c = (cpu_channel_t*)channel;
    cpu_semaphore_t* s = (cpu_semaphore_t*)sem;
    /* Credit our own slot in the receiver's semaphore, so the receiver can tell
     * this signal apart from one sent by a different peer in the same step. */
    int me = (c && c->local_rank >= 0 && c->local_rank < CPU_SEM_MAX_RANKS)
             ? c->local_rank : 0;
    atomic_fetch_add_explicit(&s->count[me], 1, memory_order_release);
    return KCCL_SUCCESS;
}

/**
 * WAIT: spin-poll local semaphore until value >= expected
 * CPU: busy-wait with backoff + timeout
 */
static kccl_result_t cpu_wait(kccl_channel_t channel,
                                int src_rank,
                                kccl_semaphore_t sem,
                                uint64_t expected,
                                uint64_t timeout_us,
                                kccl_stream_t stream) {
    (void)stream;
    if (!sem) return KCCL_ERR_INVALID_ARGUMENT;

    cpu_semaphore_t* s = (cpu_semaphore_t*)sem;
    /* Only count signals from the peer we are actually waiting on.
     *
     * A caller without a communicator-bound channel (direct primitive use)
     * has no rank to credit, so its signals land in slot 0; its waits read
     * slot 0 as well, i.e. the semaphore is one shared counter for it.  A
     * single load per poll keeps this path as cheap as the per-source one. */
    cpu_channel_t* c = (cpu_channel_t*)channel;
    const int per_source = (c != NULL && c->local_rank >= 0);
    const int src = !per_source ? 0
                  : (src_rank >= 0 && src_rank < CPU_SEM_MAX_RANKS) ? src_rank : 0;
    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);

    for (;;) {
        uint64_t cur = (uint64_t)atomic_load_explicit(&s->count[src],
                                                       memory_order_acquire);
        if (cur >= expected) return KCCL_SUCCESS;

        if (timeout_us > 0) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            /* Signed, then clamped.
             *
             * tv_nsec is not monotone across a second boundary: once now.tv_sec
             * has advanced, now.tv_nsec is usually *smaller* than start.tv_nsec.
             * Computing that difference in uint64_t wraps it to ~1.8e19 ns, so
             * `elapsed` becomes ~1.8e13 s and the very first poll after a second
             * boundary reports an immediate false timeout — about half the time,
             * for any wait that actually has to block.
             *
             * Such a false timeout shows up as an intermittent KCCL_ERR_TIMEOUT
             * on the CPU inter-node path with the peer just one signal away
             * (the diagnostic below prints "short by 1").  The GPU plugin's
             * gpu_wait() uses the same signed form; plugin authors should copy
             * it rather than the unsigned expression. */
            int64_t elapsed_ns = (int64_t)(now.tv_sec - start.tv_sec) * 1000000000LL
                               + (int64_t)now.tv_nsec - (int64_t)start.tv_nsec;
            if (elapsed_ns < 0) elapsed_ns = 0;
            const uint64_t elapsed = (uint64_t)(elapsed_ns / 1000LL);
            if (elapsed >= timeout_us) {
                /* Say what we were short of.  A timeout with got == expected-1
                 * is a peer that never arrived; got far behind expected is a
                 * counter skew, i.e. the two sides stopped agreeing on how many
                 * signals a step is worth.  Without these numbers the two are
                 * indistinguishable, and they need opposite fixes. */
                fprintf(stderr,
                        "[cpu] wait timeout after %.1f s: src=%d expected=%llu "
                        "got=%llu (short by %lld)\n",
                        (double)elapsed / 1e6, src,
                        (unsigned long long)expected, (unsigned long long)cur,
                        (long long)expected - (long long)cur);
                return KCCL_ERR_TIMEOUT;
            }
        }
        /* Yield to avoid monopolizing CPU */
        sched_yield();
    }
}

/**
 * READ: RDMA-style read from remote memory region
 * CPU: memcpy with offset
 */
static kccl_result_t cpu_read(kccl_channel_t channel,
                                int src_rank,
                                kccl_buffer_t* local_buf,
                                kccl_buffer_t* remote_buf,
                                size_t offset,
                                size_t size,
                                kccl_stream_t stream) {
    (void)channel; (void)src_rank; (void)stream;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size)
        return KCCL_ERR_INVALID_ARGUMENT;

    memcpy(local_buf->ptr, (char*)remote_buf->ptr + offset, size);
    return KCCL_SUCCESS;
}

/**
 * WRITE: RDMA-style write to remote memory region
 * CPU: memcpy with offset
 */
static kccl_result_t cpu_write(kccl_channel_t channel,
                                 int dst_rank,
                                 kccl_buffer_t* local_buf,
                                 kccl_buffer_t* remote_buf,
                                 size_t offset,
                                 size_t size,
                                 kccl_stream_t stream) {
    (void)channel; (void)dst_rank; (void)stream;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size)
        return KCCL_ERR_INVALID_ARGUMENT;

    memcpy((char*)remote_buf->ptr + offset, local_buf->ptr, size);
    return KCCL_SUCCESS;
}

/**
 * REDUCE: element-wise reduction (local or to dst_rank)
 * CPU: scalar loops over supported dtypes
 */
static kccl_result_t cpu_reduce(kccl_channel_t channel,
                                  int dst_rank,
                                  kccl_buffer_t* dst_buf,
                                  kccl_buffer_t* src_buf,
                                  size_t count,
                                  kccl_dtype_t dtype,
                                  kccl_reduce_op_t op,
                                  kccl_stream_t stream) {
    (void)channel; (void)dst_rank; (void)stream;
    if (!dst_buf || !src_buf || !dst_buf->ptr || !src_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;

#define _CPU_REDUCE(T)                                                     \
    do {                                                                   \
        T* d = (T*)dst_buf->ptr; const T* s = (const T*)src_buf->ptr;     \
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
        case KCCL_DTYPE_INT8:    _CPU_REDUCE(int8_t);   break;
        case KCCL_DTYPE_INT32:   _CPU_REDUCE(int32_t);  break;
        case KCCL_DTYPE_INT64:   _CPU_REDUCE(int64_t);  break;
        case KCCL_DTYPE_FLOAT32: _CPU_REDUCE(float);    break;
        case KCCL_DTYPE_FLOAT64: _CPU_REDUCE(double);   break;
        default: return KCCL_ERR_NOT_SUPPORTED;
    }
#undef _CPU_REDUCE
    return KCCL_SUCCESS;
}

/**
 * BROADCAST: root sends buf to all other ranks
 * CPU: put-based broadcast (intra-node direct copy)
 */
static kccl_result_t cpu_broadcast(kccl_channel_t channel,
                                     int root_rank,
                                     kccl_buffer_t* buf,
                                     size_t count,
                                     kccl_dtype_t dtype,
                                     kccl_stream_t stream) {
    (void)channel; (void)root_rank; (void)buf;
    (void)count; (void)dtype; (void)stream;
    /* Single-plugin broadcast: data is already in buf from caller.
     * Multi-rank broadcast is orchestrated by kccl_collectives.c */
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Stream sync (CPU: no-op, always synchronous)
 * ========================================================================= */

static kccl_result_t cpu_stream_sync(kccl_stream_t stream) {
    (void)stream;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Plugin registration  (required entry point)
 * ========================================================================= */

static kccl_result_t cpu_mem_copy(void* dst, const void* src, size_t size) {
    memcpy(dst, src, size);
    return KCCL_SUCCESS;
}

static kccl_plugin_ops_t cpu_plugin_ops = {
    .name         = "cpu",
    .version      = KCCL_VERSION_STRING,
    .device_type  = KCCL_DEVICE_CPU,

    .init         = cpu_init,
    .finalize     = cpu_finalize,

    .mem_alloc    = cpu_mem_alloc,
    .mem_free     = cpu_mem_free,
    .mem_register = cpu_mem_register,
    .mem_deregister = cpu_mem_deregister,

    .channel_create  = cpu_channel_create,
    .channel_destroy = cpu_channel_destroy,

    /* ── 8 Primitives ── */
    .put       = cpu_put,
    .get       = cpu_get,
    .sem_create_ipc = cpu_sem_create_ipc,
    .sem_open_ipc   = cpu_sem_open_ipc,
    .signal    = cpu_signal,
    .wait      = cpu_wait,
    .read      = cpu_read,
    .write     = cpu_write,
    .reduce    = cpu_reduce,
    .broadcast = cpu_broadcast,

    .mem_copy    = cpu_mem_copy,
    .stream_sync = cpu_stream_sync,

    .sem_create    = cpu_sem_create,
    .sem_destroy   = cpu_sem_destroy,
    .sem_get_value = cpu_sem_get_value,
};

/**
 * Plugin entry point — called by KCCL framework at dlopen() time.
 * Symbol name must match KCCL_PLUGIN_ENTRY_SYMBOL = "kccl_plugin_register"
 */
kccl_plugin_ops_t* kccl_plugin_register(void) {
    return &cpu_plugin_ops;
}
