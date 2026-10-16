/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_plugin_dpu.c - K-DPU Plugin Template (L1)
 *
 * Plugin template for a K-DPU class device: a data-processing unit with its
 * own device memory, an intra-node P2P DMA engine, an inter-node RDMA path
 * and an optional in-memory reduce unit.
 *
 * It registers all eight KCCL primitives.  Without a vendor SDK it compiles
 * in CPU-fallback mode (host memory, memcpy, C11 atomics), so the L3
 * algorithms and the test suite run unchanged against this plugin.  A vendor
 * replaces the placeholder dpu_sdk_* calls below with its own SDK and defines
 * KCCL_HAVE_DPU_SDK to enable the device paths.
 *
 * Build:
 *   cmake -DKCCL_BUILD_DPU_PLUGIN=ON                            (CPU-fallback)
 *   DPU_SDK_ROOT=/path/to/sdk cmake -DKCCL_BUILD_DPU_PLUGIN=ON  (with SDK)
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

/* =========================================================================
 * Vendor SDK placeholders
 *
 * The names below are generic placeholders, not a real API.  A vendor maps
 * each one onto its SDK (typically via a thin wrapper header named
 * <dpu_sdk.h>) and defines KCCL_HAVE_DPU_SDK.  Assumed semantics:
 *
 *   Types
 *     dpu_sdk_device_t        opaque device handle
 *     dpu_sdk_channel_t       intra-node P2P channel handle
 *     dpu_sdk_rdma_ctx_t      per-peer RDMA context (QP + connection state)
 *     dpu_sdk_mr_t            registered memory region handle
 *     dpu_sdk_queue_t         command queue / stream handle
 *     dpu_sdk_atomic_t        hardware atomic counter handle
 *     dpu_sdk_dtype_t, dpu_sdk_reduce_op_t
 *                             SDK element type / reduction op enums, assumed
 *                             castable from kccl_dtype_t / kccl_reduce_op_t
 *   Status codes
 *     DPU_SDK_SUCCESS         integer success code; anything else = transport error
 *
 *   Device lifecycle
 *     dpu_sdk_device_open(id, &dev)                 open device `id`
 *     dpu_sdk_device_close(dev)                     close device
 *   Memory
 *     dpu_sdk_alloc_device_memory(&ptr, size)       allocate device memory
 *     dpu_sdk_free_device_memory(ptr)
 *     dpu_sdk_register_mr(ptr, size, &mr)           register a region for RDMA
 *     dpu_sdk_deregister_mr(mr)
 *     dpu_sdk_get_rkey(mr)                          remote key of a region
 *     dpu_sdk_get_remote_addr(mr)                   address peers use for RDMA
 *   Channels
 *     dpu_sdk_p2p_channel_open(peer, &ch)           open intra-node P2P channel
 *     dpu_sdk_p2p_channel_close(ch)
 *     dpu_sdk_rdma_channel_open(peer, &ctx)         open + connect RDMA to peer
 *     dpu_sdk_rdma_channel_close(ctx)
 *   Data movement (one-sided)
 *     dpu_sdk_p2p_dma_transfer(ch, src_ptr, dst_addr, size, queue)
 *                                                   DMA into the peer's memory;
 *                                                   NULL queue = default
 *     dpu_sdk_rdma_write(ctx, src_ptr, rkey, raddr, size)   RDMA write to peer
 *     dpu_sdk_rdma_read(ctx, dst_ptr, rkey, raddr, size)    RDMA read from peer
 *   Synchronisation
 *     dpu_sdk_alloc_atomic_counter(&ctr)            hardware counter for RDMA atomics
 *     dpu_sdk_free_atomic_counter(ctr)
 *     dpu_sdk_get_atomic_addr(ctr)                  RDMA-visible address of ctr
 *     dpu_sdk_get_atomic_rkey(ctr)                  remote key of ctr
 *     dpu_sdk_rdma_atomic_fetch_add(ctx, rkey, raddr, inc)   remote atomic add
 *     dpu_sdk_poll_semaphore(ctr, expected, timeout_us)
 *                                                   block until ctr >= expected
 *     dpu_sdk_queue_sync(queue)                     drain a command queue
 *   Reduction
 *     dpu_sdk_is_inmem_address(ptr)                 1 if ptr is served by the
 *                                                   in-memory reduce unit
 *     dpu_sdk_inmem_reduce(dst, src, count, dtype, op)
 *                                                   dst = op(dst, src) inside memory
 *     dpu_sdk_vector_reduce(dst, src, count, dtype, op, queue)
 *                                                   dst = op(dst, src) on vector ALU
 * ========================================================================= */
#ifdef KCCL_HAVE_DPU_SDK
#  include <dpu_sdk.h>
   typedef dpu_sdk_device_t    dpu_dev_t;
   typedef dpu_sdk_channel_t   dpu_p2p_t;
   typedef dpu_sdk_rdma_ctx_t  dpu_rdma_t;
   typedef dpu_sdk_mr_t        dpu_mr_t;
   typedef dpu_sdk_queue_t     dpu_queue_t;
   typedef dpu_sdk_atomic_t    dpu_atomic_t;
#else
   /* Opaque placeholders for the fallback build */
   typedef void* dpu_dev_t;
   typedef void* dpu_p2p_t;
   typedef void* dpu_rdma_t;
   typedef void* dpu_mr_t;
   typedef void* dpu_queue_t;
   typedef void* dpu_atomic_t;
#endif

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
    dpu_mr_t     mr_handle;
    uint32_t     rkey;
    uint64_t     remote_addr;
} dpu_memory_t;

typedef struct kccl_channel_s {
    int          peer_rank;
    int          local_rank;      /* our rank: signal() credits the sender's slot */
    int          transport;       /* KCCL_TRANSPORT_INTRA_NODE / INTER_NODE */
    dpu_p2p_t    p2p_handle;
    dpu_rdma_t   rdma_ctx;
} dpu_channel_t;

typedef struct kccl_semaphore_s {
    volatile atomic_uint_fast64_t count[DPU_SEM_MAX_RANKS];
    int             owner_rank;
    dpu_atomic_t    counter_handle;
    uint64_t        remote_addr;
    uint32_t        rkey;
} dpu_semaphore_t;

typedef struct kccl_stream_s {
    dpu_queue_t queue;
} dpu_stream_t;

/* Global plugin state */
static struct {
    int             initialized;
    kccl_config_t   cfg;
    pthread_mutex_t lock;
    dpu_dev_t       device;
} g_dpu = {
    .initialized = 0,
    .lock        = PTHREAD_MUTEX_INITIALIZER,
};

/* =========================================================================
 * Helper macros
 * ========================================================================= */

#ifdef KCCL_HAVE_DPU_SDK
#  define DPU_SDK_OK(expr) ((expr) == DPU_SDK_SUCCESS ? KCCL_SUCCESS : KCCL_ERR_TRANSPORT)
#endif

/* =========================================================================
 * Lifecycle
 * ========================================================================= */

static kccl_result_t dpu_init(kccl_config_t* cfg) {
    pthread_mutex_lock(&g_dpu.lock);
    if (g_dpu.initialized) {
        pthread_mutex_unlock(&g_dpu.lock);
        return KCCL_SUCCESS;
    }
    g_dpu.cfg = *cfg;

#ifdef KCCL_HAVE_DPU_SDK
    if (dpu_sdk_device_open(cfg->device_id, &g_dpu.device) != DPU_SDK_SUCCESS) {
        pthread_mutex_unlock(&g_dpu.lock);
        fprintf(stderr, "[KCCL:dpu] dpu_sdk_device_open(dev=%d) failed\n", cfg->device_id);
        return KCCL_ERR_INTERNAL;
    }
#endif

    g_dpu.initialized = 1;
    pthread_mutex_unlock(&g_dpu.lock);
    fprintf(stderr, "[KCCL:dpu] Initialized (device_id=%d, sdk=%s)\n",
            cfg->device_id,
#ifdef KCCL_HAVE_DPU_SDK
            "vendor"
#else
            "CPU-fallback"
#endif
    );
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_finalize(void) {
    pthread_mutex_lock(&g_dpu.lock);
#ifdef KCCL_HAVE_DPU_SDK
    if (g_dpu.initialized) dpu_sdk_device_close(g_dpu.device);
#endif
    g_dpu.initialized = 0;
    pthread_mutex_unlock(&g_dpu.lock);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Memory management
 * ========================================================================= */

static kccl_result_t dpu_mem_alloc(kccl_memory_t* handle_out,
                                    size_t size, kccl_mem_flags_t flags) {
    dpu_memory_t* m = calloc(1, sizeof(dpu_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;

#ifdef KCCL_HAVE_DPU_SDK
    if (dpu_sdk_alloc_device_memory(&m->ptr, size) != DPU_SDK_SUCCESS) {
        free(m); return KCCL_ERR_OUT_OF_MEMORY;
    }
    if (flags & (KCCL_MEM_PEER_READABLE | KCCL_MEM_PEER_WRITABLE)) {
        dpu_sdk_register_mr(m->ptr, size, &m->mr_handle);
        m->rkey        = dpu_sdk_get_rkey(m->mr_handle);
        m->remote_addr = dpu_sdk_get_remote_addr(m->mr_handle);
    }
#else
    (void)flags;
    m->ptr = malloc(size);
    if (!m->ptr) { free(m); return KCCL_ERR_OUT_OF_MEMORY; }
    memset(m->ptr, 0, size);
#endif

    m->size = size;
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_mem_free(kccl_memory_t handle) {
    dpu_memory_t* m = (dpu_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_DPU_SDK
    if (m->mr_handle) dpu_sdk_deregister_mr(m->mr_handle);
    dpu_sdk_free_device_memory(m->ptr);
#else
    free(m->ptr);
#endif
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
#ifdef KCCL_HAVE_DPU_SDK
    dpu_sdk_register_mr(ptr, size, &m->mr_handle);
    m->rkey        = dpu_sdk_get_rkey(m->mr_handle);
    m->remote_addr = dpu_sdk_get_remote_addr(m->mr_handle);
#endif
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_mem_deregister(kccl_memory_t handle) {
    dpu_memory_t* m = (dpu_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_DPU_SDK
    if (m->mr_handle) dpu_sdk_deregister_mr(m->mr_handle);
#endif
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

#ifdef KCCL_HAVE_DPU_SDK
    if (transport == KCCL_TRANSPORT_INTRA_NODE)
        dpu_sdk_p2p_channel_open(peer_rank, &ch->p2p_handle);
    else
        dpu_sdk_rdma_channel_open(peer_rank, &ch->rdma_ctx);
#endif

    *ch_out = (kccl_channel_t)ch;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_channel_destroy(kccl_channel_t ch) {
    dpu_channel_t* c = (dpu_channel_t*)ch;
    if (!c) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_DPU_SDK
    if (c->transport == KCCL_TRANSPORT_INTRA_NODE)
        dpu_sdk_p2p_channel_close(c->p2p_handle);
    else
        dpu_sdk_rdma_channel_close(c->rdma_ctx);
#endif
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
#ifdef KCCL_HAVE_DPU_SDK
    dpu_sdk_alloc_atomic_counter(&s->counter_handle);
    s->remote_addr = dpu_sdk_get_atomic_addr(s->counter_handle);
    s->rkey        = dpu_sdk_get_atomic_rkey(s->counter_handle);
#endif
    *sem_out = (kccl_semaphore_t)s;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_sem_destroy(kccl_semaphore_t sem) {
    dpu_semaphore_t* s = (dpu_semaphore_t*)sem;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_DPU_SDK
    dpu_sdk_free_atomic_counter(s->counter_handle);
#endif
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

#ifdef KCCL_HAVE_DPU_SDK
    dpu_channel_t* ch = (dpu_channel_t*)channel;
    dpu_memory_t*  rm = (dpu_memory_t*)(remote_buf ? remote_buf->mem_handle : NULL);
    dpu_stream_t*  st = (dpu_stream_t*)stream;

    if (ch && ch->transport == KCCL_TRANSPORT_INTRA_NODE) {
        return DPU_SDK_OK(dpu_sdk_p2p_dma_transfer(
            ch->p2p_handle,
            local_buf->ptr,
            rm ? rm->remote_addr : (uint64_t)remote_buf->ptr,
            size,
            st ? st->queue : NULL
        ));
    } else if (ch) {
        return DPU_SDK_OK(dpu_sdk_rdma_write(
            ch->rdma_ctx,
            local_buf->ptr,
            rm->rkey, rm->remote_addr, size
        ));
    }
    return KCCL_ERR_INTERNAL;
#else
    (void)channel; (void)stream;
    if (remote_buf && remote_buf->ptr && remote_buf->ptr != local_buf->ptr)
        memcpy(remote_buf->ptr, local_buf->ptr, size);
    return KCCL_SUCCESS;
#endif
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

#ifdef KCCL_HAVE_DPU_SDK
    dpu_channel_t* ch = (dpu_channel_t*)channel;
    dpu_memory_t*  rm = (dpu_memory_t*)remote_buf->mem_handle;
    (void)stream;
    return DPU_SDK_OK(dpu_sdk_rdma_read(ch->rdma_ctx, local_buf->ptr,
                                        rm->rkey, rm->remote_addr, size));
#else
    (void)channel; (void)stream;
    memcpy(local_buf->ptr, remote_buf->ptr, size);
    return KCCL_SUCCESS;
#endif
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

#ifdef KCCL_HAVE_DPU_SDK
    return DPU_SDK_OK(dpu_sdk_rdma_atomic_fetch_add(ch->rdma_ctx, s->rkey, s->remote_addr, 1ULL));
#else
    /* Credit our own slot in the receiver's semaphore, so the receiver can
     * tell this signal apart from one sent by a different peer in the same
     * step. */
    int me = (ch->local_rank >= 0 && ch->local_rank < DPU_SEM_MAX_RANKS)
             ? ch->local_rank : 0;
    atomic_fetch_add_explicit(&s->count[me], 1, memory_order_release);
    return KCCL_SUCCESS;
#endif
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

#ifdef KCCL_HAVE_DPU_SDK
    (void)src_rank;
    return DPU_SDK_OK(dpu_sdk_poll_semaphore(s->counter_handle, expected, timeout_us));
#else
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
#endif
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

#ifdef KCCL_HAVE_DPU_SDK
    dpu_memory_t* rm = (dpu_memory_t*)remote_buf->mem_handle;
    return DPU_SDK_OK(dpu_sdk_rdma_read(((dpu_channel_t*)channel)->rdma_ctx,
                                        local_buf->ptr, rm->rkey,
                                        rm->remote_addr + offset, size));
#else
    memcpy(local_buf->ptr, (char*)remote_buf->ptr + offset, size);
    return KCCL_SUCCESS;
#endif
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

#ifdef KCCL_HAVE_DPU_SDK
    dpu_memory_t* rm = (dpu_memory_t*)remote_buf->mem_handle;
    return DPU_SDK_OK(dpu_sdk_rdma_write(((dpu_channel_t*)channel)->rdma_ctx,
                                         local_buf->ptr, rm->rkey,
                                         rm->remote_addr + offset, size));
#else
    memcpy((char*)remote_buf->ptr + offset, local_buf->ptr, size);
    return KCCL_SUCCESS;
#endif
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

#ifdef KCCL_HAVE_DPU_SDK
    dpu_stream_t* st = (dpu_stream_t*)stream;
    /* In-memory reduce when both buffers live in the same memory bank */
    if (dpu_sdk_is_inmem_address(dst_buf->ptr) && dpu_sdk_is_inmem_address(src_buf->ptr)) {
        return DPU_SDK_OK(dpu_sdk_inmem_reduce(dst_buf->ptr, src_buf->ptr, count, dtype, op));
    }
    /* Vector ALU reduce */
    return DPU_SDK_OK(dpu_sdk_vector_reduce(dst_buf->ptr, src_buf->ptr, count,
                                            (dpu_sdk_dtype_t)dtype,
                                            (dpu_sdk_reduce_op_t)op,
                                            st ? st->queue : NULL));
#else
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
        case KCCL_DTYPE_FLOAT16:
        case KCCL_DTYPE_FLOAT32: _REDUCE(float);    break;
        case KCCL_DTYPE_FLOAT64: _REDUCE(double);   break;
        default: return KCCL_ERR_NOT_SUPPORTED;
    }
#undef _REDUCE
    return KCCL_SUCCESS;
#endif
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
#ifdef KCCL_HAVE_DPU_SDK
    /* Implemented via put */
    return dpu_put(channel, -1, buf, buf, nbytes, stream);
#else
    (void)channel; (void)nbytes; (void)stream;
    return KCCL_SUCCESS;
#endif
}

static kccl_result_t dpu_stream_sync(kccl_stream_t stream) {
#ifdef KCCL_HAVE_DPU_SDK
    if (!stream) return KCCL_SUCCESS;
    dpu_stream_t* st = (dpu_stream_t*)stream;
    return DPU_SDK_OK(dpu_sdk_queue_sync(st->queue));
#else
    (void)stream;
    return KCCL_SUCCESS;
#endif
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
