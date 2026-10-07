/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_plugin_npu.c - K-NPU Plugin Template (L1)
 *
 * Plugin template for a K-NPU class accelerator: an NPU with high-bandwidth
 * device memory, an intra-node P2P interconnect, an inter-node RDMA path and,
 * optionally, an in-memory (processing-in-memory) reduce unit.
 *
 * It registers all eight KCCL primitives.  Without a vendor SDK it compiles
 * in CPU-fallback mode (host memory, memcpy, C11 atomics), so the L3
 * algorithms and the test suite run unchanged against this plugin.  A vendor
 * replaces the placeholder npu_sdk_* calls below with its own SDK and defines
 * KCCL_HAVE_NPU_SDK to enable the device paths.
 *
 * Transport mapping (SDK build):
 *   intra-node : device P2P DMA        -> npu_sdk_p2p_transfer()
 *   inter-node : RDMA one-sided ops    -> npu_sdk_rdma_write() / npu_sdk_rdma_read()
 *   reduce     : in-memory reduce unit -> npu_sdk_inmem_reduce()
 *                vector ALU            -> npu_sdk_vector_reduce()
 *
 * Build:
 *   cmake -DKCCL_BUILD_NPU_PLUGIN=ON                            (CPU-fallback)
 *   NPU_SDK_ROOT=/path/to/sdk cmake -DKCCL_BUILD_NPU_PLUGIN=ON  (with SDK)
 *
 * Environment variables:
 *   KCCL_NPU_DEVICE_ID       : device index (default 0; cfg->device_id wins)
 *   KCCL_NPU_IB_IFNAME       : RDMA interface name (default "ib0")
 *   KCCL_NPU_BOOTSTRAP_IP    : RDMA connection bootstrap IP (default 127.0.0.1)
 *   KCCL_NPU_BOOTSTRAP_PORT  : RDMA connection bootstrap base port (default 51000)
 *   KCCL_NPU_INMEM_REDUCE    : "0" disables the in-memory reduce path (default 1)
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
#include <unistd.h>
#include <errno.h>

#include "kccl/kccl_primitives.h"
#include "kccl/kccl_types.h"

/* =========================================================================
 * Vendor SDK placeholders
 *
 * The names below are generic placeholders, not a real API.  A vendor maps
 * each one onto its SDK (typically via a thin wrapper header named
 * <npu_sdk.h>) and defines KCCL_HAVE_NPU_SDK.  Assumed semantics:
 *
 *   Types
 *     npu_sdk_device_t        opaque device handle
 *     npu_sdk_queue_t         command queue / stream handle
 *     npu_sdk_mr_t            registered memory region handle
 *     npu_sdk_rdma_ctx_t      per-peer RDMA context (QP + connection state)
 *     npu_sdk_p2p_handle_t    intra-node P2P channel or IPC memory handle
 *     npu_sdk_atomic_t        hardware atomic counter handle
 *     npu_sdk_inmem_ctx_t     in-memory (PIM) reduce context
 *     npu_sdk_devaddr_t       64-bit device address
 *     npu_sdk_dtype_t, npu_sdk_reduce_op_t
 *                             SDK element type / reduction op enums, assumed
 *                             castable from kccl_dtype_t / kccl_reduce_op_t
 *   Status codes
 *     NPU_SDK_SUCCESS, NPU_SDK_ERR_OUT_OF_MEMORY, NPU_SDK_ERR_INVALID_ARG,
 *     NPU_SDK_ERR_TIMEOUT     integer return codes; anything else = internal error
 *     NPU_SDK_MEM_FLAG_DEFAULT default allocation flags
 *
 *   Device lifecycle
 *     npu_sdk_device_open(id, &dev)                 open device `id`
 *     npu_sdk_device_close(dev)                     close device
 *     npu_sdk_inmem_context_create(dev, &ctx)       create in-memory reduce context
 *     npu_sdk_inmem_context_destroy(ctx)            destroy it
 *   Memory
 *     npu_sdk_alloc_device_memory(dev, &ptr, size, flags)   allocate device memory
 *     npu_sdk_free_device_memory(dev, ptr)
 *     npu_sdk_alloc_pinned_host_memory(&ptr, size)  pinned, RDMA-able host memory
 *     npu_sdk_free_pinned_host_memory(ptr)
 *     npu_sdk_get_inmem_address(dev, ptr, &addr)    bank-local address for the
 *                                                   in-memory reduce unit
 *     npu_sdk_p2p_export_mem_handle(dev, ptr, &h)   export an IPC handle for peers
 *     npu_sdk_p2p_free_mem_handle(h)
 *     npu_sdk_rdma_register_memory(dev, ptr, size, &mr, &rkey, &raddr)
 *                                                   register for RDMA; returns
 *                                                   remote key and address
 *     npu_sdk_rdma_deregister_memory(mr)
 *   Channels
 *     npu_sdk_p2p_channel_open(dev, peer_dev, &ch)  open intra-node P2P channel
 *     npu_sdk_p2p_channel_close(ch)
 *     npu_sdk_p2p_unmap_remote_memory(dev, ptr)     unmap a peer mapping
 *     npu_sdk_rdma_context_create(dev, ifname, &ctx) create RDMA context on `ifname`
 *     npu_sdk_rdma_connect(ctx, "ip:port")          connect QP to peer via bootstrap
 *     npu_sdk_rdma_context_destroy(ctx)
 *   Data movement (one-sided)
 *     npu_sdk_p2p_transfer(dev, ch, dst_addr, src_addr, size, queue)
 *                                                   DMA between local/peer device
 *                                                   memory; NULL queue = default
 *     npu_sdk_rdma_write(ctx, src_ptr, size, rkey, raddr)   RDMA write to peer
 *     npu_sdk_rdma_read(ctx, dst_ptr, size, rkey, raddr)    RDMA read from peer
 *   Synchronisation
 *     npu_sdk_alloc_atomic_counter(dev, &ctr, &addr, &rkey)  hardware counter
 *                                                   exposed for RDMA atomics
 *     npu_sdk_free_atomic_counter(dev, ctr)
 *     npu_sdk_atomic_fetch_add(dev, ctr, inc)       local atomic add
 *     npu_sdk_rdma_atomic_fetch_add(ctx, rkey, raddr, inc)   remote atomic add
 *     npu_sdk_poll_atomic_counter(dev, ctr, expected, timeout_us)
 *                                                   block until ctr >= expected
 *     npu_sdk_queue_sync(queue)                     drain a command queue
 *   Reduction
 *     npu_sdk_inmem_reduce(ctx, dst_addr, src_addr, count, dtype, op)
 *                                                   dst = op(dst, src) inside memory
 *     npu_sdk_vector_reduce(dev, dst_addr, src_addr, count, dtype, op, queue)
 *                                                   dst = op(dst, src) on vector ALU
 * ========================================================================= */
#ifdef KCCL_HAVE_NPU_SDK
#  include <npu_sdk.h>

/* Map SDK status codes onto KCCL results. */
static inline kccl_result_t npu_sdk_to_kccl(int r) {
    if (r == NPU_SDK_SUCCESS)           return KCCL_SUCCESS;
    if (r == NPU_SDK_ERR_OUT_OF_MEMORY) return KCCL_ERR_OUT_OF_MEMORY;
    if (r == NPU_SDK_ERR_INVALID_ARG)   return KCCL_ERR_INVALID_ARGUMENT;
    if (r == NPU_SDK_ERR_TIMEOUT)       return KCCL_ERR_TIMEOUT;
    return KCCL_ERR_INTERNAL;
}
#define NPU_SDK_CHECK(expr)                                              \
    do {                                                                 \
        int _r = (expr);                                                 \
        if (_r != NPU_SDK_SUCCESS) {                                     \
            fprintf(stderr, "[KCCL:npu] SDK error %d at %s:%d\n",       \
                    _r, __FILE__, __LINE__);                             \
            return npu_sdk_to_kccl(_r);                                  \
        }                                                                \
    } while (0)

#else /* !KCCL_HAVE_NPU_SDK: opaque placeholder types for the fallback build */
typedef void* npu_sdk_device_t;
typedef void* npu_sdk_queue_t;
typedef void* npu_sdk_mr_t;
typedef void* npu_sdk_rdma_ctx_t;
typedef void* npu_sdk_p2p_handle_t;
typedef void* npu_sdk_atomic_t;
typedef void* npu_sdk_inmem_ctx_t;
typedef unsigned long long npu_sdk_devaddr_t;
#define NPU_SDK_CHECK(expr) (void)(expr)
#endif /* KCCL_HAVE_NPU_SDK */

/* =========================================================================
 * Internal types
 * ========================================================================= */

/* Within a single collective, different peers signal the same receiver (the
 * ring's pre-barrier uses XOR peers, the ring steps use the neighbour).  With
 * one counter the receiver cannot tell the senders apart, and a wait can be
 * released by the wrong signal.  Hence one slot per source rank, exactly as
 * in the CPU reference plugin. */
#define NPU_SEM_MAX_RANKS 64

/* Memory handle */
typedef struct kccl_memory_s {
    void*                ptr;            /* host-accessible pointer            */
    size_t               size;
    int                  is_registered;  /* externally owned memory            */
    int                  on_device;      /* allocated in device memory         */

    /* In-memory reduce address (bank-local, used by npu_sdk_inmem_reduce) */
    npu_sdk_devaddr_t    inmem_addr;
    int                  has_inmem;

    /* P2P IPC handle (intra-node sharing) */
#ifdef KCCL_HAVE_NPU_SDK
    npu_sdk_p2p_handle_t p2p_handle;
    int                  p2p_exported;
#endif

    /* RDMA registration (inter-node) */
    npu_sdk_mr_t         mr_handle;
    uint32_t             rkey;
    npu_sdk_devaddr_t    remote_addr;    /* address peers use for RDMA         */
    int                  rdma_registered;
} npu_memory_t;

/* Channel handle */
typedef struct kccl_channel_s {
    int  peer_rank;
    int  local_rank;     /* our rank: signal() credits the sender's slot     */
    int  is_intranode;

#ifdef KCCL_HAVE_NPU_SDK
    /* intra-node: device P2P */
    npu_sdk_p2p_handle_t p2p_ch;            /* P2P channel handle            */
    void*                peer_mapped;       /* local mapping of peer memory  */
    size_t               peer_mapped_size;

    /* inter-node: RDMA */
    npu_sdk_rdma_ctx_t   rdma_ctx;          /* RDMA context                  */
    int                  ib_qp_ready;       /* QP reached RTS                */

    /* Peer memory info (exchanged at setup) */
    uint32_t             remote_rkey;
    npu_sdk_devaddr_t    remote_rdma_addr;
#endif

    /* Peer semaphore address (target of the RDMA atomic in signal()) */
    uint32_t             remote_sem_rkey;
    uint64_t             remote_sem_addr;
    int                  remote_sem_valid;
} npu_channel_t;

/* Semaphore */
typedef struct kccl_semaphore_s {
    /* CPU-polled per-source counters */
    volatile atomic_uint_fast64_t count[NPU_SEM_MAX_RANKS];
    int   owner_rank;

#ifdef KCCL_HAVE_NPU_SDK
    /* Hardware atomic counter (target of npu_sdk_atomic_fetch_add) */
    npu_sdk_atomic_t   hw_counter;
    npu_sdk_devaddr_t  counter_addr;        /* RDMA-visible address          */
    uint32_t           counter_rkey;
    int                hw_valid;
#endif
} npu_semaphore_t;

/* Stream (command queue) */
typedef struct kccl_stream_s {
#ifdef KCCL_HAVE_NPU_SDK
    npu_sdk_queue_t queue;
    int             valid;
#endif
    int dummy;
} npu_stream_t;

/* =========================================================================
 * Global plugin state
 * ========================================================================= */
static struct {
    int             initialized;
    kccl_config_t   cfg;
    int             device_id;
    int             inmem_reduce_enabled;  /* use npu_sdk_inmem_reduce      */
    pthread_mutex_t lock;

    char            ib_ifname[64];
    char            bootstrap_ip[64];
    int             bootstrap_port;

#ifdef KCCL_HAVE_NPU_SDK
    npu_sdk_device_t    device;
    npu_sdk_inmem_ctx_t inmem_ctx;
    int                 inmem_available;
#endif
} g_npu = {
    .initialized = 0,
    .lock        = PTHREAD_MUTEX_INITIALIZER,
};

/* =========================================================================
 * Helpers
 * ========================================================================= */

static inline uint64_t npu_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static const char* npu_env(const char* key, const char* def) {
    const char* v = getenv(key);
    return v ? v : def;
}

/* =========================================================================
 * Lifecycle
 * ========================================================================= */

static kccl_result_t npu_init(kccl_config_t* cfg) {
    pthread_mutex_lock(&g_npu.lock);
    if (g_npu.initialized) {
        pthread_mutex_unlock(&g_npu.lock);
        return KCCL_SUCCESS;
    }

    g_npu.cfg       = *cfg;
    g_npu.device_id = cfg->device_id >= 0 ? cfg->device_id
                    : atoi(npu_env("KCCL_NPU_DEVICE_ID", "0"));

    strncpy(g_npu.ib_ifname,
            npu_env("KCCL_NPU_IB_IFNAME", "ib0"),
            sizeof(g_npu.ib_ifname) - 1);
    strncpy(g_npu.bootstrap_ip,
            npu_env("KCCL_NPU_BOOTSTRAP_IP", "127.0.0.1"),
            sizeof(g_npu.bootstrap_ip) - 1);
    g_npu.bootstrap_port = atoi(npu_env("KCCL_NPU_BOOTSTRAP_PORT", "51000"));
    g_npu.inmem_reduce_enabled =
        (strcmp(npu_env("KCCL_NPU_INMEM_REDUCE", "1"), "0") != 0);

#ifdef KCCL_HAVE_NPU_SDK
    /* Open the device */
    NPU_SDK_CHECK(npu_sdk_device_open(g_npu.device_id, &g_npu.device));

    /* Set up the in-memory reduce context */
    g_npu.inmem_available = 0;
    if (g_npu.inmem_reduce_enabled) {
        if (npu_sdk_inmem_context_create(g_npu.device, &g_npu.inmem_ctx)
            == NPU_SDK_SUCCESS) {
            g_npu.inmem_available = 1;
            fprintf(stderr, "[KCCL:npu] in-memory reduce context initialized\n");
        } else {
            fprintf(stderr, "[KCCL:npu] in-memory reduce not available on this device\n");
        }
    }
#endif

    g_npu.initialized = 1;
    pthread_mutex_unlock(&g_npu.lock);

    fprintf(stderr, "[KCCL:npu] Initialized  device=%d  ib=%s"
            "  inmem_reduce=%s  sdk=%s\n",
            g_npu.device_id,
            g_npu.ib_ifname,
            g_npu.inmem_reduce_enabled ? "ON" : "OFF",
#ifdef KCCL_HAVE_NPU_SDK
            "vendor"
#else
            "CPU-fallback"
#endif
    );
    return KCCL_SUCCESS;
}

static kccl_result_t npu_finalize(void) {
    pthread_mutex_lock(&g_npu.lock);
    if (!g_npu.initialized) {
        pthread_mutex_unlock(&g_npu.lock);
        return KCCL_SUCCESS;
    }
#ifdef KCCL_HAVE_NPU_SDK
    if (g_npu.inmem_available)
        npu_sdk_inmem_context_destroy(g_npu.inmem_ctx);
    npu_sdk_device_close(g_npu.device);
#endif
    g_npu.initialized = 0;
    pthread_mutex_unlock(&g_npu.lock);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Memory management
 * ========================================================================= */

static kccl_result_t npu_mem_alloc(kccl_memory_t* handle_out,
                                    size_t size,
                                    kccl_mem_flags_t flags) {
    npu_memory_t* m = calloc(1, sizeof(npu_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;

    m->size = size;

#ifdef KCCL_HAVE_NPU_SDK
    int device_mem = (flags & KCCL_MEM_DEVICE) != 0;

    if (device_mem) {
        /* Device memory */
        NPU_SDK_CHECK(npu_sdk_alloc_device_memory(g_npu.device,
                                                  &m->ptr, size,
                                                  NPU_SDK_MEM_FLAG_DEFAULT));
        m->on_device = 1;

        /* Bank-local address for the in-memory reduce unit (may differ
         * from the device pointer) */
        if (g_npu.inmem_available) {
            if (npu_sdk_get_inmem_address(g_npu.device, m->ptr,
                                          &m->inmem_addr) == NPU_SDK_SUCCESS)
                m->has_inmem = 1;
        }

        /* Export a P2P IPC handle for intra-node sharing */
        if (flags & KCCL_MEM_PEER_READABLE) {
            if (npu_sdk_p2p_export_mem_handle(g_npu.device, m->ptr,
                                              &m->p2p_handle) == NPU_SDK_SUCCESS)
                m->p2p_exported = 1;
        }
    } else {
        /* Pinned host memory (RDMA-able) */
        NPU_SDK_CHECK(npu_sdk_alloc_pinned_host_memory(&m->ptr, size));
        m->on_device = 0;
    }

    /* RDMA registration (inter-node transfers) */
    if (flags & (KCCL_MEM_PEER_READABLE | KCCL_MEM_PEER_WRITABLE)) {
        if (npu_sdk_rdma_register_memory(g_npu.device, m->ptr, size,
                                         &m->mr_handle,
                                         &m->rkey,
                                         &m->remote_addr) == NPU_SDK_SUCCESS)
            m->rdma_registered = 1;
    }
#else
    (void)flags;
    /* CPU fallback */
    m->ptr = calloc(1, size);
    if (!m->ptr) { free(m); return KCCL_ERR_OUT_OF_MEMORY; }
    m->on_device = 0;
#endif

    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t npu_mem_free(kccl_memory_t handle) {
    npu_memory_t* m = (npu_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
    if (!m->is_registered && m->ptr) {
#ifdef KCCL_HAVE_NPU_SDK
        if (m->rdma_registered)
            npu_sdk_rdma_deregister_memory(m->mr_handle);
        if (m->p2p_exported)
            npu_sdk_p2p_free_mem_handle(m->p2p_handle);
        if (m->on_device)
            npu_sdk_free_device_memory(g_npu.device, m->ptr);
        else
            npu_sdk_free_pinned_host_memory(m->ptr);
#else
        free(m->ptr);
#endif
    }
    free(m);
    return KCCL_SUCCESS;
}

static kccl_result_t npu_mem_register(kccl_memory_t* handle_out,
                                       void* ptr, size_t size,
                                       kccl_mem_flags_t flags) {
    npu_memory_t* m = calloc(1, sizeof(npu_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;
    m->ptr           = ptr;
    m->size          = size;
    m->is_registered = 1;
#ifdef KCCL_HAVE_NPU_SDK
    if (flags & (KCCL_MEM_PEER_READABLE | KCCL_MEM_PEER_WRITABLE)) {
        if (npu_sdk_rdma_register_memory(g_npu.device, ptr, size,
                                         &m->mr_handle,
                                         &m->rkey,
                                         &m->remote_addr) == NPU_SDK_SUCCESS)
            m->rdma_registered = 1;
    }
#else
    (void)flags;
#endif
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t npu_mem_deregister(kccl_memory_t handle) {
    npu_memory_t* m = (npu_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_NPU_SDK
    if (m->rdma_registered)
        npu_sdk_rdma_deregister_memory(m->mr_handle);
#endif
    free(m);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Channel management
 * ========================================================================= */

/*
 * channel_create establishes the connection to one peer.  In a real
 * deployment both sides exchange connection info through a bootstrap
 * (TCP or MPI); this template derives the peer endpoint from
 * KCCL_NPU_BOOTSTRAP_IP:KCCL_NPU_BOOTSTRAP_PORT + peer_rank.
 */
static kccl_result_t npu_channel_create(kccl_channel_t* ch_out,
                                         kccl_comm_t comm,
                                         int peer_rank,
                                         kccl_transport_t transport) {
    npu_channel_t* ch = calloc(1, sizeof(npu_channel_t));
    if (!ch) return KCCL_ERR_OUT_OF_MEMORY;

    ch->peer_rank    = peer_rank;
    /* signal() credits the sender's slot in the peer's semaphore, but the
     * primitive only receives the destination, so remember who we are. */
    ch->local_rank   = kccl_comm_get_rank(comm);
    if (ch->local_rank < 0) ch->local_rank = 0;
    ch->is_intranode = (transport == KCCL_TRANSPORT_INTRA_NODE
                     || transport == KCCL_TRANSPORT_AUTO);

#ifdef KCCL_HAVE_NPU_SDK
    if (ch->is_intranode) {
        /* intra-node: device P2P channel to the peer device */
        NPU_SDK_CHECK(npu_sdk_p2p_channel_open(g_npu.device,
                                               peer_rank,   /* peer device index */
                                               &ch->p2p_ch));

        fprintf(stderr, "[KCCL:npu] P2P channel opened -> rank %d\n",
                peer_rank);
    } else {
        /* inter-node: RDMA context on the configured interface */
        NPU_SDK_CHECK(npu_sdk_rdma_context_create(g_npu.device,
                                                  g_npu.ib_ifname,
                                                  &ch->rdma_ctx));

        /* Create and connect the QP (QP info exchanged via bootstrap) */
        char peer_addr[128];
        snprintf(peer_addr, sizeof(peer_addr), "%s:%d",
                 g_npu.bootstrap_ip,
                 g_npu.bootstrap_port + peer_rank);
        NPU_SDK_CHECK(npu_sdk_rdma_connect(ch->rdma_ctx, peer_addr));
        ch->ib_qp_ready = 1;

        fprintf(stderr, "[KCCL:npu] RDMA channel opened -> rank %d (%s)\n",
                peer_rank, peer_addr);
    }
#endif

    *ch_out = (kccl_channel_t)ch;
    return KCCL_SUCCESS;
}

static kccl_result_t npu_channel_destroy(kccl_channel_t ch) {
    npu_channel_t* c = (npu_channel_t*)ch;
    if (!c) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_NPU_SDK
    if (c->is_intranode) {
        if (c->peer_mapped)
            npu_sdk_p2p_unmap_remote_memory(g_npu.device, c->peer_mapped);
        npu_sdk_p2p_channel_close(c->p2p_ch);
    } else {
        if (c->ib_qp_ready)
            npu_sdk_rdma_context_destroy(c->rdma_ctx);
    }
#endif
    free(c);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Semaphore management
 * ========================================================================= */

static kccl_result_t npu_sem_create(kccl_semaphore_t* sem_out,
                                     kccl_comm_t comm) {
    (void)comm;
    npu_semaphore_t* s = calloc(1, sizeof(npu_semaphore_t));
    if (!s) return KCCL_ERR_OUT_OF_MEMORY;
    for (int i = 0; i < NPU_SEM_MAX_RANKS; i++) atomic_init(&s->count[i], 0);

#ifdef KCCL_HAVE_NPU_SDK
    /* Hardware atomic counter: the target of the inter-node RDMA
     * atomic fetch-add issued by signal() */
    if (npu_sdk_alloc_atomic_counter(g_npu.device,
                                     &s->hw_counter,
                                     &s->counter_addr,
                                     &s->counter_rkey) == NPU_SDK_SUCCESS)
        s->hw_valid = 1;
#endif

    *sem_out = (kccl_semaphore_t)s;
    return KCCL_SUCCESS;
}

static kccl_result_t npu_sem_destroy(kccl_semaphore_t sem) {
    npu_semaphore_t* s = (npu_semaphore_t*)sem;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_NPU_SDK
    if (s->hw_valid)
        npu_sdk_free_atomic_counter(g_npu.device, s->hw_counter);
#endif
    free(s);
    return KCCL_SUCCESS;
}

static kccl_result_t npu_sem_get_value(kccl_semaphore_t sem, uint64_t* val) {
    npu_semaphore_t* s = (npu_semaphore_t*)sem;
    if (!s || !val) return KCCL_ERR_INVALID_ARGUMENT;
    /* Total signals received from every source: the counter is per-source,
     * so there is no single "the" value. */
    uint64_t sum = 0;
    for (int i = 0; i < NPU_SEM_MAX_RANKS; i++)
        sum += (uint64_t)atomic_load_explicit(&s->count[i], memory_order_acquire);
    *val = sum;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Stream sync
 * ========================================================================= */

static kccl_result_t npu_stream_sync(kccl_stream_t stream) {
#ifdef KCCL_HAVE_NPU_SDK
    npu_stream_t* st = (npu_stream_t*)stream;
    if (st && st->valid)
        NPU_SDK_CHECK(npu_sdk_queue_sync(st->queue));
#else
    (void)stream;
#endif
    return KCCL_SUCCESS;
}

/* =========================================================================
 * 8 Primitives
 * ========================================================================= */

/* ── Primitive 1: PUT ────────────────────────────────────────────────────── */
/*
 * intra-node:
 *   npu_sdk_p2p_transfer(dev, ch, dst_addr, src_addr, size, queue)
 *   -> P2P DMA into the peer's device memory, no host involvement.
 *
 * inter-node:
 *   npu_sdk_rdma_write(ctx, src_ptr, size, rkey, raddr)
 *   -> one-sided RDMA write.
 */
static kccl_result_t npu_put(kccl_channel_t channel,
                              int dst_rank,
                              kccl_buffer_t* local_buf,
                              kccl_buffer_t* remote_buf,
                              size_t size,
                              kccl_stream_t stream) {
    (void)dst_rank;
    if (!local_buf || !local_buf->ptr || size == 0)
        return KCCL_ERR_INVALID_ARGUMENT;

    npu_channel_t* ch  = (npu_channel_t*)channel;
    npu_stream_t*  st  = (npu_stream_t*)stream;

#ifdef KCCL_HAVE_NPU_SDK
    if (ch && ch->is_intranode) {
        /* P2P DMA straight into the peer's device memory */
        npu_memory_t* rm = remote_buf
                         ? (npu_memory_t*)remote_buf->mem_handle
                         : NULL;
        npu_sdk_devaddr_t dst_addr = rm ? rm->inmem_addr : 0;
        if (!dst_addr && remote_buf)
            dst_addr = (npu_sdk_devaddr_t)remote_buf->ptr;

        NPU_SDK_CHECK(npu_sdk_p2p_transfer(
            g_npu.device,
            ch->p2p_ch,
            dst_addr,                             /* peer device address  */
            (npu_sdk_devaddr_t)local_buf->ptr,    /* local device address */
            size,
            st && st->valid ? st->queue : NULL
        ));
        return KCCL_SUCCESS;
    }

    if (ch && !ch->is_intranode) {
        /* RDMA write into the remote node's device memory */
        npu_memory_t* rm = remote_buf
                         ? (npu_memory_t*)remote_buf->mem_handle
                         : NULL;
        uint32_t          rkey  = rm ? rm->rkey        : ch->remote_rkey;
        npu_sdk_devaddr_t raddr = rm ? rm->remote_addr : ch->remote_rdma_addr;

        NPU_SDK_CHECK(npu_sdk_rdma_write(
            ch->rdma_ctx,
            local_buf->ptr, size,
            rkey, raddr
        ));
        return KCCL_SUCCESS;
    }
#else
    (void)ch; (void)st;
#endif

    /* CPU fallback */
    if (remote_buf && remote_buf->ptr && remote_buf->ptr != local_buf->ptr)
        memcpy(remote_buf->ptr, local_buf->ptr, size);
    return KCCL_SUCCESS;
}

/* ── Primitive 2: GET ────────────────────────────────────────────────────── */
/*
 * intra-node: npu_sdk_p2p_transfer in the opposite direction (local receives)
 * inter-node: npu_sdk_rdma_read (one-sided pull)
 */
static kccl_result_t npu_get(kccl_channel_t channel,
                              int src_rank,
                              kccl_buffer_t* local_buf,
                              kccl_buffer_t* remote_buf,
                              size_t size,
                              kccl_stream_t stream) {
    (void)src_rank;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;

    npu_channel_t* ch = (npu_channel_t*)channel;
    npu_stream_t*  st = (npu_stream_t*)stream;

#ifdef KCCL_HAVE_NPU_SDK
    if (ch && ch->is_intranode) {
        /* P2P: peer -> local (pull) */
        npu_memory_t* rm = (npu_memory_t*)remote_buf->mem_handle;
        NPU_SDK_CHECK(npu_sdk_p2p_transfer(
            g_npu.device, ch->p2p_ch,
            (npu_sdk_devaddr_t)local_buf->ptr,
            rm ? rm->inmem_addr : (npu_sdk_devaddr_t)remote_buf->ptr,
            size,
            st && st->valid ? st->queue : NULL
        ));
        return KCCL_SUCCESS;
    }

    if (ch && !ch->is_intranode) {
        /* RDMA read (pull) */
        npu_memory_t* rm = (npu_memory_t*)remote_buf->mem_handle;
        uint32_t          rkey  = rm ? rm->rkey        : ch->remote_rkey;
        npu_sdk_devaddr_t raddr = rm ? rm->remote_addr : ch->remote_rdma_addr;
        NPU_SDK_CHECK(npu_sdk_rdma_read(ch->rdma_ctx,
                                        local_buf->ptr, size,
                                        rkey, raddr));
        return KCCL_SUCCESS;
    }
#else
    (void)ch; (void)st;
#endif

    memcpy(local_buf->ptr, remote_buf->ptr, size);
    return KCCL_SUCCESS;
}

/* ── Primitive 3: SIGNAL ─────────────────────────────────────────────────── */
/*
 * intra-node: CPU atomic fetch-add on the shared semaphore, or a hardware
 *             atomic counter increment
 * inter-node: RDMA atomic fetch-add on the peer's hardware counter.
 *             Must be issued after the put completes (release semantics).
 */
static kccl_result_t npu_signal(kccl_channel_t channel,
                                 int dst_rank,
                                 kccl_semaphore_t sem,
                                 kccl_stream_t stream) {
    (void)dst_rank; (void)stream;
    npu_semaphore_t* s  = (npu_semaphore_t*)sem;
    npu_channel_t*   ch = (npu_channel_t*)channel;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_NPU_SDK
    if (ch && !ch->is_intranode && ch->remote_sem_valid) {
        /* RDMA atomic fetch-add: peer semaphore += 1 */
        NPU_SDK_CHECK(npu_sdk_rdma_atomic_fetch_add(
            ch->rdma_ctx,
            ch->remote_sem_rkey,
            ch->remote_sem_addr,
            1ULL          /* increment */
        ));
        return KCCL_SUCCESS;
    }

    if (s->hw_valid) {
        /* Local hardware atomic counter increment */
        NPU_SDK_CHECK(npu_sdk_atomic_fetch_add(g_npu.device, s->hw_counter, 1ULL));
        return KCCL_SUCCESS;
    }
#endif

    /* CPU fallback: credit our own slot in the receiver's semaphore, so the
     * receiver can tell this signal apart from one sent by a different peer
     * in the same step. */
    int me = (ch && ch->local_rank >= 0 && ch->local_rank < NPU_SEM_MAX_RANKS)
             ? ch->local_rank : 0;
    atomic_fetch_add_explicit(&s->count[me], 1, memory_order_release);
    return KCCL_SUCCESS;
}

/* ── Primitive 4: WAIT ───────────────────────────────────────────────────── */
/*
 * Hardware poll:  npu_sdk_poll_atomic_counter(dev, ctr, expected, timeout_us)
 *                 the device polls, no CPU busy-wait
 * CPU fallback:   spin-wait with sched_yield on the source rank's slot
 */
static kccl_result_t npu_wait(kccl_channel_t channel,
                               int src_rank,
                               kccl_semaphore_t sem,
                               uint64_t expected,
                               uint64_t timeout_us,
                               kccl_stream_t stream) {
    (void)channel; (void)stream;
    npu_semaphore_t* s = (npu_semaphore_t*)sem;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_NPU_SDK
    if (s->hw_valid) {
        /* Hardware atomic counter polling */
        int r = npu_sdk_poll_atomic_counter(g_npu.device,
                                            s->hw_counter,
                                            expected,
                                            timeout_us);
        return npu_sdk_to_kccl(r);
    }
#endif

    /* CPU spin-wait: only count signals from the peer we are waiting on */
    const int src = (src_rank >= 0 && src_rank < NPU_SEM_MAX_RANKS) ? src_rank : 0;
    uint64_t t0 = npu_now_us();
    for (;;) {
        uint64_t cur = (uint64_t)atomic_load_explicit(&s->count[src],
                                                       memory_order_acquire);
        if (cur >= expected) return KCCL_SUCCESS;
        if (timeout_us > 0 && (npu_now_us() - t0) >= timeout_us) {
            fprintf(stderr,
                    "[KCCL:npu] wait timeout: src=%d expected=%llu got=%llu\n",
                    src, (unsigned long long)expected, (unsigned long long)cur);
            return KCCL_ERR_TIMEOUT;
        }
        sched_yield();
    }
}

/* ── Primitive 5: READ ───────────────────────────────────────────────────── */
static kccl_result_t npu_read(kccl_channel_t channel,
                               int src_rank,
                               kccl_buffer_t* local_buf,
                               kccl_buffer_t* remote_buf,
                               size_t offset, size_t size,
                               kccl_stream_t stream) {
    (void)src_rank;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size)
        return KCCL_ERR_INVALID_ARGUMENT;

    npu_channel_t* ch = (npu_channel_t*)channel;
    npu_stream_t*  st = (npu_stream_t*)stream;

#ifdef KCCL_HAVE_NPU_SDK
    if (ch && !ch->is_intranode) {
        npu_memory_t* rm = (npu_memory_t*)remote_buf->mem_handle;
        uint32_t          rkey = rm ? rm->rkey        : ch->remote_rkey;
        npu_sdk_devaddr_t ra   = rm ? rm->remote_addr : ch->remote_rdma_addr;
        NPU_SDK_CHECK(npu_sdk_rdma_read(ch->rdma_ctx,
                                        local_buf->ptr, size,
                                        rkey, ra + offset));
        return KCCL_SUCCESS;
    }
    if (ch && ch->is_intranode) {
        npu_memory_t* rm = (npu_memory_t*)remote_buf->mem_handle;
        NPU_SDK_CHECK(npu_sdk_p2p_transfer(
            g_npu.device, ch->p2p_ch,
            (npu_sdk_devaddr_t)local_buf->ptr,
            (rm ? rm->inmem_addr : (npu_sdk_devaddr_t)remote_buf->ptr) + offset,
            size,
            st && st->valid ? st->queue : NULL
        ));
        return KCCL_SUCCESS;
    }
#else
    (void)ch; (void)st;
#endif

    memcpy(local_buf->ptr, (char*)remote_buf->ptr + offset, size);
    return KCCL_SUCCESS;
}

/* ── Primitive 6: WRITE ──────────────────────────────────────────────────── */
static kccl_result_t npu_write(kccl_channel_t channel,
                                int dst_rank,
                                kccl_buffer_t* local_buf,
                                kccl_buffer_t* remote_buf,
                                size_t offset, size_t size,
                                kccl_stream_t stream) {
    (void)dst_rank;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size)
        return KCCL_ERR_INVALID_ARGUMENT;

    npu_channel_t* ch = (npu_channel_t*)channel;
    npu_stream_t*  st = (npu_stream_t*)stream;

#ifdef KCCL_HAVE_NPU_SDK
    if (ch && !ch->is_intranode) {
        npu_memory_t* rm = (npu_memory_t*)remote_buf->mem_handle;
        uint32_t          rkey = rm ? rm->rkey        : ch->remote_rkey;
        npu_sdk_devaddr_t ra   = rm ? rm->remote_addr : ch->remote_rdma_addr;
        NPU_SDK_CHECK(npu_sdk_rdma_write(ch->rdma_ctx,
                                         local_buf->ptr, size,
                                         rkey, ra + offset));
        return KCCL_SUCCESS;
    }
    if (ch && ch->is_intranode) {
        npu_memory_t* rm = (npu_memory_t*)remote_buf->mem_handle;
        NPU_SDK_CHECK(npu_sdk_p2p_transfer(
            g_npu.device, ch->p2p_ch,
            (rm ? rm->inmem_addr : (npu_sdk_devaddr_t)remote_buf->ptr) + offset,
            (npu_sdk_devaddr_t)local_buf->ptr,
            size,
            st && st->valid ? st->queue : NULL
        ));
        return KCCL_SUCCESS;
    }
#else
    (void)ch; (void)st;
#endif

    memcpy((char*)remote_buf->ptr + offset, local_buf->ptr, size);
    return KCCL_SUCCESS;
}

/* ── Primitive 7: REDUCE ─────────────────────────────────────────────────── */
/*
 * In-memory reduce (preferred):
 *   npu_sdk_inmem_reduce(ctx, dst_addr, src_addr, count, dtype, op)
 *   Computed inside the memory banks, no core <-> memory traffic.
 *   Both buffers must have an in-memory address.
 *
 * Vector ALU reduce (second choice):
 *   npu_sdk_vector_reduce(dev, dst, src, count, dtype, op, queue)
 *   SIMD reduction on the device's vector unit.
 *
 * CPU scalar (fallback):
 *   Scalar loops over the supported dtypes.
 */
static kccl_result_t npu_reduce(kccl_channel_t channel,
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

    npu_stream_t* st = (npu_stream_t*)stream;

#ifdef KCCL_HAVE_NPU_SDK
    npu_memory_t* dm = (npu_memory_t*)dst_buf->mem_handle;
    npu_memory_t* sm = (npu_memory_t*)src_buf->mem_handle;

    /* Path 1: in-memory reduce */
    if (g_npu.inmem_available
        && dm && dm->has_inmem
        && sm && sm->has_inmem) {
        NPU_SDK_CHECK(npu_sdk_inmem_reduce(
            g_npu.inmem_ctx,
            dm->inmem_addr,          /* dst in-memory address */
            sm->inmem_addr,          /* src in-memory address */
            count,
            (npu_sdk_dtype_t)dtype,
            (npu_sdk_reduce_op_t)op
        ));
        return KCCL_SUCCESS;
    }

    /* Path 2: vector ALU reduce */
    NPU_SDK_CHECK(npu_sdk_vector_reduce(
        g_npu.device,
        (npu_sdk_devaddr_t)dst_buf->ptr,
        (npu_sdk_devaddr_t)src_buf->ptr,
        count,
        (npu_sdk_dtype_t)dtype,
        (npu_sdk_reduce_op_t)op,
        st && st->valid ? st->queue : NULL
    ));
    return KCCL_SUCCESS;
#else
    (void)st;
#endif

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
        default: return KCCL_ERR_NOT_SUPPORTED;                           \
        }                                                                  \
    } while(0)

    switch (dtype) {
    case KCCL_DTYPE_FLOAT32: _REDUCE(float);     break;
    case KCCL_DTYPE_FLOAT64: _REDUCE(double);    break;
    case KCCL_DTYPE_INT32:   _REDUCE(int32_t);   break;
    case KCCL_DTYPE_INT64:   _REDUCE(int64_t);   break;
    case KCCL_DTYPE_INT8:    _REDUCE(int8_t);    break;
    default: return KCCL_ERR_NOT_SUPPORTED;
    }
#undef _REDUCE
    return KCCL_SUCCESS;
}

/* ── Primitive 8: BROADCAST ──────────────────────────────────────────────── */
/*
 * The L3 algorithm handles the tree routing.  The plugin only implements a
 * single per-channel transfer, which is the put path.
 */
static kccl_result_t npu_broadcast(kccl_channel_t channel,
                                    int root_rank,
                                    kccl_buffer_t* buf,
                                    size_t count,
                                    kccl_dtype_t dtype,
                                    kccl_stream_t stream) {
    (void)root_rank;
    if (!buf || !buf->ptr) return KCCL_ERR_INVALID_ARGUMENT;
    size_t nbytes = count * kccl_dtype_size(dtype);

    return npu_put(channel, -1, buf, buf, nbytes, stream);
}

/* =========================================================================
 * Plugin registration
 * ========================================================================= */

static kccl_plugin_ops_t npu_plugin_ops = {
    /* Metadata */
    .name        = "npu",
    .version     = KCCL_VERSION_STRING,
    .device_type = KCCL_DEVICE_KNPU,

    /* Lifecycle */
    .init     = npu_init,
    .finalize = npu_finalize,

    /* Memory */
    .mem_alloc      = npu_mem_alloc,
    .mem_free       = npu_mem_free,
    .mem_register   = npu_mem_register,
    .mem_deregister = npu_mem_deregister,

    /* Channel */
    .channel_create  = npu_channel_create,
    .channel_destroy = npu_channel_destroy,

    /* 8 Primitives */
    .put       = npu_put,
    .get       = npu_get,
    .signal    = npu_signal,
    .wait      = npu_wait,
    .read      = npu_read,
    .write     = npu_write,
    .reduce    = npu_reduce,
    .broadcast = npu_broadcast,

    /* Stream */
    .stream_sync = npu_stream_sync,

    /* Semaphore */
    .sem_create    = npu_sem_create,
    .sem_destroy   = npu_sem_destroy,
    .sem_get_value = npu_sem_get_value,
};

/* Must be exported under exactly this name (KCCL_PLUGIN_ENTRY_SYMBOL). */
kccl_plugin_ops_t* kccl_plugin_register(void) {
    return &npu_plugin_ops;
}
