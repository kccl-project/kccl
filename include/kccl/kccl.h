/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl.h - Public API for Collective Communication Operations
 *
 * L4 CCL API: high-level collective operations
 * built on top of the 8 primitives (put/get/signal/wait/read/write/reduce/broadcast).
 *
 * Usage:
 *   #include <kccl/kccl.h>
 */

#pragma once

#include "kccl_types.h"
#include "kccl_primitives.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Library lifecycle
 * ========================================================================= */

/**
 * Initialize the KCCL library.
 * Must be called once before any other KCCL function.
 *
 * @param cfg   Configuration (NULL = use defaults)
 * @return KCCL_SUCCESS on success
 */
kccl_result_t kccl_init(kccl_config_t* cfg);

/**
 * Finalize the KCCL library and release all resources.
 */
kccl_result_t kccl_finalize(void);

/**
 * Get library version string.
 */
const char* kccl_version(void);

/**
 * Convert result code to human-readable string.
 */
const char* kccl_result_str(kccl_result_t result);

/* =========================================================================
 * Plugin management  (L1 plugin loading)
 * ========================================================================= */

/**
 * Load a plugin from a shared library path.
 * If path is NULL, auto-detect based on config device_type.
 *
 * @param path   Path to plugin .so (or NULL for auto-detect)
 * @param ops    Output: plugin ops table
 */
kccl_result_t kccl_plugin_load(const char* path, kccl_plugin_ops_t** ops);

/**
 * Unload a previously loaded plugin.
 */
kccl_result_t kccl_plugin_unload(kccl_plugin_ops_t* ops);

/**
 * List available plugins in default search path.
 * Caller must free the returned array.
 *
 * @param plugins  Output array of plugin names
 * @param count    Output: number of plugins found
 */
kccl_result_t kccl_plugin_list(char*** plugins, int* count);

/* =========================================================================
 * Communicator management
 * ========================================================================= */

/**
 * Create a communicator (analogous to MPI_Comm_dup / ncclComm_t).
 *
 * @param comm     Output communicator handle
 * @param nranks   Total number of ranks
 * @param rank     This process's rank
 * @param ops      Plugin ops table (loaded with kccl_plugin_load)
 * @param cfg      Configuration for this communicator
 */
kccl_result_t kccl_comm_create(
    kccl_comm_t*       comm,
    int                nranks,
    int                rank,
    kccl_plugin_ops_t* ops,
    kccl_config_t*     cfg
);

/**
 * Destroy communicator and release resources.
 */
kccl_result_t kccl_comm_destroy(kccl_comm_t comm);

/**
 * Get communicator info (rank, nranks, device type, etc.)
 */
kccl_result_t kccl_comm_get_info(kccl_comm_t comm, kccl_comm_info_t* info);

/**
 * Declare which accelerator device a rank of this communicator runs on.
 *
 * A communicator defaults to the identity map (rank r → device r), which holds
 * for a flat communicator spanning every local accelerator.  Sub-communicators
 * break it: a topology level grouping global ranks {0, 2} is created with local
 * ranks {0, 1}, so local rank 1 lives on device 2.  Plugins call
 * kccl_comm_get_rank_device() rather than assuming rank == device id.
 *
 * Must be called before kccl_comm_setup_p2p_channels(), which is where plugins
 * resolve peer devices and enable peer access.
 */
kccl_result_t kccl_comm_set_rank_device(kccl_comm_t comm, int rank, int device_id);

/* The matching query, kccl_comm_get_rank_device(), is declared in
 * kccl_primitives.h — plugins need it and include only that header. */

/* Processes elements [lo, hi) of the job described by arg. */
typedef void (*kccl_host_fn)(void* arg, size_t lo, size_t hi);

/**
 * Run fn over [0, n) on the communicator's host threads, the caller included,
 * in parts of whole multiples of `align` elements (0 means 1).  Returns when
 * every part is done.
 *
 * These are the threads the collectives reduce and copy with, sized by
 * KCCL_HOST_THREADS or cfg->num_threads and started on first use; with one
 * thread, or when another thread is using them, fn runs on the caller.
 * Plugins get the communicator from channel_create().
 */
kccl_result_t kccl_comm_host_run(kccl_comm_t comm, kccl_host_fn fn, void* arg,
                                 size_t n, size_t align);

/* =========================================================================
 * Stream (execution queue) management
 * ========================================================================= */

kccl_result_t kccl_stream_create(kccl_stream_t* stream, kccl_comm_t comm);
kccl_result_t kccl_stream_destroy(kccl_stream_t stream);
kccl_result_t kccl_stream_sync(kccl_stream_t stream);

/**
 * Adopt a queue the caller already owns as a kccl_stream_t.
 *
 * @param native_handle  A cudaStream_t for the GPU plugin, the equivalent
 *                       queue handle elsewhere.  0 / NULL is the backend's
 *                       default queue and is adopted as such, not treated as
 *                       "no stream".
 *
 * Ownership is not transferred: kccl_stream_release() frees the wrapper and
 * leaves the queue alone.  Returns KCCL_ERR_NOT_SUPPORTED from a plugin that
 * does not implement adoption; the caller then simply passes NULL and every
 * collective runs on a stream the plugin picks.
 *
 * Pass the result to a collective and its transfers, reductions and local
 * copies are all issued on that queue, so the operand is ordered behind
 * whatever the caller enqueued before the call and the result ahead of
 * whatever it enqueues after — with no host synchronisation on either side.
 * A caller that does not do this has to bridge the two streams by draining
 * them, twice per collective, which at decode message sizes costs as much as
 * the collective.
 *
 * The collective still returns completed: adoption changes which queue the
 * work runs on, not the API's completion contract.
 */
kccl_result_t kccl_stream_adopt(kccl_stream_t* stream, kccl_comm_t comm,
                                void* native_handle);

/* Takes the communicator too: the handle's representation is the plugin's, so
 * only the plugin that built it can free it.  kccl_stream_destroy() is for
 * handles from kccl_stream_create() and must not be used here. */
kccl_result_t kccl_stream_release(kccl_comm_t comm, kccl_stream_t stream);

/* =========================================================================
 * Memory management
 * ========================================================================= */

/**
 * Allocate memory through the communicator's plugin: device memory for GPU
 * plugins, host memory the transport can read and write for the others.
 * Release it with kccl_mem_free(), before destroying the communicator.
 * The handle is the plugin's own and can go into kccl_buffer_t.mem_handle.
 *
 * @param handle  Output memory handle
 * @param ptr     Output: pointer to the memory
 * @param size    Bytes to allocate
 * @param flags   Memory flags (KCCL_MEM_*)
 */
kccl_result_t kccl_mem_alloc(
    kccl_memory_t*   handle,
    void**           ptr,
    size_t           size,
    kccl_mem_flags_t flags,
    kccl_comm_t      comm
);

/**
 * Register existing memory with the communicator's plugin, so that RDMA
 * transports can read and write it without staging.  Release it with
 * kccl_mem_deregister(), before freeing the memory or destroying the
 * communicator.
 */
kccl_result_t kccl_mem_register(
    kccl_memory_t*   handle,
    void*            ptr,
    size_t           size,
    kccl_mem_flags_t flags,
    kccl_comm_t      comm
);

kccl_result_t kccl_mem_free(kccl_memory_t handle);
kccl_result_t kccl_mem_deregister(kccl_memory_t handle);

/* =========================================================================
 * ─────────────────────────────────────────────────────────────────────────
 *  High-Level Collective Operations  (L4 API over L3 algorithms, built on the 8 primitives)
 *  These are hardware-agnostic algorithms; the plugin provides the
 *  low-level put/get/signal/wait/read/write/reduce/broadcast transport.
 * ─────────────────────────────────────────────────────────────────────────
 * ========================================================================= */

/**
 * AllReduce: reduce values across all ranks, result on all ranks.
 *
 * Algorithm: Ring-AllReduce (default) or Recursive Halving-Doubling
 * Primitives used: put, get, signal, wait, reduce
 *
 * KCCL_REDUCE_AVG, here and in kccl_reduce, kccl_reducescatter and
 * kccl_allreduce_hier, returns the mean for FLOAT32/FLOAT64 and the sum for
 * integer types.  It needs host memory: GPU communicators return
 * KCCL_ERR_NOT_SUPPORTED.
 *
 * @param sendbuf  Input buffer
 * @param recvbuf  Output buffer (can alias sendbuf for in-place)
 * @param count    Number of elements
 * @param dtype    Data type
 * @param op       Reduction operation
 * @param comm     Communicator
 * @param stream   Execution stream
 */
kccl_result_t kccl_allreduce(
    const void*      sendbuf,
    void*            recvbuf,
    size_t           count,
    kccl_dtype_t     dtype,
    kccl_reduce_op_t op,
    kccl_comm_t      comm,
    kccl_stream_t    stream
);

/**
 * Bytes of registered receive buffer the small-message AllReduce needs.
 *
 * Below its size ceilings kccl_allreduce() runs a direct-exchange schedule
 * instead of the ring: every rank puts its operand straight into a private
 * inbox in each peer, cutting the synchronisation rounds an N=4 ring spends
 * from 8 to 2.  The inboxes live *above* the result in the same registered
 * buffer, at fixed offsets, so a caller that registers only `count*sizeof()`
 * bytes has nowhere to put them and silently keeps the ring.
 *
 * Register at least this much — as `size` to kccl_comm_register_peer_buf() or
 * kccl_comm_exchange_peer_info() — to make the fast path available.  It does
 * not depend on the message size, only on the rank count, so it can be
 * reserved once at bootstrap.
 *
 * Host-memory communicators take the fast path only with a plugin that posts
 * signals (the K-DPU plugin), and with lower size ceilings
 * (KCCL_HOST_ONESHOT_MAX, KCCL_HOST_TWOSHOT_MAX).
 */
size_t kccl_allreduce_direct_reserve(int nranks);

/**
 * AllGather: gather all ranks' data to all ranks.
 *
 * Primitives used: put, signal, wait
 *
 * @param sendbuf  Input buffer (count elements per rank)
 * @param recvbuf  Output buffer (nranks * count elements)
 * @param count    Number of elements per rank
 * @param dtype    Data type
 * @param comm     Communicator
 * @param stream   Execution stream
 */
kccl_result_t kccl_allgather(
    const void*   sendbuf,
    void*         recvbuf,
    size_t        count,
    kccl_dtype_t  dtype,
    kccl_comm_t   comm,
    kccl_stream_t stream
);

/**
 * The two halves of the ring AllReduce, for a hierarchical caller that has its
 * own exchange to run between them.
 *
 * A ring AllReduce is a ReduceScatter then an AllGather over one buffer.  A
 * hierarchy wants: reduce-scatter over this communicator, exchange the owned
 * chunk over some *other* communicator, all-gather the results back.  Calling
 * kccl_allreduce() for the first half instead moves $2(N-1)/N$ where $(N-1)/N$
 * would do — twice the traffic at N=4 — and throws the extra half away, since
 * the caller keeps only its own chunk.
 *
 * Buffer convention is kccl_allreduce()'s, NOT kccl_reducescatter()'s:
 * `recvbuf` holds all `count` elements and is the buffer registered with
 * kccl_comm_register_peer_buf(), because that is where peers PUT.
 *
 *   rs: on return only recvbuf[my_chunk] is meaningful, where
 *       my_chunk = (rank + 1) % nranks.  Pass my_chunk_out to receive it
 *       (NULL is allowed); chunk size is ceil(count/nranks) elements.
 *   ag: takes recvbuf[my_chunk] as this rank's contribution and fills the rest.
 *       There is no sendbuf.
 *
 * KCCL_REDUCE_AVG is not scaled by `rs` — a caller that wants a mean divides
 * once, after its own exchange.
 *
 * Primitives used: put, signal, wait, reduce
 */
kccl_result_t kccl_allreduce_ring_rs(
    const void*      sendbuf,
    void*            recvbuf,
    size_t           count,
    kccl_dtype_t     dtype,
    kccl_reduce_op_t op,
    kccl_comm_t      comm,
    kccl_stream_t    stream,
    int*             my_chunk_out
);

kccl_result_t kccl_allreduce_ring_ag(
    void*         recvbuf,
    size_t        count,
    kccl_dtype_t  dtype,
    kccl_comm_t   comm,
    kccl_stream_t stream
);

/**
 * ReduceScatter: reduce values and scatter chunks to all ranks.
 *
 * sendbuf holds nranks * count elements; rank r receives chunk r (count
 * elements) in recvbuf.  Each rank's registered receive buffer must hold
 * nranks * count elements, and this rank's own buffer must be registered
 * (see kccl_comm_register_peer_buf); otherwise the call fails with
 * KCCL_ERR_INVALID_ARGUMENT.  On the host, recvbuf and sendbuf may be the
 * registered buffer itself; on GPU, recvbuf must not overlap it.
 *
 * Primitives used: put, signal, wait, reduce
 */
kccl_result_t kccl_reducescatter(
    const void*      sendbuf,
    void*            recvbuf,
    size_t           count,
    kccl_dtype_t     dtype,
    kccl_reduce_op_t op,
    kccl_comm_t      comm,
    kccl_stream_t    stream
);

/**
 * Broadcast: root sends data to all other ranks.
 *
 * Root PUTs buf into every peer's registered receive buffer.  A non-root
 * receives the data in that buffer and, when its own buffer is registered
 * (see kccl_comm_register_peer_buf), copies it into buf; otherwise buf must
 * be the registered buffer itself.  Every registered buffer must hold at
 * least count elements.
 *
 * Primitives used: put, signal, wait
 */
kccl_result_t kccl_broadcast(
    void*         buf,
    size_t        count,
    kccl_dtype_t  dtype,
    int           root,
    kccl_comm_t   comm,
    kccl_stream_t stream
);

/**
 * Reduce: reduce data from all ranks to root.
 *
 * Primitives used: put, signal, wait, reduce
 */
kccl_result_t kccl_reduce(
    const void*      sendbuf,
    void*            recvbuf,
    size_t           count,
    kccl_dtype_t     dtype,
    kccl_reduce_op_t op,
    int              root,
    kccl_comm_t      comm,
    kccl_stream_t    stream
);

/**
 * AllToAll: each rank sends unique data to every other rank.
 *
 * Every rank's registered window must hold nranks * count elements; peers'
 * blocks land there and are copied to recvbuf when recvbuf is not the window.
 * Such a recvbuf must not overlap the window, and the rank must have
 * registered its own window.  On GPU communicators recvbuf must be the
 * window; a different one returns KCCL_ERR_NOT_SUPPORTED.
 *
 * Primitives used: put, signal, wait
 */
kccl_result_t kccl_alltoall(
    const void*   sendbuf,
    void*         recvbuf,
    size_t        count,
    kccl_dtype_t  dtype,
    kccl_comm_t   comm,
    kccl_stream_t stream
);

/**
 * Barrier: synchronize all ranks.
 *
 * Primitives used: signal, wait
 */
kccl_result_t kccl_barrier(kccl_comm_t comm, kccl_stream_t stream);

/* =========================================================================
 * Low-level primitive access  (direct primitive invocation)
 * Advanced users / algorithm developers can call primitives directly.
 * ========================================================================= */

kccl_result_t kccl_put(
    kccl_comm_t comm, int dst_rank,
    kccl_buffer_t* local_buf, kccl_buffer_t* remote_buf,
    size_t size, kccl_stream_t stream);

kccl_result_t kccl_get(
    kccl_comm_t comm, int src_rank,
    kccl_buffer_t* local_buf, kccl_buffer_t* remote_buf,
    size_t size, kccl_stream_t stream);

kccl_result_t kccl_signal(
    kccl_comm_t comm, int dst_rank,
    kccl_semaphore_t sem, kccl_stream_t stream);

kccl_result_t kccl_wait(
    kccl_comm_t comm, int src_rank,
    kccl_semaphore_t sem, uint64_t expected,
    uint64_t timeout_us, kccl_stream_t stream);

kccl_result_t kccl_read(
    kccl_comm_t comm, int src_rank,
    kccl_buffer_t* local_buf, kccl_buffer_t* remote_buf,
    size_t offset, size_t size, kccl_stream_t stream);

kccl_result_t kccl_write(
    kccl_comm_t comm, int dst_rank,
    kccl_buffer_t* local_buf, kccl_buffer_t* remote_buf,
    size_t offset, size_t size, kccl_stream_t stream);

kccl_result_t kccl_reduce_primitive(
    kccl_comm_t comm, int dst_rank,
    kccl_buffer_t* dst_buf, kccl_buffer_t* src_buf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_stream_t stream);

kccl_result_t kccl_broadcast_primitive(
    kccl_comm_t comm, int root_rank,
    kccl_buffer_t* buf, size_t count,
    kccl_dtype_t dtype, kccl_stream_t stream);

/* =========================================================================
 * Bootstrap / peer address & semaphore exchange
 *
 * Before calling multi-rank collectives, each rank must register:
 *   1. Its own receive buffer pointer with every peer (peer_bufs)
 *   2. Its own semaphore handle with every peer (peer semaphores)
 *
 * For intra-process (multi-thread) use, call kccl_comm_register_peer_buf
 * and kccl_comm_set_peer_sem directly after a pthread_barrier_wait.
 *
 * For inter-process use (MPI, TCP, etc.), call kccl_comm_exchange_peer_info
 * which runs an all-gather via a user-supplied bootstrap function.
 * ========================================================================= */

/**
 * Register a peer rank's receive buffer pointer.
 * Ring algorithms PUT into this address when sending data to `peer_rank`.
 * Must be called for every peer before the first collective operation.
 *
 * Calling it with peer_rank == this rank records this rank's *own* receive
 * buffer (the one peers PUT into).  kccl_comm_exchange_peer_info() does this
 * automatically.  kccl_broadcast() into a private buffer and
 * kccl_reducescatter() need it.
 *
 * @param comm      Communicator
 * @param peer_rank Rank index (0..nranks-1); this rank registers its own buffer
 * @param ptr       Receive buffer device/host pointer
 * @param size      Buffer size in bytes
 */
kccl_result_t kccl_comm_register_peer_buf(
    kccl_comm_t comm, int peer_rank, void* ptr, size_t size);

/**
 * Register a peer rank's receive semaphore handle.
 * Enables SIGNAL to increment the remote semaphore directly
 * (valid in shared VA or shared-memory scenarios).
 *
 * The peer's semaphore handle is obtained from kccl_comm_get_own_sem on the
 * peer's comm object, then exchanged out-of-band and registered here.
 *
 * @param comm      Communicator
 * @param peer_rank Peer rank
 * @param sem       Peer's own semaphore handle
 */
kccl_result_t kccl_comm_set_peer_sem(
    kccl_comm_t comm, int peer_rank, kccl_semaphore_t sem);

/**
 * Get this rank's receive semaphore handle.
 * Share the returned handle with all peers via kccl_comm_set_peer_sem.
 *
 * @param comm    Communicator
 * @param sem_out Output: this rank's own semaphore handle
 */
kccl_result_t kccl_comm_get_own_sem(
    kccl_comm_t comm, kccl_semaphore_t* sem_out);

/**
 * Bootstrap allgather callback type.
 *
 * Implement this to provide the address-exchange transport:
 *   - MPI:     MPI_Allgather(local_data, 1, elem_type, all_data, 1, ...)
 *   - pthread: barrier + shared array copy
 *   - TCP:     bcast socket gather
 *
 * @param user_ctx    Caller-provided context (e.g. MPI_Comm, barrier ptr)
 * @param local_data  Pointer to this rank's contribution (elem_size bytes)
 * @param all_data    Output: gathered data from all ranks
 *                    [rank0 elem | rank1 elem | ... | rank(N-1) elem]
 *                    Caller allocates nranks * elem_size bytes.
 * @param elem_size   Size of each rank's contribution in bytes
 * @param nranks      Total number of ranks
 * @param rank        This rank's index
 */
typedef kccl_result_t (*kccl_bootstrap_allgather_fn)(
    void*       user_ctx,
    const void* local_data,
    void*       all_data,
    size_t      elem_size,
    int         nranks,
    int         rank);

/**
 * Exchange peer buffer pointers AND semaphore handles in one step.
 *
 * Internally calls allgather_fn twice:
 *   1. Exchange recvbuf pointers → kccl_comm_register_peer_buf for each peer
 *   2. Exchange semaphore handles → kccl_comm_set_peer_sem for each peer
 *
 * @param comm          Communicator
 * @param my_buf        This rank's receive buffer pointer (passed to peers)
 * @param buf_size      Buffer size in bytes
 * @param allgather_fn  Bootstrap allgather implementation
 * @param user_ctx      Passed through to allgather_fn
 */
kccl_result_t kccl_comm_exchange_peer_info(
    kccl_comm_t                  comm,
    void*                        my_buf,
    size_t                       buf_size,
    kccl_bootstrap_allgather_fn  allgather_fn,
    void*                        user_ctx);

/**
 * Create intra-node P2P channels for all peers (GPU: enables cudaDeviceEnablePeerAccess).
 * Subsequent puts will use cudaMemcpyPeer (NVLink direct path) instead of cudaMemcpyDefault.
 * Call after bootstrap (register_peer_buf / set_peer_sem) is complete.
 */
kccl_result_t kccl_comm_setup_p2p_channels(kccl_comm_t comm);

/* =========================================================================
 * Topology-aware hierarchical AllReduce
 * ========================================================================= */

/** Maximum number of topology levels (e.g. NVLink clique / cross-clique / node) */
#define KCCL_MAX_TOPO_LEVELS 4

/**
 * AllReduce over a hierarchy of communicators, fastest link class first.
 *
 * @p level_comms[0] should group the ranks connected by the fastest link
 * (e.g. an NVLink clique), @p level_comms[1] the next fastest (cross-clique
 * PCIe), and so on out to the inter-node communicator.  Each level must be a
 * fully bootstrapped communicator — own semaphores, peer buffers pointing at
 * the peers' @p recvbuf, and P2P channels created.
 *
 * The algorithm reduce-scatters down the hierarchy and all-gathers back up, so
 * only 1/(n_0 · … · n_{l-1}) of the data ever crosses level l.  On a node with
 * NVLink pairs and PCIe between them this keeps the bulk of the traffic on
 * NVLink, whereas any flat ring runs entirely at PCIe speed.
 *
 * Composed purely from put/signal/wait/reduce — no hardware-specific code.
 *
 * @param workbuf  Optional accumulator, @p count elements.  Pass NULL to use
 *                 internal scratch: level 0's on a GPU hierarchy, otherwise
 *                 that of the last level whose scratch holds @p count
 *                 elements, or a buffer allocated per call if none does.
 *                 On a GPU hierarchy an explicit buffer is required
 *                 when an inter-node level is present: the accumulator is the
 *                 *source* of that level's RDMA writes, so it must be memory the
 *                 transport has registered (ib_ops->mem_register), which the
 *                 internal scratch is not.
 * @param count    elements in @p sendbuf / @p recvbuf (full, un-scattered size)
 */
/** Level kinds for @p level_flags. */
#define KCCL_HIER_LEVEL_RS_AG  0u  /**< ReduceScatter down, AllGather up (default) */
#define KCCL_HIER_LEVEL_PROXY  1u  /**< Reduce into member 0, broadcast back up    */

/**
 * @param level_flags  Per-level kind, or NULL for all-RS/AG.
 *
 * A **proxy** level concentrates instead of scattering: member 1 hands its
 * partial sum to member 0 and takes no part in any deeper level, then receives
 * the finished range on the way back.  Groups of two only.
 *
 * Use it when a deeper level's link is shared and degrades with the number of
 * concurrent users rather than simply dividing.  On the evaluation node the
 * single HCA reaches line rate with two GPUs driving it (24 GB/s) but collapses
 * with four (7.7 GB/s); making the cross-clique level a proxy level halves the
 * GPUs that reach the inter-node level, trading extra traffic on the fast
 * intra-node link for far better use of the slow shared one.
 */
kccl_result_t kccl_allreduce_hier(
    const void* sendbuf, void* recvbuf, void* workbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_t* level_comms, const unsigned* level_flags,
    int nlevels, kccl_stream_t stream);

/**
 * Byte window of the buffers that @p level actually touches — everything the
 * faster levels have already reduce-scattered away is excluded.
 *
 * Needed when a transport cannot map the whole buffer.  GPUDirect RDMA on an
 * RTX A5000 has 256 MiB of BAR1, so registering a full 128 MB recvbuf *and*
 * accumulator overflows it; the inter-node level only touches
 * count/(n₀·…·n_{level-1}) elements, which fits.  Register exactly this window
 * on both the accumulator (RDMA source) and recvbuf (RDMA destination).
 *
 * Must be called after every level communicator exists — the window depends on
 * this rank's position in each level.
 */
kccl_result_t kccl_allreduce_hier_level_range(
    kccl_comm_t* level_comms, const unsigned* level_flags,
    int nlevels, int level,
    size_t count, kccl_dtype_t dtype,
    size_t* off_bytes, size_t* len_bytes);

/**
 * Every byte window @p level touches — the per-slice generalization of
 * kccl_allreduce_hier_level_range().
 *
 * Level-selective pipelining (KCCL_HIER_PIPELINE_LEVELS) slices the buffer and
 * runs the tail levels once per slice, so a tail level touches K windows at a
 * stride instead of one contiguous range.  A pre-registering transport needs
 * every one of them.  The total bytes reported are the same as the sequential
 * window; only the layout differs, which is what lets 128 MB be sliced on a
 * 256 MiB BAR1 where registering the whole buffer cannot.
 *
 * Writes at most @p max_win entries and reports the count in @p nwin_out;
 * returns KCCL_ERR_OUT_OF_MEMORY if more windows exist than fit.  With
 * pipelining off this degenerates to the single window of
 * kccl_allreduce_hier_level_range().
 *
 * Both ranks of @p level's group produce identical windows, so window @c i on
 * one side pairs with window @c i on the other.
 */
kccl_result_t kccl_allreduce_hier_level_windows(
    kccl_comm_t* level_comms, const unsigned* level_flags,
    int nlevels, int level,
    size_t count, kccl_dtype_t dtype,
    size_t* off_bytes, size_t* len_bytes, int max_win, int* nwin_out);

/**
 * Per-level time breakdown of kccl_allreduce_hier(), accumulated per thread.
 *
 * Collection is off unless the environment variable KCCL_HIER_PROFILE is set to
 * something other than "0".  No extra device synchronisation is inserted, so
 * enabling it does not distort the total; the phases are already CPU-blocking.
 */
typedef struct {
    double   rs_us [KCCL_MAX_TOPO_LEVELS];  /**< ReduceScatter, per level   */
    double   ag_us [KCCL_MAX_TOPO_LEVELS];  /**< AllGather, per level       */
    double   bar_us[KCCL_MAX_TOPO_LEVELS];  /**< level-entry barrier        */
    double   copy_us;                       /**< sendbuf → accumulator      */
    double   seed_us;                       /**< accumulator → recvbuf seed */
    uint64_t calls;                         /**< accumulated call count     */
} kccl_hier_prof_t;

void kccl_hier_profile_get(kccl_hier_prof_t* out);
void kccl_hier_profile_reset(void);

/**
 * Replace this rank's own semaphore with a POSIX shm-backed IPC semaphore.
 * Required for inter-process (torchrun) synchronization.
 * Exchange the shm_name with peers via store, then call kccl_comm_open_peer_ipc_sem.
 */
kccl_result_t kccl_comm_setup_ipc_sem(kccl_comm_t comm, const char* shm_name);

/**
 * Open a peer's IPC semaphore (created by kccl_comm_setup_ipc_sem on that peer).
 */
kccl_result_t kccl_comm_open_peer_ipc_sem(kccl_comm_t comm, int peer,
                                           const char* shm_name);

#ifdef __cplusplus
}
#endif
