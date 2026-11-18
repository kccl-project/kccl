/**
 * KCCL internal communicator struct definition.
 * Shared between kccl_core.c and kccl_collectives.c.
 * NOT part of the public API — do NOT include from plugin code.
 *
 * semaphores[rank]  = this rank's own receive semaphore (created at comm_create)
 * semaphores[peer]  = peer's semaphore handle (registered via kccl_comm_set_peer_sem)
 *                     cpu_signal increments the atomic at the remote address —
 *                     valid for intra-process (shared VA) and shared-memory backends.
 *
 * peer_bufs[peer]   = peer's recvbuf pointer registered via kccl_comm_register_peer_buf.
 *                     Used as remote_buf.ptr in ring PUT operations so the transfer
 *                     lands in the correct remote memory region.
 *
 * recv_counter      = monotonically increasing expected value for WAIT calls.
 *                     Incremented before every ops->wait() call so successive
 *                     collectives on the same comm don't see stale signals.
 */
#pragma once

#include "kccl/kccl.h"
#include <pthread.h>
#include <sys/types.h>

typedef struct kccl_comm_s {
    int                rank;
    int                nranks;
    int                local_rank;
    int                local_nranks;
    kccl_device_type_t device_type;
    kccl_plugin_ops_t* ops;
    kccl_config_t      cfg;

    /* Per-peer channels (NULL = plugin uses default transport) */
    kccl_channel_t*    channels;

    /* semaphores[rank]  = our own receive semaphore (created at kccl_comm_create)
     * semaphores[peer]  = peer's semaphore handle (set via kccl_comm_set_peer_sem) */
    kccl_semaphore_t*  semaphores;

    /* Peer remote buffer registry: peer_bufs[p] is the pointer into peer p's
     * recvbuf that ring algorithms PUT to.  Set via kccl_comm_register_peer_buf
     * or kccl_comm_exchange_peer_info (bootstrap). */
    void**             peer_bufs;
    size_t*            peer_buf_sizes;

    /* This rank's own registered receive buffer: the one peers PUT into.
     * Recorded by kccl_comm_exchange_peer_info(), or by calling
     * kccl_comm_register_peer_buf() with peer_rank == own rank.  Optional:
     * collectives that need a peer-writable landing area on this rank
     * (broadcast into a private buffer, reduce-scatter for N > 2) use it and
     * fall back to a restricted path when it is unknown. */
    void*              own_buf;
    size_t             own_buf_size;

    /* rank_device[r] = accelerator device id that rank r runs on.
     *
     * Defaults to the identity map (rank r → device r), which is what a flat
     * communicator over all local accelerators looks like.  A *sub*-communicator
     * does not have that property: a cross-clique group {global 0, global 2} is
     * created with ranks {0, 1}, so rank 1 lives on device 2.  Plugins must
     * consult this map instead of assuming rank == device id. */
    int*               rank_device;

    /* WAIT target, one counter **per source rank**.
     *
     * A single shared counter is not enough: within one collective a rank is
     * signalled by different peers — kccl_allreduce_ring's pre-barrier uses
     * rank - 2^k while its ring steps use the neighbour, and RH changes peer
     * every round.  The receiver only sees a number, so a signal that should arrive
     * later can satisfy an earlier wait; the rank then reads a buffer the
     * expected peer has not written.  Observed as wrong results below 128 KB
     * and as hangs when collectives are chained. */
    uint64_t*          recv_counters;   /* [nranks], indexed by source rank */

    /* Scratch memory (allocated by plugin at comm_create) */
    kccl_memory_t      scratch_mem;
    void*              scratch_ptr;
    size_t             scratch_size;

    /* Optional plugin extensions (kccl_plugin_ext_t), NULL if none. */
    const kccl_plugin_ext_t* ext;

    /* What the collectives need from `ext`, resolved once at kccl_comm_create
     * so the hot paths do not re-check ext->size.  Defaults reproduce the
     * behaviour from before the fields existed. */
    int    has_posted;   /* ext->signal_post and ext->flush are both set */
    int    device_mem;   /* buffers are device memory: GPU, or CAP_DEVICE_MEM */
    size_t align;        /* copy/reduce granule in bytes; 1 = none */
    void* (*ptr_add)(kccl_comm_t comm, void* base, size_t off);   /* NULL = linear */
    kccl_result_t (*reduce_supported)(kccl_dtype_t dtype, kccl_reduce_op_t op);

    /* Host reduce/copy threads, started on first use (kccl_comm_host_run). */
    struct kccl_host_pool* host_pool;
    int                host_pool_tried;
    pid_t              host_pool_pid;    /* process that started the pool */
    pthread_mutex_t    host_pool_lock;   /* held by the thread driving it */

    pthread_mutex_t    lock;
} kccl_comm_impl_t;
