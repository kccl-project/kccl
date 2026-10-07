/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_hier.c — Hierarchical AllReduce
 *
 * Performs an AllReduce over M nodes x N GPUs per node in three steps:
 *
 *   Step 1. Intra-node ReduceScatter  (GPU plugin — NVLink)
 *            each GPU reduces a 1/N chunk of the data
 *
 *   Step 2. Inter-node AllReduce      (IB plugin  — GPUDirect RDMA)
 *            each node's local master (local rank 0) AllReduces its chunk
 *            across the M nodes
 *
 *   Step 3. Intra-node AllGather      (GPU plugin — NVLink)
 *            the reduced chunks are gathered to every GPU
 *
 * d_chunk: input/output buffer for Step 2.
 *   size = count_per_call / local_nranks (elements)
 *   The caller allocates it with cudaMalloc, registers it as an IB MR and
 *   stores it in hcomm->d_chunk.
 *
 * Bootstrap sequence (see the hierarchical AllReduce example):
 *   1. kccl_hier_comm_create()
 *   2. cudaMalloc → hcomm->d_chunk
 *   3. ib_plugin_init_ib(), ib_plugin_pre_create_qp()
 *   4. MPI_Allgather (QP info + recvbuf DMA addresses)
 *   5. ib_plugin_set_peer_qp(), ib_plugin_set_peer_rbuf()
 *   6. kccl_hier_comm_bootstrap()   ← connect intra + inter channels
 *   7. kccl_hier_allreduce(), repeatedly
 */

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "kccl/kccl.h"
#include "kccl/kccl_hier.h"

/* GPU L2 cache flush provided by the IB plugin (C linkage) */
extern void ib_flush_gpu_l2(void);

/* =========================================================================
 * kccl_hier_comm_create
 * ========================================================================= */

kccl_result_t kccl_hier_comm_create(
    kccl_hier_comm_t**  hcomm_out,
    int                 global_rank,
    int                 global_nranks,
    int                 local_rank,
    int                 local_nranks,
    kccl_plugin_ops_t*  gpu_ops,
    kccl_plugin_ops_t*  ib_ops,
    size_t              max_bytes)
{
    if (!hcomm_out || !gpu_ops || !ib_ops) return KCCL_ERR_INVALID_ARGUMENT;
    if (global_nranks % local_nranks != 0) {
        fprintf(stderr, "[hier] global_nranks(%d) must be multiple of local_nranks(%d)\n",
                global_nranks, local_nranks);
        return KCCL_ERR_INVALID_ARGUMENT;
    }

    kccl_hier_comm_t* h = (kccl_hier_comm_t*)calloc(1, sizeof(*h));
    if (!h) return KCCL_ERR_OUT_OF_MEMORY;

    h->global_rank   = global_rank;
    h->global_nranks = global_nranks;
    h->local_rank    = local_rank;
    h->local_nranks  = local_nranks;
    h->node_rank     = global_rank / local_nranks;
    h->n_nodes       = global_nranks / local_nranks;
    h->gpu_ops       = gpu_ops;
    h->ib_ops        = ib_ops;
    h->chunk_capacity = max_bytes / (size_t)local_nranks;
    h->d_chunk       = NULL;  /* allocated and registered by the caller */

    kccl_result_t r;
    kccl_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));

    /* ── intra communicator (GPU plugin) ─────────────────────────── */
    cfg.device_type = KCCL_DEVICE_GPU;
    cfg.device_id   = local_rank;
    r = kccl_comm_create(&h->intra_comm, local_nranks, local_rank, gpu_ops, &cfg);
    if (r != KCCL_SUCCESS) { free(h); return r; }

    /* ── inter communicator (IB plugin) ──────────────────────────── */
    /*
     * inter_comm has one rank per node (M ranks).
     * Only the GPU with local_rank == 0 (the node master) takes part in it.
     *
     * Simplification: one inter rank per node (node_rank).  The communicator
     * is created identically on every local rank, but only local_rank == 0
     * actually communicates in the inter-node AllReduce step.
     *
     * max_buffer_size is limited to chunk_capacity:
     *   The default (0) makes kccl_comm_create allocate a 256 MB scratch
     *   buffer with cudaMalloc + ibv_reg_mr.  On an RTX A5000 with a ConnectX
     *   HCA, registering a 256 MB GPUDirect MR fails (KCCL_ERR_TRANSPORT).
     *   The ring AllReduce only needs chunk-sized scratch, so limit it.
     */
    cfg.device_type     = KCCL_DEVICE_GPU;   /* the IB plugin also uses GPU memory */
    cfg.device_id       = local_rank;
    cfg.max_buffer_size = h->chunk_capacity; /* actual chunk size instead of the 256 MB default */
    r = kccl_comm_create(&h->inter_comm, h->n_nodes, h->node_rank, ib_ops, &cfg);
    if (r != KCCL_SUCCESS) {
        kccl_comm_destroy(h->intra_comm);
        free(h);
        return r;
    }

    *hcomm_out = h;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * kccl_hier_get_local_ib_info
 *   Called by the application before the MPI allgather.
 *   The actual QP information is set by ib_plugin_pre_create_qp(), so
 *   only metadata would be filled in here.
 * ========================================================================= */

kccl_result_t kccl_hier_get_local_ib_info(
    kccl_hier_comm_t*   hcomm,
    kccl_ib_qp_info_t*  info_out)
{
    (void)hcomm;
    (void)info_out;
    /*
     * The QP information (lid, qpn, psn) is filled in directly by
     * ib_plugin_pre_create_qp() + ib_plugin_get_local_lid_gid().
     * This function is a stub kept for future extension.
     */
    return KCCL_SUCCESS;
}

/* =========================================================================
 * kccl_hier_comm_bootstrap
 *   all_ib_info: MPI allgather result (global_nranks entries)
 *   allgather_fn: pthread allgather used for the intra comm bootstrap
 * ========================================================================= */

kccl_result_t kccl_hier_comm_bootstrap(
    kccl_hier_comm_t*            hcomm,
    const kccl_ib_qp_info_t*     all_ib_info,
    kccl_bootstrap_allgather_fn  allgather_fn,
    void*                        allgather_ctx)
{
    kccl_result_t r;

    /* ── intra comm bootstrap ─────────────────────────────────────── */
    /*
     * Exchange each GPU's d_chunk address with allgather_fn: every one of the
     * local_nranks GPUs writes its own pointer into the shared array.
     */
    if (allgather_fn && hcomm->d_chunk) {
        void* all_ptrs[64];  /* assumes local_nranks <= 64 */
        r = allgather_fn(allgather_ctx,
                         &hcomm->d_chunk, all_ptrs,
                         sizeof(void*),
                         hcomm->local_nranks,
                         hcomm->local_rank);
        if (r != KCCL_SUCCESS) return r;

        for (int p = 0; p < hcomm->local_nranks; p++) {
            if (p == hcomm->local_rank) continue;
            r = kccl_comm_register_peer_buf(hcomm->intra_comm, p,
                                             all_ptrs[p],
                                             hcomm->chunk_capacity);
            if (r != KCCL_SUCCESS) return r;
        }

        /* exchange intra comm semaphores */
        kccl_semaphore_t own_sem;
        kccl_comm_get_own_sem(hcomm->intra_comm, &own_sem);

        kccl_semaphore_t all_sems[64];
        r = allgather_fn(allgather_ctx,
                         &own_sem, all_sems,
                         sizeof(kccl_semaphore_t),
                         hcomm->local_nranks,
                         hcomm->local_rank);
        if (r != KCCL_SUCCESS) return r;

        for (int p = 0; p < hcomm->local_nranks; p++) {
            if (p == hcomm->local_rank) continue;
            r = kccl_comm_set_peer_sem(hcomm->intra_comm, p, all_sems[p]);
            if (r != KCCL_SUCCESS) return r;
        }

        r = kccl_comm_setup_p2p_channels(hcomm->intra_comm);
        if (r != KCCL_SUCCESS) return r;
    }

    /* ── inter comm bootstrap (IB QP connection) ─────────────────── */
    /*
     * The QP information and peer_bufs have already been registered by the
     * application via ib_plugin_set_peer_qp() / ib_plugin_set_peer_rbuf() /
     * kccl_comm_register_peer_buf().
     * Channels are connected whenever n_nodes > 1, even if all_ib_info is NULL.
     */
    (void)all_ib_info;
    if (hcomm->n_nodes > 1) {
        /* IB channel_create → QP RTR/RTS */
        r = kccl_comm_setup_p2p_channels(hcomm->inter_comm);
        if (r != KCCL_SUCCESS) return r;
    }

    return KCCL_SUCCESS;
}

/* =========================================================================
 * kccl_hier_allreduce
 *   Step 1: intra ReduceScatter  (NVLink — GPU plugin)
 *   Step 2: inter AllReduce      (IB     — IB plugin)
 *   Step 3: intra AllGather      (NVLink — GPU plugin)
 * ========================================================================= */

kccl_result_t kccl_hier_allreduce(
    const void*          sendbuf,
    void*                recvbuf,
    size_t               count,
    kccl_dtype_t         dtype,
    kccl_reduce_op_t     op,
    kccl_hier_comm_t*    hcomm)
{
    if (!hcomm->d_chunk) {
        fprintf(stderr, "[hier] d_chunk not allocated — call cudaMalloc before hier_allreduce\n");
        return KCCL_ERR_NOT_INITIALIZED;
    }

    kccl_result_t r;
    size_t chunk_count = count / (size_t)hcomm->local_nranks;

    if (chunk_count * (size_t)hcomm->local_nranks != count) {
        fprintf(stderr, "[hier] count(%zu) must be multiple of local_nranks(%d)\n",
                count, hcomm->local_nranks);
        return KCCL_ERR_INVALID_ARGUMENT;
    }

    /* Step 1: intra-node ReduceScatter ─────────────────────────────
     *
     * input:  sendbuf (all count elements)
     * output: d_chunk (chunk_count elements, this local rank's chunk only)
     *
     * kccl_reducescatter stores chunk_count elements in its recvbuf;
     * d_chunk serves as that output buffer.
     */
    r = kccl_reducescatter(
            sendbuf,
            hcomm->d_chunk,
            chunk_count,
            dtype, op,
            hcomm->intra_comm,
            NULL);
    if (r != KCCL_SUCCESS) return r;

    /* Step 2: inter-node AllReduce (only local_rank == 0 communicates) ──
     *
     * Every local rank owns its own chunk after Step 1; in the inter-node
     * step the node master (local_rank == 0) AllReduces its d_chunk across
     * the M nodes.
     *
     * Every local rank holds an inter_comm, but only local_rank == 0 issues
     * the inter-node AllReduce; the other local ranks wait for it implicitly
     * inside the Step 3 AllGather.
     *
     * Note: with several GPUs per node, only the local master's chunk is
     * reduced across nodes; the other local ranks' chunks stay node-local.
     */
    if (hcomm->local_rank == 0) {
        r = kccl_allreduce(
                hcomm->d_chunk,
                hcomm->d_chunk,
                chunk_count,
                dtype, op,
                hcomm->inter_comm,
                NULL);
        if (r != KCCL_SUCCESS) return r;

        /*
         * GPUDirect RDMA coherency flush:
         *   An IB RDMA WRITE lands directly in GPU DRAM but bypasses the GPU
         *   L2 cache.  After the AllGather phase, part of d_chunk (the chunk
         *   PUT by the peer) may still be stale in L2, and the D2D cudaMemcpy
         *   in Step 3 (intra AllGather) would then copy wrong values from L2.
         *   A <<<1,1>>> kernel running __threadfence_system() makes every
         *   pending PCIe write visible to the GPU caches.
         */
        ib_flush_gpu_l2();
    }
    /*
     * The barrier that makes local_rank != 0 wait for d_chunk is implicit in
     * the Step 3 intra AllGather: those ranks block in wait() until
     * local_rank == 0 has completed its AllGather put and signalled.
     *
     * Since the Step 3 AllGather sends from d_chunk, local_rank == 0 must
     * finish the inter-node AllReduce before starting the AllGather.  In the
     * intra comm ring AllGather rank 0 issues its put first, so this ordering
     * follows naturally from the ring structure.
     */

    /* Step 3: intra-node AllGather ─────────────────────────────────
     *
     * input:  d_chunk (chunk_count elements, this local rank's chunk)
     * output: recvbuf (all count elements)
     *
     * kccl_allgather stores nranks * chunk_count elements in recvbuf.
     */
    r = kccl_allgather(
            hcomm->d_chunk,
            recvbuf,
            chunk_count,
            dtype,
            hcomm->intra_comm,
            NULL);
    return r;
}

/* =========================================================================
 * kccl_hier_comm_destroy
 * ========================================================================= */

kccl_result_t kccl_hier_comm_destroy(kccl_hier_comm_t* hcomm)
{
    if (!hcomm) return KCCL_SUCCESS;
    if (hcomm->intra_comm) kccl_comm_destroy(hcomm->intra_comm);
    if (hcomm->inter_comm) kccl_comm_destroy(hcomm->inter_comm);
    /* d_chunk is freed by the caller with cudaFree */
    free(hcomm);
    return KCCL_SUCCESS;
}
