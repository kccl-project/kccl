/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_hier.h — Hierarchical AllReduce Public API
 *
 * Provides a hierarchical AllReduce for M nodes x N GPUs per node:
 *
 *   Step 1. Intra-node ReduceScatter  (GPU plugin  — NVLink P2P)
 *   Step 2. Inter-node AllReduce      (IB plugin   — GPUDirect RDMA)
 *   Step 3. Intra-node AllGather      (GPU plugin  — NVLink P2P)
 *
 * Each step uses its own kccl_comm_t, so plugins can be swapped or extended
 * independently.
 *
 * Bootstrap flow (see the hierarchical AllReduce example):
 *   1. MPI_Init()
 *   2. kccl_hier_comm_create()   — create the intra/inter communicators
 *   3. kccl_hier_comm_bootstrap()— exchange QP info + GPU pointers via allgather
 *   4. kccl_hier_allreduce()     — run the collective
 *   5. kccl_hier_comm_destroy()
 */

#pragma once

#include "kccl.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * IB QP exchange record (exchanged via MPI allgather)
 * ========================================================================= */

typedef struct {
    uint16_t lid;
    uint8_t  gid[16];       /* GID (for RoCE / global routing) */
    uint32_t qpn;
    uint32_t psn;
    uint64_t recvbuf_raddr; /* peer recvbuf GPU pointer (DMA address) */
    uint32_t recvbuf_rkey;
    uint64_t scratch_raddr; /* peer scratch GPU pointer */
    uint32_t scratch_rkey;
    uint32_t _pad;
} kccl_ib_qp_info_t;

/* =========================================================================
 * Hierarchical communicator
 * ========================================================================= */

typedef struct kccl_hier_comm_s {
    /* ── Topology ── */
    int global_rank;      /* global rank (0 .. M*N-1) */
    int global_nranks;    /* M * N */
    int local_rank;       /* GPU index within the node (0 .. N-1) */
    int local_nranks;     /* N = GPUs per node */
    int node_rank;        /* node index (0 .. M-1) */
    int n_nodes;          /* M */

    /* ── KCCL communicators ── */
    kccl_comm_t  intra_comm;   /* intra-node: GPU plugin (NVLink) */
    kccl_comm_t  inter_comm;   /* inter-node: IB plugin (RDMA) */

    /* ── Temporary chunk buffer (device) ── */
    float*  d_chunk;           /* size = max_bytes / local_nranks */
    size_t  chunk_capacity;    /* bytes */

    /* ── Plugin ops ── */
    kccl_plugin_ops_t* gpu_ops;
    kccl_plugin_ops_t* ib_ops;
} kccl_hier_comm_t;

/* =========================================================================
 * API
 * ========================================================================= */

/**
 * Create a hierarchical communicator.
 *
 * @param hcomm_out   Output handle
 * @param global_rank This process's global rank
 * @param global_nranks Total number of ranks (M x N)
 * @param local_rank  GPU index within the node
 * @param local_nranks GPUs per node
 * @param gpu_ops     GPU plugin ops (intra-node, NVLink)
 * @param ib_ops      IB plugin ops (inter-node, RDMA)
 * @param max_bytes   Maximum AllReduce buffer size in bytes (pre-allocated)
 */
kccl_result_t kccl_hier_comm_create(
    kccl_hier_comm_t**  hcomm_out,
    int                 global_rank,
    int                 global_nranks,
    int                 local_rank,
    int                 local_nranks,
    kccl_plugin_ops_t*  gpu_ops,
    kccl_plugin_ops_t*  ib_ops,
    size_t              max_bytes);

/**
 * Bootstrap: exchange GPU pointers and IB QP information, then connect channels.
 *
 * The kccl_ib_qp_info_t array is exchanged with MPI_Allgather.
 * allgather_fn is a user-supplied MPI wrapper or pthread-based allgather.
 *
 * @param hcomm           Hierarchical communicator
 * @param all_ib_info     QP exchange result of length global_nranks (after allgather)
 * @param allgather_fn    Intra-process allgather (for the intra comm bootstrap)
 * @param allgather_ctx   User context passed to allgather_fn
 */
kccl_result_t kccl_hier_comm_bootstrap(
    kccl_hier_comm_t*            hcomm,
    const kccl_ib_qp_info_t*     all_ib_info,
    kccl_bootstrap_allgather_fn  allgather_fn,
    void*                        allgather_ctx);

/**
 * Collect local QP information (call before the MPI allgather).
 */
kccl_result_t kccl_hier_get_local_ib_info(
    kccl_hier_comm_t*    hcomm,
    kccl_ib_qp_info_t*   info_out);

/**
 * Hierarchical AllReduce.
 * Step 1: intra ReduceScatter → Step 2: inter AllReduce → Step 3: intra AllGather.
 *
 * @param sendbuf  Input (device memory, count x sizeof(dtype) bytes)
 * @param recvbuf  Output (device memory)
 * @param count    Number of elements (total; a multiple of local_nranks is recommended)
 * @param dtype    Data type
 * @param op       Reduction operation
 * @param hcomm    Hierarchical communicator
 */
kccl_result_t kccl_hier_allreduce(
    const void*          sendbuf,
    void*                recvbuf,
    size_t               count,
    kccl_dtype_t         dtype,
    kccl_reduce_op_t     op,
    kccl_hier_comm_t*    hcomm);

/**
 * Destroy a hierarchical communicator.
 */
kccl_result_t kccl_hier_comm_destroy(kccl_hier_comm_t* hcomm);

#ifdef __cplusplus
}
#endif
