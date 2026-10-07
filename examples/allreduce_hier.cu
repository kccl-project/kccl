/**
 * allreduce_hier.cu — KCCL hierarchical AllReduce benchmark
 *
 * Measures hierarchical AllReduce performance on M nodes x N GPUs/node.
 *   Step 1: intra-node ReduceScatter (NVLink, GPU plugin)
 *   Step 2: inter-node AllReduce     (IB RDMA, IB plugin)
 *   Step 3: intra-node AllGather     (NVLink, GPU plugin)
 * The configuration in this program is two nodes with one rank (one GPU)
 * per node, so steps 1 and 3 are trivial and the IB step dominates.
 *
 * Usage:
 *   mpirun -np 2 -H node0:1,node1:1 \
 *     --map-by node \
 *     ./allreduce_hier [nelem] [iters] [warmup] [ib_dev] [ib_port]
 *
 *   nelem   : number of float32 elements (default 1048576 = 4MB)
 *   iters   : measured iterations (default 200)
 *   warmup  : warmup iterations (default 50)
 *   ib_dev  : IB device name (default NULL = auto)
 *   ib_port : IB port (default 1)
 *
 * Environment:
 *   - Open MPI or MVAPICH2
 *   - libibverbs-dev installed
 *   - sudo modprobe nvidia-peermem  (GPUDirect RDMA)
 *   - node0 <-> node1: ConnectX-6 IB HDR 200 Gb/s
 *
 * Build:
 *   cd build && cmake .. -DKCCL_BUILD_GPU_IB_PLUGIN=ON && make -j allreduce_hier
 *
 * Result CSV:
 *   size_bytes, avg_us, algo_gbps, bus_gbps, mode
 */

#include <mpi.h>
#include <cuda_runtime.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <time.h>

#include "kccl/kccl.h"
#include "kccl/kccl_hier.h"
#include "../src/plugins/gpu_ib/kccl_plugin_gpu_ib_internal.h"

/* =========================================================================
 * Macros
 * ========================================================================= */

#define CUDA_CHECK(expr) do {                                           \
    cudaError_t _e = (expr);                                            \
    if (_e != cudaSuccess) {                                            \
        fprintf(stderr, "[hier] CUDA error: %s at %s:%d\n",            \
                cudaGetErrorString(_e), __FILE__, __LINE__);            \
        MPI_Abort(MPI_COMM_WORLD, 1);                                   \
    }                                                                   \
} while(0)

#define MPI_CHECK(expr) do {                                            \
    int _r = (expr);                                                    \
    if (_r != MPI_SUCCESS) {                                            \
        char _msg[256]; int _len;                                       \
        MPI_Error_string(_r, _msg, &_len);                              \
        fprintf(stderr, "[hier] MPI error: %s at %s:%d\n",             \
                _msg, __FILE__, __LINE__);                              \
        MPI_Abort(MPI_COMM_WORLD, 1);                                   \
    }                                                                   \
} while(0)

#define KCCL_CHECK(expr) do {                                           \
    kccl_result_t _r = (expr);                                          \
    if (_r != KCCL_SUCCESS) {                                           \
        fprintf(stderr, "[hier] KCCL error %d at %s:%d\n",             \
                _r, __FILE__, __LINE__);                                \
        MPI_Abort(MPI_COMM_WORLD, 1);                                   \
    }                                                                   \
} while(0)

/* =========================================================================
 * Bootstrap: MPI-based peer info exchange structure
 * ========================================================================= */

typedef struct {
    uint16_t lid;
    uint8_t  gid[16];
    uint32_t qpn;
    uint32_t psn;
    uint64_t recvbuf_raddr;   /* GPU virtual address (used as the RDMA address with GPUDirect) */
    uint32_t recvbuf_rkey;
    uint64_t recvbuf_virt;    /* same value: for put() offset computation */
    uint64_t chunk_raddr;     /* d_chunk GPU address */
    uint32_t chunk_rkey;
    uint64_t chunk_virt;
    uint32_t _pad;
} peer_info_t;

/* =========================================================================
 * Timing utility
 * ========================================================================= */

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* =========================================================================
 * Verification: check the allreduce result
 * ========================================================================= */

static int verify(const float* d_recv, size_t nelem, int global_nranks,
                  float init_val, int rank)
{
    float* h = (float*)malloc(nelem * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h, d_recv, nelem * sizeof(float), cudaMemcpyDeviceToHost));

    /* each rank r initialises every element to (r+1). SUM = Σ(r+1) = N*(N+1)/2 */
    float expected = (float)global_nranks * (global_nranks + 1) / 2.0f;
    int ok = 1;
    for (size_t i = 0; i < (nelem < 16 ? nelem : 16); i++) {
        if (fabsf(h[i] - expected) > 1e-3f * fabsf(expected) + 1e-6f) {
            fprintf(stderr, "[rank %d] verify fail: h[%zu]=%.4f expected=%.4f\n",
                    rank, i, h[i], expected);
            ok = 0;
            break;
        }
    }
    free(h);
    return ok;
}

/* =========================================================================
 * main
 * ========================================================================= */

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    /* ── Argument parsing ───────────────────────────────────────────────── */
    size_t nelem   = argc > 1 ? (size_t)atol(argv[1]) : 1048576;
    int    iters   = argc > 2 ? atoi(argv[2]) : 200;
    int    warmup  = argc > 3 ? atoi(argv[3]) : 50;
    const char* ib_dev  = argc > 4 ? argv[4] : NULL;
    int    ib_port = argc > 5 ? atoi(argv[5]) : 1;

    size_t nbytes = nelem * sizeof(float);

    /* ── GPU selection ─────────────────────────────────────────────────── */
    /*
     * local_nranks=1 (one rank per node) → local_rank is always 0.
     * The GPU is chosen per node (GPU 0 on every node).
     *
     * Note: using world_rank % n_gpu as local_rank would give local_rank=1 on
     * the second node (world_rank=1); that rank would then fail the
     * if(local_rank==0) condition in kccl_hier_allreduce, skip the inter-node
     * AllReduce and deadlock.
     */
    /* ── Current configuration: 1 GPU per node ─────────────────────────────────── */
    int local_nranks = 1;  /* 1 rank per node (can be extended to multi-GPU) */
    int node_rank    = world_rank / local_nranks;
    int n_nodes      = world_size / local_nranks;
    int local_rank   = 0;  /* always 0 when local_nranks=1 */
    CUDA_CHECK(cudaSetDevice(local_rank));

    if (world_rank == 0) {
        printf("=== KCCL Hierarchical AllReduce Benchmark ===\n");
        printf("  global ranks  : %d\n", world_size);
        printf("  nodes         : %d\n", n_nodes);
        printf("  local_nranks  : %d\n", local_nranks);
        printf("  nelem         : %zu  (%zu bytes)\n", nelem, nbytes);
        printf("  iters/warmup  : %d / %d\n", iters, warmup);
        printf("  IB device     : %s port %d\n", ib_dev ? ib_dev : "(auto)", ib_port);
        printf("\n");
        fflush(stdout);
    }

    /* ── GPU memory allocation ─────────────────────────────────────────── */
    float *d_send = NULL, *d_recv = NULL, *d_chunk = NULL;
    CUDA_CHECK(cudaMalloc(&d_send,  nbytes));
    CUDA_CHECK(cudaMalloc(&d_recv,  nbytes));
    CUDA_CHECK(cudaMalloc(&d_chunk, nbytes));  /* worst case: local_nranks=1 */

    /* init: sendbuf = (rank+1) x 1.0 */
    float init_val = (float)(world_rank + 1);
    {
        float* h_tmp = (float*)malloc(nbytes);
        for (size_t i = 0; i < nelem; i++) h_tmp[i] = init_val;
        CUDA_CHECK(cudaMemcpy(d_send, h_tmp, nbytes, cudaMemcpyHostToDevice));
        free(h_tmp);
    }

    /* ── Plugin loading ─────────────────────────────────────────────── */
    kccl_plugin_ops_t* gpu_ops = NULL;
    kccl_plugin_ops_t* ib_ops  = NULL;
    KCCL_CHECK(kccl_plugin_load("libkccl_plugin_gpu.so", &gpu_ops));
    /* the IB plugin is obtained via kccl_plugin_register() directly (statically linked) */
    ib_ops = kccl_plugin_register();
    if (!ib_ops) {
        fprintf(stderr, "[rank %d] IB plugin load failed\n", world_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ── kccl_init ────────────────────────────────────────────────── */
    KCCL_CHECK(kccl_init(NULL));
    KCCL_CHECK(ib_ops->init(NULL));

    /* ── IB device initialisation ─────────────────────────────────────────── */
    KCCL_CHECK(ib_plugin_init_ib(ib_dev, ib_port));

    /* ── IB MR registration (recvbuf + chunk) ────────────────────────────── */
    /*
     * GPUDirect RDMA: when GPU memory is registered with ibv_reg_mr(),
     * nvidia-peermem handles the DMA mapping.
     * mr->addr == GPU virtual address (used directly as the RDMA raddr)
     */
    kccl_memory_t recv_mem  = NULL;
    kccl_memory_t chunk_mem = NULL;
    KCCL_CHECK(ib_ops->mem_register(&recv_mem,  d_recv,  nbytes, KCCL_MEM_DEVICE));
    KCCL_CHECK(ib_ops->mem_register(&chunk_mem, d_chunk, nbytes, KCCL_MEM_DEVICE));

    uint64_t recv_raddr, chunk_raddr;
    uint32_t recv_rkey,  chunk_rkey;
    KCCL_CHECK(ib_plugin_get_mr_info(recv_mem,  &recv_raddr,  &recv_rkey));
    KCCL_CHECK(ib_plugin_get_mr_info(chunk_mem, &chunk_raddr, &chunk_rkey));

    /* ── IB QP pre-creation ─────────────────────────────────────────── */
    /*
     * inter_comm peer = the other node (peer_node_rank)
     * N=2 nodes: node 0 <-> node 1
     */
    int peer_node = 1 - node_rank;  /* N=2 only */

    uint32_t my_qpn, my_psn;
    KCCL_CHECK(ib_plugin_pre_create_qp(peer_node, &my_qpn, &my_psn));

    uint16_t my_lid;
    uint8_t  my_gid[16];
    KCCL_CHECK(ib_plugin_get_local_lid_gid(&my_lid, my_gid));

    /* ── MPI Allgather: exchange QP and buffer info ────────────────────── */
    peer_info_t my_info, all_info[64];
    memset(&my_info, 0, sizeof(my_info));
    my_info.lid           = my_lid;
    memcpy(my_info.gid, my_gid, 16);
    my_info.qpn           = my_qpn;
    my_info.psn           = my_psn;
    my_info.recvbuf_raddr = recv_raddr;
    my_info.recvbuf_rkey  = recv_rkey;
    my_info.recvbuf_virt  = recv_raddr;   /* GPU VA == RDMA addr (GPUDirect) */
    my_info.chunk_raddr   = chunk_raddr;
    my_info.chunk_rkey    = chunk_rkey;
    my_info.chunk_virt    = chunk_raddr;

    MPI_CHECK(MPI_Allgather(&my_info,  sizeof(peer_info_t), MPI_BYTE,
                             all_info,  sizeof(peer_info_t), MPI_BYTE,
                             MPI_COMM_WORLD));

    /* ── Set peer info in the IB plugin ─────────────────────────────── */
    /* The memset is required — this structure also holds the nqp/QPN list for
     * multi-QP mode, and since this example exchanges a single QP, nqp must be
     * 0 (= single QP). */
    ib_qp_connect_t peer_qp_info;
    memset(&peer_qp_info, 0, sizeof(peer_qp_info));
    peer_qp_info.lid = all_info[peer_node].lid;
    memcpy(peer_qp_info.gid, all_info[peer_node].gid, 16);
    peer_qp_info.qpn = all_info[peer_node].qpn;
    peer_qp_info.psn = all_info[peer_node].psn;
    KCCL_CHECK(ib_plugin_set_peer_qp(peer_node, &peer_qp_info));

    /* The inter-node ring AllReduce uses d_chunk as input and output.
     * peer_rbuf must be registered with the peer's d_chunk address for the
     * RDMA offset computation to be correct. */
    KCCL_CHECK(ib_plugin_set_peer_rbuf(
        peer_node,
        all_info[peer_node].chunk_raddr,
        all_info[peer_node].chunk_rkey,
        (void*)(uintptr_t)all_info[peer_node].chunk_virt));

    /* ── Create kccl_hier_comm ─────────────────────────────────────── */
    kccl_hier_comm_t* hcomm = NULL;
    KCCL_CHECK(kccl_hier_comm_create(
        &hcomm,
        world_rank, world_size,
        local_rank, local_nranks,
        gpu_ops, ib_ops,
        nbytes));

    /* attach d_chunk */
    hcomm->d_chunk = d_chunk;

    /* Register inter_comm peer_bufs: the base address the ring AllReduce uses
     * to compute PUT offsets.  Register the peer's d_chunk virtual address
     * (consistent with ib_plugin_set_peer_rbuf). */
    KCCL_CHECK(kccl_comm_register_peer_buf(
        hcomm->inter_comm, peer_node,
        (void*)(uintptr_t)all_info[peer_node].chunk_virt,
        nbytes));

    /* inter_comm semaphore exchange (IB: signal/wait) */
    kccl_semaphore_t my_inter_sem;
    KCCL_CHECK(kccl_comm_get_own_sem(hcomm->inter_comm, &my_inter_sem));
    /* set the semaphore's my_rank (IB wait reads g_sig_recv[node_rank]) */
    KCCL_CHECK(ib_plugin_set_sem_rank(my_inter_sem, node_rank));

    /* exchange peer semaphores */
    kccl_semaphore_t all_inter_sems[64];
    MPI_CHECK(MPI_Allgather(&my_inter_sem, sizeof(kccl_semaphore_t), MPI_BYTE,
                             all_inter_sems, sizeof(kccl_semaphore_t), MPI_BYTE,
                             MPI_COMM_WORLD));
    KCCL_CHECK(kccl_comm_set_peer_sem(hcomm->inter_comm, peer_node,
                                       all_inter_sems[peer_node]));

    /* ── Bootstrap: QP connection + RECV pre-post ──────────────────────── */
    /*
     * local_nranks==1, so the intra-node allgather is trivial (skipped).
     * inter comm bootstrap: calls kccl_comm_setup_p2p_channels.
     */
    KCCL_CHECK(kccl_hier_comm_bootstrap(hcomm, NULL, NULL, NULL));

    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Verification (once) ──────────────────────────────────────────────── */
    KCCL_CHECK(kccl_hier_allreduce(d_send, d_recv, nelem,
                                    KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                                    hcomm));
    MPI_Barrier(MPI_COMM_WORLD);

    int pass = verify(d_recv, nelem, world_size, init_val, world_rank);
    if (world_rank == 0) {
        printf("Correctness check: %s\n", pass ? "[PASS]" : "[FAIL]");
        fflush(stdout);
    }

    /* ── Warmup ──────────────────────────────────────────────────── */
    for (int i = 0; i < warmup; i++) {
        KCCL_CHECK(kccl_hier_allreduce(d_send, d_recv, nelem,
                                        KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                                        hcomm));
        MPI_Barrier(MPI_COMM_WORLD);
    }

    /* ── Measurement ────────────────────────────────────────────────────── */
    double t_min = DBL_MAX, t_max = 0, t_sum = 0;

    for (int i = 0; i < iters; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = now_us();

        KCCL_CHECK(kccl_hier_allreduce(d_send, d_recv, nelem,
                                        KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                                        hcomm));

        MPI_Barrier(MPI_COMM_WORLD);
        double dt = now_us() - t0;

        if (dt < t_min) t_min = dt;
        if (dt > t_max) t_max = dt;
        t_sum += dt;
    }

    /* ── Result output (rank 0 only) ────────────────────────────────────── */
    if (world_rank == 0) {
        double avg_us  = t_sum / iters;
        double algo_bw = (double)nbytes / avg_us / 1e3;   /* GB/s */
        /* N=2 nodes: BusBW factor = 2*(N-1)/N = 1.0 */
        double factor  = 2.0 * (world_size - 1.0) / world_size;
        double bus_bw  = algo_bw * factor;

        printf("\n--- Results (%zu bytes, %d iters) ---\n", nbytes, iters);
        printf("  Avg latency : %.2f us\n", avg_us);
        printf("  Min latency : %.2f us\n", t_min);
        printf("  Max latency : %.2f us\n", t_max);
        printf("  AlgoBW      : %.2f GB/s\n", algo_bw);
        printf("  BusBW       : %.2f GB/s  (factor=%.2f)\n", bus_bw, factor);
        printf("\n");
        printf("CSV: %zu,%.2f,%.2f,%.2f,%s\n",
               nbytes, avg_us, algo_bw, bus_bw, "kccl-hier-ib");
        fflush(stdout);
    }

    /* ── Cleanup ────────────────────────────────────────────────────── */
    kccl_hier_comm_destroy(hcomm);

    ib_ops->mem_deregister(recv_mem);
    ib_ops->mem_deregister(chunk_mem);

    cudaFree(d_chunk);
    cudaFree(d_recv);
    cudaFree(d_send);

    kccl_finalize();
    MPI_Finalize();
    return 0;
}
