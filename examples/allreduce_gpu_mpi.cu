/**
 * allreduce_gpu_mpi.cu — KCCL 2-node GPU AllReduce via MPI
 *
 * Architecture (2 MPI ranks, 1 GPU per rank):
 *   rank0: node0, GPU0  /  rank1: node1, GPU0
 *
 * Supported transport paths (selected via the KCCL_CUDA_AWARE environment variable):
 *
 *   [default] CPU staging (pinned memory):
 *     GPU→cudaMemcpyDtoH→pinned host → MPI over IB → pinned host→cudaMemcpyHtoD→GPU
 *
 *   [KCCL_CUDA_AWARE=1] GPUDirect RDMA:
 *     GPU → MPI over IB (direct, bypassing the CPU) → GPU
 *     Requirements: CUDA-aware OpenMPI (--with-cuda), nvidia-peermem kernel module
 *
 * Ring AllReduce (2-rank):
 *   Phase 1 – ReduceScatter
 *     r: sendbuf[peer_half] → peer  /  receive peer_half, then reduce
 *   Phase 2 – AllGather
 *     r: recvbuf[my_half] → peer  /  receive peer_half
 *
 * Usage:
 *   # UCX (recommended, OpenMPI 4.x default):
 *   mpirun -np 2 --hostfile hostfile --map-by node \
 *     -x LD_LIBRARY_PATH -x KCCL_CUDA_AWARE \
 *     $BUILD/examples/allreduce_gpu_mpi [nelem] [iters] [warmup]
 *
 *   # openib (legacy):
 *   mpirun -np 2 --hostfile hostfile --map-by node \
 *     --mca pml ob1 --mca btl openib,self,vader \
 *     --mca btl_openib_allow_ib 1 \
 *     -x LD_LIBRARY_PATH -x KCCL_CUDA_AWARE \
 *     $BUILD/examples/allreduce_gpu_mpi [nelem] [iters] [warmup]
 *
 *   # Enable GPUDirect RDMA:
 *   KCCL_CUDA_AWARE=1 mpirun ...
 *
 *   BUILD is the KCCL build directory (e.g. $KCCL_ROOT/build); the hostfile
 *   lists one slot per node ("node0 slots=1", "node1 slots=1").
 */

#include <mpi.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

/* compile-time CUDA-aware MPI support check (OpenMPI only) */
#ifdef OPEN_MPI
#  include <mpi-ext.h>
#endif

/* ── macros ─────────────────────────────────────────────────────────────── */
#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t _e = (x);                                                \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "[rank%d] CUDA error: %s at %s:%d\n",           \
                    g_rank, cudaGetErrorString(_e), __FILE__, __LINE__);     \
            MPI_Abort(MPI_COMM_WORLD, 1);                                    \
        }                                                                    \
    } while(0)

static int g_rank = -1;  /* used by the CUDA_CHECK macro */

/* ── GPU kernel: dst[i] += src[i] (reduce step of the CUDA-aware path) ───────── */
__global__ static void add_f32_kernel(float* dst, const float* src, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

static void gpu_add(float* dst, const float* src, size_t n)
{
    int threads = 256;
    int blocks  = (int)((n + threads - 1) / threads);
    add_f32_kernel<<<blocks, threads>>>(dst, src, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

/* ── timing ─────────────────────────────────────────────────────────────── */
static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* ─────────────────────────────────────────────────────────────────────────
 * [Path 1] CPU staging (default)
 * GPU→pinned host → MPI_Sendrecv over IB → pinned host→GPU
 * ───────────────────────────────────────────────────────────────────────── */
static void ring_allreduce_cpu_staging(
    float* d_sendbuf, float* d_recvbuf,
    float* h_tx, float* h_rx,
    size_t nelem, int rank)
{
    int    peer     = 1 - rank;
    size_t half     = nelem / 2;
    size_t my_off   = (rank == 0) ? 0    : half;
    size_t my_cnt   = (rank == 0) ? half : nelem - half;
    size_t peer_off = (rank == 0) ? half : 0;
    size_t peer_cnt = nelem - my_cnt;

    /* Phase 1: ReduceScatter ──────────────────────────────────────────── */
    CUDA_CHECK(cudaMemcpy(h_tx, d_sendbuf + peer_off,
                          peer_cnt * sizeof(float), cudaMemcpyDeviceToHost));

    MPI_Sendrecv(h_tx, (int)peer_cnt, MPI_FLOAT, peer, 10,
                 h_rx, (int)my_cnt,   MPI_FLOAT, peer, 10,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    /* CPU reduce: h_rx[i] += sendbuf[my_off+i] */
    CUDA_CHECK(cudaMemcpy(h_tx, d_sendbuf + my_off,
                          my_cnt * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < my_cnt; i++) h_rx[i] += h_tx[i];

    CUDA_CHECK(cudaMemcpy(d_recvbuf + my_off, h_rx,
                          my_cnt * sizeof(float), cudaMemcpyHostToDevice));

    /* Phase 2: AllGather ──────────────────────────────────────────────── */
    CUDA_CHECK(cudaMemcpy(h_tx, d_recvbuf + my_off,
                          my_cnt * sizeof(float), cudaMemcpyDeviceToHost));

    MPI_Sendrecv(h_tx, (int)my_cnt,   MPI_FLOAT, peer, 20,
                 h_rx, (int)peer_cnt, MPI_FLOAT, peer, 20,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    CUDA_CHECK(cudaMemcpy(d_recvbuf + peer_off, h_rx,
                          peer_cnt * sizeof(float), cudaMemcpyHostToDevice));
}

/* ─────────────────────────────────────────────────────────────────────────
 * [Path 2] GPUDirect RDMA (CUDA-aware MPI)
 * GPU pointers are passed to MPI directly — no CPU staging.
 * d_tmp: pre-allocated temporary GPU buffer (at least nelem floats)
 *
 * Requirements:
 *   - CUDA-aware OpenMPI: ompi_info | grep -i cuda
 *   - nvidia-peermem kernel module: lsmod | grep nvidia_peermem
 *   - HCA with IB GPUDirect RDMA support
 * ───────────────────────────────────────────────────────────────────────── */
static void ring_allreduce_cudaaware(
    float* d_sendbuf, float* d_recvbuf,
    float* d_tmp,           /* temporary GPU buffer (at least my_cnt floats) */
    size_t nelem, int rank)
{
    int    peer     = 1 - rank;
    size_t half     = nelem / 2;
    size_t my_off   = (rank == 0) ? 0    : half;
    size_t my_cnt   = (rank == 0) ? half : nelem - half;
    size_t peer_off = (rank == 0) ? half : 0;
    size_t peer_cnt = nelem - my_cnt;

    /* Phase 1: ReduceScatter ──────────────────────────────────────────── */
    /* pass GPU pointers to MPI directly (GPUDirect RDMA) */
    MPI_Sendrecv(d_sendbuf + peer_off, (int)peer_cnt, MPI_FLOAT, peer, 10,
                 d_tmp,                (int)my_cnt,   MPI_FLOAT, peer, 10,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    /* GPU kernel: d_recvbuf[my_off] = d_sendbuf[my_off] + d_tmp */
    CUDA_CHECK(cudaMemcpy(d_recvbuf + my_off, d_sendbuf + my_off,
                          my_cnt * sizeof(float), cudaMemcpyDeviceToDevice));
    gpu_add(d_recvbuf + my_off, d_tmp, my_cnt);

    /* Phase 2: AllGather ──────────────────────────────────────────────── */
    MPI_Sendrecv(d_recvbuf + my_off,   (int)my_cnt,   MPI_FLOAT, peer, 20,
                 d_recvbuf + peer_off, (int)peer_cnt, MPI_FLOAT, peer, 20,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

/* ── Runtime check for CUDA-aware MPI support ─────────────────────────────── */
static int check_cuda_aware_mpi(void)
{
#if defined(OPEN_MPI) && defined(MPIX_CUDA_AWARE_SUPPORT)
    return MPIX_CUDA_AWARE_SUPPORT ? 1 : 0;
#else
    /* no compile-time info — rely on the environment variable only */
    return -1;  /* unknown */
#endif
}

/* ── main ───────────────────────────────────────────────────────────────── */
int main(int argc, char** argv)
{
    setbuf(stdout, NULL);

    MPI_Init(&argc, &argv);

    int rank, nranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    g_rank = rank;

    if (nranks != 2) {
        if (rank == 0)
            fprintf(stderr, "ERROR: exactly 2 MPI ranks required (got %d)\n", nranks);
        MPI_Finalize();
        return 1;
    }

    size_t nelem  = argc > 1 ? (size_t)atoll(argv[1]) : 1048576;
    int    iters  = argc > 2 ? atoi(argv[2]) : 50;
    int    warmup = argc > 3 ? atoi(argv[3]) : 10;

    /* CUDA-aware MPI / GPUDirect RDMA path selection
     *
     * KCCL_CUDA_AWARE=1  : check whether OpenMPI was built with CUDA and use
     *                       the CUDA-aware path if so.  Even without CUDA
     *                       support in OpenMPI, UCX + nvidia-peermem can handle
     *                       it, so combining with KCCL_FORCE_RDMA=1 forces it on.
     * KCCL_FORCE_RDMA=1  : ignore the MPIX_CUDA_AWARE_SUPPORT check and pass
     *                       GPU pointers to MPI directly.  With UCX as the pml
     *                       and nvidia-peermem loaded this is real GPUDirect
     *                       RDMA.  A crash points to nvidia-peermem or UCX CUDA
     *                       support problems.
     */
    int use_cuda_aware = 0;
    const char* env_ca    = getenv("KCCL_CUDA_AWARE");
    const char* env_force = getenv("KCCL_FORCE_RDMA");
    int force_rdma = (env_force && atoi(env_force) == 1);

    if (env_ca && atoi(env_ca) == 1) {
        int support = check_cuda_aware_mpi();
        if (support == 0 && !force_rdma) {
            if (rank == 0)
                fprintf(stderr,
                    "[WARN] KCCL_CUDA_AWARE=1 requested but OpenMPI has no CUDA-aware support.\n"
                    "       Falling back to CPU staging.\n"
                    "       To force it via UCX+nvidia-peermem: KCCL_FORCE_RDMA=1 KCCL_CUDA_AWARE=1\n"
                    "       To rebuild CUDA-aware OpenMPI: https://www.open-mpi.org/faq/?category=buildcuda\n");
        } else if (support == 0 && force_rdma) {
            if (rank == 0)
                fprintf(stdout,
                    "[INFO] KCCL_FORCE_RDMA=1: ignoring MPIX_CUDA_AWARE_SUPPORT=0 and passing GPU pointers directly.\n"
                    "       Attempting GPUDirect RDMA via the UCX+nvidia-peermem path.\n");
            use_cuda_aware = 1;
        } else {
            use_cuda_aware = 1;
        }
    } else if (force_rdma) {
        if (rank == 0)
            fprintf(stdout,
                "[INFO] KCCL_FORCE_RDMA=1: passing GPU pointers directly (CUDA-aware path).\n");
        use_cuda_aware = 1;
    }

    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    char hostname[256];
    gethostname(hostname, sizeof(hostname));

    for (int r = 0; r < nranks; r++) {
        if (rank == r)
            printf("  [rank%d] node=%-10s  GPU: %s\n", rank, hostname, prop.name);
        MPI_Barrier(MPI_COMM_WORLD);
    }

    if (rank == 0) {
        const char* transport = use_cuda_aware ? "GPUDirect RDMA (CUDA-aware MPI)" :
                                                 "CPU pinned staging";
        printf("\n╔══════════════════════════════════════════════════════════════╗\n");
        printf("║  KCCL 2-node GPU AllReduce (MPI + CUDA)                      ║\n");
        printf("╠══════════════════════════════════════════════════════════════╣\n");
        printf("║  nranks=%-2d  nelem=%-9zu (%.1f MB)  iters=%-4d           ║\n",
               nranks, nelem, nelem * 4.0 / 1e6, iters);
        printf("║  Transport : InfiniBand HDR (200 Gb/s)                       ║\n");
        printf("║  Mode      : %-46s  ║\n", transport);
        printf("╚══════════════════════════════════════════════════════════════╝\n\n");
        printf("  Running warmup (%d iters)...\n", warmup);
    }

    size_t nbytes = nelem * sizeof(float);

    /* GPU buffers */
    float *d_sendbuf, *d_recvbuf;
    CUDA_CHECK(cudaMalloc(&d_sendbuf, nbytes));
    CUDA_CHECK(cudaMalloc(&d_recvbuf, nbytes));

    /* CPU staging buffers (CPU staging path) */
    float *h_tx = NULL, *h_rx = NULL;
    if (!use_cuda_aware) {
        CUDA_CHECK(cudaMallocHost(&h_tx, nbytes));
        CUDA_CHECK(cudaMallocHost(&h_rx, nbytes));
    }

    /* temporary GPU buffer for the CUDA-aware path */
    float *d_tmp = NULL;
    if (use_cuda_aware) {
        size_t half_bytes = (nelem / 2 + 1) * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_tmp, half_bytes));
    }

    /* buffer init: sendbuf = recvbuf = (rank+1).0f */
    auto reinit = [&]() {
        float val = (float)(rank + 1);
        if (!use_cuda_aware) {
            for (size_t i = 0; i < nelem; i++) h_tx[i] = val;
            CUDA_CHECK(cudaMemcpy(d_sendbuf, h_tx, nbytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_recvbuf, h_tx, nbytes, cudaMemcpyHostToDevice));
        } else {
            /* GPU fill via a temporary host buffer */
            float *htmp = (float*)malloc(nbytes);
            for (size_t i = 0; i < nelem; i++) htmp[i] = val;
            CUDA_CHECK(cudaMemcpy(d_sendbuf, htmp, nbytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_recvbuf, htmp, nbytes, cudaMemcpyHostToDevice));
            free(htmp);
        }
    };

    /* Warmup */
    for (int i = 0; i < warmup; i++) {
        reinit();
        if (use_cuda_aware)
            ring_allreduce_cudaaware(d_sendbuf, d_recvbuf, d_tmp, nelem, rank);
        else
            ring_allreduce_cpu_staging(d_sendbuf, d_recvbuf, h_tx, h_rx, nelem, rank);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) printf("  Warmup done. Running benchmark (%d iters)...\n\n", iters);

    /* Benchmark */
    reinit();
    double t0 = now_us();
    for (int i = 0; i < iters; i++) {
        if (use_cuda_aware)
            ring_allreduce_cudaaware(d_sendbuf, d_recvbuf, d_tmp, nelem, rank);
        else
            ring_allreduce_cpu_staging(d_sendbuf, d_recvbuf, h_tx, h_rx, nelem, rank);
        if (i < iters - 1) reinit();
    }
    double elapsed_us = (now_us() - t0) / iters;

    /* correctness check */
    float *h_verify = (float*)malloc(nbytes);
    CUDA_CHECK(cudaMemcpy(h_verify, d_recvbuf, nbytes, cudaMemcpyDeviceToHost));
    float expected = 3.0f;  /* rank0=1.0 + rank1=2.0 */
    int ok = 1;
    for (size_t i = 0; i < nelem; i++) {
        if (fabsf(h_verify[i] - expected) > 1e-3f) { ok = 0; break; }
    }
    free(h_verify);

    /* aggregate results */
    double global_us = 0.0;
    int    global_ok = 0;
    MPI_Reduce(&elapsed_us, &global_us, 1, MPI_DOUBLE, MPI_MAX,  0, MPI_COMM_WORLD);
    MPI_Allreduce(&ok, &global_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    if (rank == 0) {
        double algo_bw = (double)(nelem * sizeof(float)) / (global_us * 1e-6) / 1e9;
        double bus_bw  = algo_bw * 2.0 * (nranks - 1.0) / nranks;

        printf("── Correctness ───────────────────────────────────────────────\n");
        printf("  AllReduce (rank0=1.0 + rank1=2.0, expected=%.1f): %s\n\n",
               expected, global_ok ? "[PASS]" : "[FAIL]");

        printf("── Performance ───────────────────────────────────────────────\n");
        printf("  Size         : %.2f MB\n",   nelem * 4.0 / 1e6);
        printf("  Avg latency  : %.2f us\n",   global_us);
        printf("  AlgoBW       : %.2f GB/s\n", algo_bw);
        printf("  BusBW        : %.2f GB/s\n", bus_bw);
        printf("  Mode         : %s\n\n",
               use_cuda_aware ? "GPUDirect RDMA" : "CPU staging");

        if (!use_cuda_aware) {
            printf("  Tip: enable GPUDirect RDMA with KCCL_CUDA_AWARE=1 (requires CUDA-aware OpenMPI)\n\n");
        }
    }

    /* Cleanup */
    if (h_tx) CUDA_CHECK(cudaFreeHost(h_tx));
    if (h_rx) CUDA_CHECK(cudaFreeHost(h_rx));
    if (d_tmp) CUDA_CHECK(cudaFree(d_tmp));
    CUDA_CHECK(cudaFree(d_sendbuf));
    CUDA_CHECK(cudaFree(d_recvbuf));

    MPI_Finalize();
    return global_ok ? 0 : 1;
}
