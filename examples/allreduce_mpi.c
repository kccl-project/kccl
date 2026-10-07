/**
 * KCCL MPI AllReduce Benchmark  —  2-node
 * ===========================================================================
 *
 * Purpose
 * -------
 * Implements a hybrid KCCL + MPI ring AllReduce on a 2-node MPI setup and
 * compares its performance against the MPI_Allreduce reference.
 *
 * Design
 * ------
 * The put/signal/wait of the KCCL CPU plugin are shared-memory only, i.e.
 * limited to a single node.  Cross-node data movement is handled by the MPI
 * transport layer (MPI_Isend/Irecv), and the in-place reduce of received
 * data is handled by the KCCL reduce primitive.
 *
 *   Transport layer  : MPI_Isend / MPI_Irecv  (cross-node IB RDMA / TCP)
 *   Compute  layer   : KCCL kccl_reduce_primitive() → cpu_reduce (in-place)
 *
 * Ring AllReduce algorithm
 * ------------------------
 * Phase 1 — ReduceScatter  (nranks-1 steps)
 *   step k: rank r sends chunk[(r-k) mod n] to rank (r+1)%n.
 *           rank r receives from rank (r-1)%n and reduces into chunk[(r-k-1) mod n].
 *
 * Phase 2 — AllGather       (nranks-1 steps)
 *   step k: rank r sends its reduced chunk to rank (r+1)%n.
 *           rank r receives from rank (r-1)%n and copies it into that chunk's position.
 *
 * How to run
 * ----------
 *   # on node0:
 *   cat > /tmp/hostfile << 'HOSTEOF'
 *   node0 slots=2
 *   node1 slots=2
 *   HOSTEOF
 *
 *   BUILD=$KCCL_ROOT/build
 *   mpirun -np 4 --hostfile /tmp/hostfile \
 *          -x LD_LIBRARY_PATH=$BUILD \
 *          --mca btl openib,self,sm \
 *          --mca btl_openib_allow_ib 1 \
 *          $BUILD/examples/allreduce_mpi [nelem] [iters] [warmup]
 *
 *   Defaults: nelem=1048576  iters=50  warmup=10
 *
 * Output
 * ------
 *   - correctness check (KCCL ring vs MPI_Allreduce)
 *   - latency / AlgoBW / BusBW comparison table over several buffer sizes
 *   - node placement (which process runs on which node)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <mpi.h>

#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"

/* ── Constants ──────────────────────────────────────────────────────────────── */
#define MAX_RANKS        64
#define PLUGIN_PATH_MAX   4

/* ── Timing ─────────────────────────────────────────────────────────────── */
static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ── dtype size (used when extending to the GPU plugin) ────────────────────────────── */
static size_t dtype_size(kccl_dtype_t dtype) __attribute__((unused));
static size_t dtype_size(kccl_dtype_t dtype)
{
    switch (dtype) {
        case KCCL_DTYPE_INT8:    return 1;
        case KCCL_DTYPE_INT32:   return 4;
        case KCCL_DTYPE_INT64:   return 8;
        case KCCL_DTYPE_FLOAT32: return 4;
        case KCCL_DTYPE_FLOAT64: return 8;
        default:                 return 4;
    }
}

/* =========================================================================
 * KCCL plugin loading & communicator creation
 * ========================================================================= */
static kccl_comm_t kccl_setup(int rank, int nranks)
{
    /* order: KCCL_PLUGIN_PATH env var → explicit paths → automatic search */
    const char* env_path = getenv("KCCL_PLUGIN_PATH");
    const char* search_paths[] = {
        env_path,                       /* NULL when the variable is unset */
        "libkccl_plugin_cpu.so",        /* resolved next to libkccl.so first */
        "./libkccl_plugin_cpu.so",
        "/usr/local/lib/kccl/libkccl_plugin_cpu.so",
    };
    const int n_paths = (int)(sizeof(search_paths) / sizeof(search_paths[0]));

    kccl_plugin_ops_t* ops = NULL;
    const char* loaded_from = NULL;
    for (int i = 0; i < n_paths; i++) {
        if (!search_paths[i]) continue;
        if (kccl_plugin_load(search_paths[i], &ops) == KCCL_SUCCESS) {
            loaded_from = search_paths[i];
            break;
        }
    }
    if (!ops) {
        fprintf(stderr, "[rank %d] FATAL: CPU plugin not found.\n"
                "  Set the path via environment variable: export KCCL_PLUGIN_PATH=<path>\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (rank == 0)
        fprintf(stderr, "[KCCL] plugin loaded: %s (v%s)\n",
                loaded_from, ops->version ? ops->version : "?");

    kccl_config_t cfg = {0};
    cfg.device_type = KCCL_DEVICE_CPU;

    kccl_comm_t comm = NULL;
    kccl_result_t r = kccl_comm_create(&comm, nranks, rank, ops, &cfg);
    if (r != KCCL_SUCCESS) {
        fprintf(stderr, "[rank %d] kccl_comm_create failed: %d\n", rank, r);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return comm;
}

/* =========================================================================
 * KCCL + MPI hybrid ring AllReduce
 *
 * - data movement (cross-node):  MPI_Isend / MPI_Irecv
 * - local reduce (in-place):     kccl_reduce_primitive()
 *
 * sendbuf, recvbuf:  nelem floats (recvbuf = copy of sendbuf before the call)
 * tmp:               temporary buffer of at least chunk_size (caller-provided)
 * ========================================================================= */
static void ring_allreduce_mpi_kccl(
    float* recvbuf, float* tmp,
    size_t nelem,
    int rank, int nranks,
    kccl_comm_t comm)
{
    const size_t elem_bytes   = sizeof(float);
    const size_t total_bytes  = nelem * elem_bytes;
    const size_t chunk_count  = (nelem + (size_t)nranks - 1) / (size_t)nranks;
    const size_t chunk_bytes  = chunk_count * elem_bytes;

    int send_to   = (rank + 1) % nranks;
    int recv_from = (rank - 1 + nranks) % nranks;

    /* ── Phase 1: ReduceScatter ─────────────────────────────────────────── */
    for (int step = 0; step < nranks - 1; step++) {
        int send_chunk = ((rank - step) % nranks + nranks) % nranks;
        int recv_chunk = ((rank - step - 1) % nranks + nranks) % nranks;

        size_t s_off = (size_t)send_chunk * chunk_bytes;
        size_t r_off = (size_t)recv_chunk * chunk_bytes;

        /* clamp the last chunk to the total size */
        size_t s_sz = (s_off + chunk_bytes <= total_bytes)
                    ? chunk_bytes
                    : (s_off < total_bytes ? total_bytes - s_off : 0);
        size_t r_sz = (r_off + chunk_bytes <= total_bytes)
                    ? chunk_bytes
                    : (r_off < total_bytes ? total_bytes - r_off : 0);
        if (s_sz == 0 || r_sz == 0) continue;

        MPI_Request reqs[2];
        MPI_Status  stats[2];

        /* MPI asynchronous send/recv */
        MPI_Isend((char*)recvbuf + s_off, (int)(s_sz / elem_bytes),
                  MPI_FLOAT, send_to, step, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(tmp, (int)(r_sz / elem_bytes),
                  MPI_FLOAT, recv_from, step, MPI_COMM_WORLD, &reqs[1]);
        MPI_Waitall(2, reqs, stats);

        /* KCCL reduce: recvbuf[recv_chunk] += tmp */
        kccl_buffer_t dst = {
            .ptr   = (char*)recvbuf + r_off,
            .size  = r_sz,
            .dtype = KCCL_DTYPE_FLOAT32,
            .count = r_sz / elem_bytes
        };
        kccl_buffer_t src = {
            .ptr   = tmp,
            .size  = r_sz,
            .dtype = KCCL_DTYPE_FLOAT32,
            .count = r_sz / elem_bytes
        };
        kccl_reduce_primitive(comm, rank,   /* dst_rank = self (in-place) */
                              &dst, &src,
                              r_sz / elem_bytes,
                              KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, NULL);
    }

    /* ── Phase 2: AllGather ─────────────────────────────────────────────── */
    for (int step = 0; step < nranks - 1; step++) {
        int send_chunk = ((rank - step + 1) % nranks + nranks) % nranks;
        int recv_chunk = ((rank - step) % nranks + nranks) % nranks;

        size_t s_off = (size_t)send_chunk * chunk_bytes;
        size_t r_off = (size_t)recv_chunk * chunk_bytes;

        size_t s_sz = (s_off + chunk_bytes <= total_bytes)
                    ? chunk_bytes
                    : (s_off < total_bytes ? total_bytes - s_off : 0);
        size_t r_sz = (r_off + chunk_bytes <= total_bytes)
                    ? chunk_bytes
                    : (r_off < total_bytes ? total_bytes - r_off : 0);
        if (s_sz == 0 || r_sz == 0) continue;

        MPI_Request reqs[2];
        MPI_Status  stats[2];

        MPI_Isend((char*)recvbuf + s_off, (int)(s_sz / elem_bytes),
                  MPI_FLOAT, send_to,   nranks + step, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv((char*)recvbuf + r_off, (int)(r_sz / elem_bytes),
                  MPI_FLOAT, recv_from, nranks + step, MPI_COMM_WORLD, &reqs[1]);
        MPI_Waitall(2, reqs, stats);
    }
}

/* =========================================================================
 * Single-size benchmark: correctness + latency + bandwidth
 * ========================================================================= */
typedef struct {
    double kccl_lat_us;
    double mpi_lat_us;
    int    kccl_pass;
    int    mpi_pass;
} bench_result_t;

static bench_result_t run_bench(
    size_t nelem, int iters, int warmup,
    int rank, int nranks,
    kccl_comm_t comm)
{
    bench_result_t res = {0, 0, 1, 1};

    float* sendbuf  = (float*)malloc(nelem * sizeof(float));
    float* kccl_buf = (float*)malloc(nelem * sizeof(float));
    float* mpi_buf  = (float*)malloc(nelem * sizeof(float));
    float* tmp      = (float*)malloc(((nelem / (size_t)nranks + 1)) * sizeof(float));

    if (!sendbuf || !kccl_buf || !mpi_buf || !tmp) {
        fprintf(stderr, "[rank %d] malloc failed (nelem=%zu)\n", rank, nelem);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* init: each rank uses the value (rank+1) */
    for (size_t i = 0; i < nelem; i++) sendbuf[i] = (float)(rank + 1);

    /* ── Correctness check ── */
    memcpy(kccl_buf, sendbuf, nelem * sizeof(float));
    ring_allreduce_mpi_kccl(kccl_buf, tmp, nelem, rank, nranks, comm);
    MPI_Allreduce(sendbuf, mpi_buf, (int)nelem, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);

    float expected = 0;
    for (int i = 0; i < nranks; i++) expected += (float)(i + 1);

    for (size_t i = 0; i < nelem; i++) {
        if (fabsf(kccl_buf[i] - expected) > 1e-3f) { res.kccl_pass = 0; break; }
    }
    for (size_t i = 0; i < nelem; i++) {
        if (fabsf(mpi_buf[i]  - expected) > 1e-3f) { res.mpi_pass  = 0; break; }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Warmup ── */
    for (int i = 0; i < warmup; i++) {
        memcpy(kccl_buf, sendbuf, nelem * sizeof(float));
        ring_allreduce_mpi_kccl(kccl_buf, tmp, nelem, rank, nranks, comm);
        MPI_Allreduce(sendbuf, mpi_buf, (int)nelem, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── KCCL measurement ── */
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) {
        memcpy(kccl_buf, sendbuf, nelem * sizeof(float));
        ring_allreduce_mpi_kccl(kccl_buf, tmp, nelem, rank, nranks, comm);
    }
    double kccl_local_us = (now_sec() - t0) * 1e6 / iters;
    MPI_Reduce(&kccl_local_us, &res.kccl_lat_us, 1,
               MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);

    /* ── MPI measurement ── */
    t0 = now_sec();
    for (int i = 0; i < iters; i++)
        MPI_Allreduce(sendbuf, mpi_buf, (int)nelem, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    double mpi_local_us = (now_sec() - t0) * 1e6 / iters;
    MPI_Reduce(&mpi_local_us, &res.mpi_lat_us, 1,
               MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    free(sendbuf); free(kccl_buf); free(mpi_buf); free(tmp);
    return res;
}

/* =========================================================================
 * main
 * ========================================================================= */
int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, nranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    /* arguments */
    size_t nelem_default = argc > 1 ? (size_t)atoll(argv[1]) : 1048576;
    int    iters         = argc > 2 ? atoi(argv[2]) : 50;
    int    warmup        = argc > 3 ? atoi(argv[3]) : 10;
    int    sweep         = argc > 4 ? atoi(argv[4]) : 0;  /* 1 = size sweep */

    /* collect host names */
    char hostname[256] = {0};
    gethostname(hostname, sizeof(hostname) - 1);

    /* gather every rank's host name on rank 0 */
    char all_hosts[MAX_RANKS][256];
    MPI_Gather(hostname, 256, MPI_CHAR,
               all_hosts, 256, MPI_CHAR,
               0, MPI_COMM_WORLD);

    /* KCCL initialisation */
    kccl_comm_t comm = kccl_setup(rank, nranks);
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Header output (rank 0) ── */
    if (rank == 0) {
        printf("\n");
        printf("╔══════════════════════════════════════════════════════════════════╗\n");
        printf("║     KCCL + MPI Ring AllReduce Benchmark  —  2-node             ║\n");
        printf("╠══════════════════════════════════════════════════════════════════╣\n");
        printf("║  Transport : MPI_Isend/Irecv  (cross-node IB RDMA / TCP)       ║\n");
        printf("║  Compute   : KCCL reduce primitive  (in-place CPU reduce)      ║\n");
        printf("║  Algorithm : Ring AllReduce (ReduceScatter + AllGather)        ║\n");
        printf("╠══════════════════════════════════════════════════════════════════╣\n");
        printf("║  nranks=%-4d  iters=%-4d  warmup=%-4d                           ║\n",
               nranks, iters, warmup);
        printf("╠══════════════════════════════════════════════════════════════════╣\n");
        printf("║  Rank placement:                                                ║\n");
        for (int r = 0; r < nranks && r < MAX_RANKS; r++)
            printf("║    rank %-2d → %-52s║\n", r, all_hosts[r]);
        printf("╚══════════════════════════════════════════════════════════════════╝\n\n");
    }

    /* ── Single size or size sweep ──
     * In float32 elements; bytes = nelem*4.
     *   256=1KB / 1024=4KB / 4096=16KB / 16384=64KB / 65536=256KB
     *   262144=1MB / 1048576=4MB / 4194304=16MB / 16777216=64MB / 33554432=128MB
     * Same range (1KB..128MB) as the NCCL and GPU-API sweep scripts. */
    size_t sweep_sizes[] = {
        256, 1024, 4096, 16384, 65536, 262144,
        1048576, 4194304, 16777216, 33554432
    };
    const char* sweep_labels[] = {
        "1KB", "4KB", "16KB", "64KB", "256KB", "1MB",
        "4MB", "16MB", "64MB", "128MB"
    };
    int n_sweep = (int)(sizeof(sweep_sizes) / sizeof(sweep_sizes[0]));

    if (rank == 0) {
        printf("── Correctness and performance results ──────────────────────────────────────────────\n");
        printf("  %-12s  %-8s  %10s  %10s  %10s  %10s  %6s\n",
               "Size(MB)", "Correct", "KCCL-Lat", "MPI-Lat", "KCCL-BW", "MPI-BW", "Ratio");
        printf("  %-12s  %-8s  %10s  %10s  %10s  %10s  %6s\n",
               "", "", "(us)", "(us)", "(GB/s)", "(GB/s)", "K/M");
        printf("  %s\n",
               "─────────────────────────────────────────────────────────────────────────────────");
    }

    int any_fail = 0;

    /* sweep=1: several sizes, otherwise nelem_default only */
    size_t*      sizes   = sweep ? sweep_sizes  : &nelem_default;
    const char** labels  = sweep ? sweep_labels : NULL;
    int          n_sizes = sweep ? n_sweep      : 1;

    for (int si = 0; si < n_sizes; si++) {
        size_t nelem = sizes[si];
        bench_result_t r = run_bench(nelem, iters, warmup, rank, nranks, comm);

        if (rank == 0) {
            double factor   = 2.0 * (nranks - 1.0) / nranks;
            double size_mb  = nelem * 4.0 / 1e6;
            double kccl_bw  = (r.kccl_lat_us > 0)
                            ? size_mb / (r.kccl_lat_us * 1e-6) / 1e3 * factor
                            : 0;
            double mpi_bw   = (r.mpi_lat_us > 0)
                            ? size_mb / (r.mpi_lat_us  * 1e-6) / 1e3 * factor
                            : 0;
            double ratio    = (mpi_bw > 0) ? kccl_bw / mpi_bw : 0;
            int    ok       = r.kccl_pass && r.mpi_pass;
            if (!ok) any_fail = 1;

            printf("  %-12.3f  %-8s  %10.1f  %10.1f  %10.3f  %10.3f  %5.0f%%\n",
                   size_mb,
                   ok ? "PASS" : (r.kccl_pass ? "MPI-FAIL" : "KCCL-FAIL"),
                   r.kccl_lat_us, r.mpi_lat_us,
                   kccl_bw, mpi_bw,
                   ratio * 100.0);

            /* ── Machine-parseable line (grepped by the sweep script) ──
             * RESULT,size_bytes,label,nelem,kccl_us,mpi_us,kccl_bus_gbps,mpi_bus_gbps,pass */
            char lbl[32];
            if (labels) snprintf(lbl, sizeof(lbl), "%s", labels[si]);
            else        snprintf(lbl, sizeof(lbl), "%zuB", nelem * 4);
            printf("RESULT,%zu,%s,%zu,%.3f,%.3f,%.4f,%.4f,%s\n",
                   nelem * 4, lbl, nelem,
                   r.kccl_lat_us, r.mpi_lat_us,
                   kccl_bw, mpi_bw,
                   ok ? "PASS" : "FAIL");
            fflush(stdout);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    /* ── Summary ── */
    if (rank == 0) {
        printf("  %s\n\n",
               "─────────────────────────────────────────────────────────────────────────────────");

        if (!any_fail)
            printf("  [PASS] all correctness checks passed\n\n");
        else
            printf("  [FAIL] some correctness mismatches — check buffer initialisation\n\n");

        printf("── Interpretation and next steps ────────────────────────────────────────────────────\n\n");
        printf("  Current path : MPI_Isend/Irecv (transport) + KCCL cpu_reduce (compute)\n");
        printf("  BusBW formula: 2*(n-1)/n * size / latency\n\n");

        printf("  Expected performance (2-node, 100 Gb IB):\n");
        printf("    MPI_Allreduce (UCX/OpenMPI)   : ~10-12 GB/s busBW (large buffers)\n");
        printf("    KCCL ring (this program)      : ~8-10 GB/s  (including memcpy overhead)\n\n");

        printf("  Running a size sweep:\n");
        printf("    mpirun ... allreduce_mpi 0 50 10 1\n");
        printf("    (last argument '1' = sweep mode)\n\n");
    }

    kccl_comm_destroy(comm);
    MPI_Finalize();
    return any_fail ? 1 : 0;
}
