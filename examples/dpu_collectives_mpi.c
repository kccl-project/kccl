/**
 * KCCL - Korean Collective Communication Library
 *
 * dpu_collectives_mpi.c - K-DPU plugin collectives across processes and hosts
 *
 * Checks every collective the DPU plugin supports, over a size sweep, and
 * reports AllReduce / AllGather bandwidth with the nccl-tests definitions.
 * MPI is used only to launch ranks and exchange bootstrap data.
 *
 * Run (one rank per host, each with its own device):
 *   mpirun -np 2 -H hostA,hostB -x KCCL_DPU_IB_DEV=<dev> ./dpu_collectives_mpi
 *
 * Arguments: [max_bytes=67108864] [iters=20] [inplace=0|1]
 *
 * The timed AllReduce runs out of place (sendbuf -> window) by default;
 * inplace=1 times it in the window, where host memory bandwidth limits it.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>

#include <mpi.h>

#include "kccl/kccl.h"
#include "kccl_plugin_dpu_ext.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

static int g_rank, g_nranks;

static kccl_result_t mpi_allgather(void* ctx, const void* local, void* all,
                                   size_t elem_size, int nranks, int rank) {
    (void)ctx; (void)nranks; (void)rank;
    return MPI_Allgather(local, (int)elem_size, MPI_BYTE, all, (int)elem_size,
                         MPI_BYTE, MPI_COMM_WORLD) == MPI_SUCCESS
           ? KCCL_SUCCESS : KCCL_ERR_TRANSPORT;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

#define CHECK(x) do { kccl_result_t _r = (x); if (_r != KCCL_SUCCESS) { \
    fprintf(stderr, "[rank %d] %s failed: %d (%s)\n", g_rank, #x, _r,    \
            kccl_result_str(_r)); MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

static int report(const char* name, size_t bytes, int ok) {
    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (g_rank == 0 && !all_ok) printf("  FAIL %-14s %10zu bytes\n", name, bytes);
    return all_ok;
}

/* Large buffers on whole 2 MiB pages, marked for huge pages before they are
 * written; see src/plugins/dpu/README.md, Large buffers. */
static void* page_alloc(size_t n) {
    const size_t a = n >= ((size_t)64 << 20) ? (size_t)2 << 20 : 4096;
    const size_t bytes = (n + a - 1) & ~(a - 1);
    void* p = aligned_alloc(a, bytes);
    if (p && a > 4096) (void)madvise(p, bytes, MADV_HUGEPAGE);
    return p;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_nranks);
    size_t max_bytes = argc > 1 ? strtoull(argv[1], NULL, 0) : (64u << 20);
    int    iters     = argc > 2 ? atoi(argv[2]) : 20;
    const int inplace = argc > 3 && atoi(argv[3]) != 0;
    const int n = g_nranks;

    CHECK(kccl_dpu_init(NULL));
    kccl_plugin_ops_t* ops = kccl_plugin_register();

    /* The window peers write into has to hold the largest gathered result. */
    const size_t win_bytes = max_bytes * (size_t)n;
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_KDPU,
                          .max_buffer_size = win_bytes };
    kccl_comm_t comm;
    CHECK(kccl_comm_create(&comm, n, g_rank, ops, &cfg));
    float* win  = page_alloc(win_bytes);
    float* send = page_alloc(win_bytes);
    float* out  = malloc(max_bytes);
    if (!win || !send || !out) MPI_Abort(MPI_COMM_WORLD, 1);
    memset(win, 0, win_bytes);
    CHECK(kccl_dpu_bootstrap(comm, win, win_bytes, mpi_allgather, NULL));
    /* Registered, puts read sendbuf directly instead of through staging. */
    kccl_memory_t send_mh;
    CHECK(kccl_mem_register(&send_mh, send, win_bytes, KCCL_MEM_HOST, comm));

    int fails = 0;
    for (size_t bytes = 1024; bytes <= max_bytes; bytes *= 2) {
        const size_t cnt = bytes / sizeof(float);
        int ok;

        /* AllReduce SUM, in the window: rank r contributes r + 1 + i % 7 */
        for (size_t i = 0; i < cnt; i++) win[i] = (float)(g_rank + 1 + i % 7);
        CHECK(kccl_allreduce(win, win, cnt, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL));
        ok = 1;
        for (size_t i = 0; i < cnt && ok; i++)
            ok = win[i] == (float)(n * (n + 1) / 2 + n * (int)(i % 7));
        fails += !report("allreduce", bytes, ok);

        /* AllReduce SUM, sendbuf -> window */
        for (size_t i = 0; i < cnt; i++) send[i] = (float)(g_rank + 2 + i % 5);
        CHECK(kccl_allreduce(send, win, cnt, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL));
        ok = 1;
        for (size_t i = 0; i < cnt && ok; i++)
            ok = win[i] == (float)(n * (n + 3) / 2 + n * (int)(i % 5));
        fails += !report("allreduce oop", bytes, ok);

        /* AllGather: rank r's block holds r */
        for (size_t i = 0; i < cnt; i++) send[i] = (float)g_rank;
        CHECK(kccl_allgather(send, win, cnt, KCCL_DTYPE_FLOAT32, comm, NULL));
        ok = 1;
        for (int r = 0; r < n && ok; r++)
            for (size_t i = 0; i < cnt && ok; i++) ok = win[(size_t)r * cnt + i] == (float)r;
        fails += !report("allgather", bytes, ok);

        /* Broadcast from the last rank */
        for (size_t i = 0; i < cnt; i++) win[i] = g_rank == n - 1 ? (float)(i % 13) : -1.f;
        CHECK(kccl_broadcast(win, cnt, KCCL_DTYPE_FLOAT32, n - 1, comm, NULL));
        ok = 1;
        for (size_t i = 0; i < cnt && ok; i++) ok = win[i] == (float)(i % 13);
        fails += !report("broadcast", bytes, ok);

        /* ReduceScatter into a private buffer: block b sums to n * (b + 1) */
        for (int b = 0; b < n; b++)
            for (size_t i = 0; i < cnt; i++) send[(size_t)b * cnt + i] = (float)(b + 1);
        CHECK(kccl_reducescatter(send, out, cnt, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL));
        ok = 1;
        for (size_t i = 0; i < cnt && ok; i++) ok = out[i] == (float)(n * (g_rank + 1));
        fails += !report("reducescatter", bytes, ok);

        /* AllToAll: block for rank d from rank s holds s * 100 + d */
        for (int d = 0; d < n; d++)
            for (size_t i = 0; i < cnt; i++) send[(size_t)d * cnt + i] = (float)(g_rank * 100 + d);
        CHECK(kccl_alltoall(send, win, cnt, KCCL_DTYPE_FLOAT32, comm, NULL));
        ok = 1;
        for (int s = 0; s < n && ok; s++)
            for (size_t i = 0; i < cnt && ok; i++) ok = win[(size_t)s * cnt + i] == (float)(s * 100 + g_rank);
        fails += !report("alltoall", bytes, ok);

        /* Reduce to rank 0 */
        for (size_t i = 0; i < cnt; i++) send[i] = (float)(g_rank + 1);
        CHECK(kccl_reduce(send, win, cnt, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, 0, comm, NULL));
        ok = 1;
        if (g_rank == 0)
            for (size_t i = 0; i < cnt && ok; i++) ok = win[i] == (float)(n * (n + 1) / 2);
        fails += !report("reduce", bytes, ok);

        CHECK(kccl_barrier(comm, NULL));
    }

    if (g_rank == 0)
        printf("\nAllReduce %s\n%12s %10s %10s %10s   %10s %10s %10s\n",
               inplace ? "in place" : "out of place", "bytes",
               "AR us", "AR algbw", "AR busbw", "AG us", "AG algbw", "AG busbw");
    for (size_t bytes = 1024; bytes <= max_bytes; bytes *= 2) {
        const size_t cnt = bytes / sizeof(float);
        double t[2];
        for (int c = 0; c < 2; c++) {
            for (int it = -2; it < iters; it++) {
                /* kccl_barrier releases the ranks within microseconds; MPI's
                 * TCP barrier does not, and the skew would land in t. */
                if (it == 0) { CHECK(kccl_barrier(comm, NULL)); t[c] = now_us(); }
                if (c == 0) CHECK(kccl_allreduce(inplace ? win : send, win, cnt, KCCL_DTYPE_FLOAT32,
                                                 KCCL_REDUCE_SUM, comm, NULL));
                else        CHECK(kccl_allgather(send, win, cnt, KCCL_DTYPE_FLOAT32, comm, NULL));
            }
            t[c] = (now_us() - t[c]) / iters;
            MPI_Allreduce(MPI_IN_PLACE, &t[c], 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        }
        if (g_rank == 0) {
            const double ar = bytes / t[0] / 1e3, ag = bytes * n / t[1] / 1e3;
            printf("%12zu %10.1f %10.2f %10.2f   %10.1f %10.2f %10.2f\n", bytes,
                   t[0], ar, ar * 2.0 * (n - 1) / n, t[1], ag, ag * (n - 1.0) / n);
        }
    }

    if (g_rank == 0) printf("\n%s (%d rank%s)\n", fails ? "FAILED" : "PASSED", n, n > 1 ? "s" : "");
    kccl_mem_deregister(send_mh);
    kccl_comm_destroy(comm);
    kccl_dpu_finalize();
    free(win); free(send); free(out);
    MPI_Finalize();
    return fails != 0;
}
