/**
 * test_avg_nranks.c
 *
 * KCCL_REDUCE_AVG over pthread ranks of the CPU plugin, for 2-5 ranks and
 * FLOAT32/FLOAT64: kccl_allreduce, kccl_reduce with every rank as root, and
 * kccl_reducescatter (also into the window chunk) must all return the mean,
 * and INT32 the sum.  The large count is above the size where the host scales
 * on its thread pool.
 */

#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kccl/kccl.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define MAX_RANKS 8
#define NCOUNTS   2
static const size_t g_counts[NCOUNTS] = { 4099, 70001 };
#define MAX_COUNT 70001

static int g_nranks;
static pthread_barrier_t g_bar;
static char g_slot[MAX_RANKS][64];
static int g_failures;

static kccl_result_t thread_allgather(void* ctx, const void* local, void* all,
                                      size_t elem_size, int nranks, int rank) {
    (void)ctx;
    memcpy(g_slot[rank], local, elem_size);
    pthread_barrier_wait(&g_bar);
    for (int i = 0; i < nranks; i++)
        memcpy((char*)all + (size_t)i * elem_size, g_slot[i], elem_size);
    pthread_barrier_wait(&g_bar);
    return KCCL_SUCCESS;
}

static double get(const void* p, kccl_dtype_t dt, size_t i) {
    return dt == KCCL_DTYPE_FLOAT32 ? ((const float*)p)[i] : ((const double*)p)[i];
}

static void set(void* p, kccl_dtype_t dt, size_t i, double v) {
    if (dt == KCCL_DTYPE_FLOAT32) ((float*)p)[i] = (float)v;
    else ((double*)p)[i] = v;
}

/* Rank r contributes r + 1 + (i % 5) at global element i. */
static double mean_at(int n, size_t i) { return (n + 1) / 2.0 + (double)(i % 5); }

static void check(const char* what, int n, int rank, kccl_dtype_t dt, kccl_result_t r,
                  const void* buf, size_t count, size_t base) {
    size_t bad = count;
    for (size_t i = 0; i < count && r == KCCL_SUCCESS; i++)
        if (!(fabs(get(buf, dt, i) - mean_at(n, base + i)) <= 1e-5)) { bad = i; break; }
    if (r != KCCL_SUCCESS || bad != count) {
        fprintf(stderr, "  [FAIL] %s nranks=%d rank=%d %s: %s at %zu\n", what, n, rank,
                dt == KCCL_DTYPE_FLOAT32 ? "f32" : "f64",
                r != KCCL_SUCCESS ? kccl_result_str(r) : "wrong value", bad);
        __atomic_fetch_add(&g_failures, 1, __ATOMIC_RELAXED);
    }
}

static void* rank_main(void* arg) {
    const int rank = (int)(long)arg;
    const int n = g_nranks;
    const size_t win_bytes = (size_t)n * MAX_COUNT * sizeof(double);

    kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU, .max_buffer_size = win_bytes };
    kccl_comm_t comm;
    void* win  = malloc(win_bytes);
    void* send = malloc(win_bytes);
    void* out  = malloc(MAX_COUNT * sizeof(double));
    if (!win || !send || !out ||
        kccl_comm_create(&comm, n, rank, kccl_plugin_register(), &cfg) != KCCL_SUCCESS ||
        kccl_comm_exchange_peer_info(comm, win, win_bytes, thread_allgather, NULL) != KCCL_SUCCESS) {
        fprintf(stderr, "rank %d: setup failed\n", rank);
        exit(1);
    }

    const kccl_dtype_t dts[2] = { KCCL_DTYPE_FLOAT32, KCCL_DTYPE_FLOAT64 };
    for (int c = 0; c < NCOUNTS; c++)
    for (int d = 0; d < 2; d++) {
        const size_t count = g_counts[c];
        const kccl_dtype_t dt = dts[d];
        kccl_result_t r;

        for (size_t i = 0; i < count; i++) set(send, dt, i, rank + 1 + (double)(i % 5));
        r = kccl_allreduce(send, win, count, dt, KCCL_REDUCE_AVG, comm, NULL);
        check("allreduce", n, rank, dt, r, win, count, 0);
        pthread_barrier_wait(&g_bar);

        for (int root = 0; root < n; root++) {
            r = kccl_reduce(send, win, count, dt, KCCL_REDUCE_AVG, root, comm, NULL);
            if (rank == root) check("reduce", n, rank, dt, r, win, count, 0);
            else if (r != KCCL_SUCCESS) check("reduce", n, rank, dt, r, win, 0, 0);
            pthread_barrier_wait(&g_bar);
        }

        for (size_t i = 0; i < (size_t)n * count; i++) set(send, dt, i, rank + 1 + (double)(i % 5));
        r = kccl_reducescatter(send, out, count, dt, KCCL_REDUCE_AVG, comm, NULL);
        check("reducescatter", n, rank, dt, r, out, count, (size_t)rank * count);
        pthread_barrier_wait(&g_bar);

        void* chunk = (char*)win + (size_t)rank * count * (d ? 8 : 4);
        r = kccl_reducescatter(send, chunk, count, dt, KCCL_REDUCE_AVG, comm, NULL);
        check("reducescatter in window", n, rank, dt, r, chunk, count, (size_t)rank * count);
        pthread_barrier_wait(&g_bar);
    }

    /* Integer AVG returns the sum. */
    int32_t* is = send;
    int32_t* ir = win;
    for (size_t i = 0; i < MAX_COUNT; i++) is[i] = rank + 1 + (int32_t)(i % 5);
    kccl_result_t r = kccl_allreduce(is, ir, MAX_COUNT, KCCL_DTYPE_INT32, KCCL_REDUCE_AVG,
                                     comm, NULL);
    size_t bad = MAX_COUNT;
    for (size_t i = 0; i < MAX_COUNT && r == KCCL_SUCCESS; i++)
        if (ir[i] != n * (n + 1) / 2 + n * (int32_t)(i % 5)) { bad = i; break; }
    if (r != KCCL_SUCCESS || bad != MAX_COUNT) {
        fprintf(stderr, "  [FAIL] int32 avg nranks=%d rank=%d: %s at %zu\n", n, rank,
                r != KCCL_SUCCESS ? kccl_result_str(r) : "wrong value", bad);
        __atomic_fetch_add(&g_failures, 1, __ATOMIC_RELAXED);
    }
    pthread_barrier_wait(&g_bar);

    kccl_comm_destroy(comm);
    free(win);
    free(send);
    free(out);
    return NULL;
}

int main(void) {
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU };
    kccl_init(&cfg);
    for (g_nranks = 2; g_nranks <= 5; g_nranks++) {
        pthread_t t[MAX_RANKS];
        pthread_barrier_init(&g_bar, NULL, (unsigned)g_nranks);
        for (long r = 0; r < g_nranks; r++) pthread_create(&t[r], NULL, rank_main, (void*)r);
        for (int r = 0; r < g_nranks; r++) pthread_join(t[r], NULL);
        pthread_barrier_destroy(&g_bar);
        printf("  nranks=%d done\n", g_nranks);
    }
    kccl_finalize();
    printf(g_failures ? "  SOME TESTS FAILED\n" : "  All AVG tests PASSED\n");
    return g_failures != 0;
}
