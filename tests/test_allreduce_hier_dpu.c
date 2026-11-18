/**
 * test_allreduce_hier_dpu.c
 *
 * kccl_allreduce_hier over pthread ranks of the K-DPU plugin in CPU-fallback
 * mode, whose posted signals take the windowed ring schedule.  One level of
 * 2..5 ranks and two levels (2x2, 3x2, 2x3), with small ring pieces so that
 * chunks span several windows and some pieces are empty, with and without a
 * caller-supplied workbuf, and AVG in FLOAT32 and FLOAT64.  On 2x2, AVG also
 * runs with level 0 as a proxy level, where member 1 passes a one-rank
 * placeholder for level 1.
 */

#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kccl/kccl.h"
#include "kccl_plugin_dpu_ext.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define MAX_RANKS 8
#define MAX_COUNT ((1 << 20) + 3)

typedef struct {
    pthread_barrier_t bar;
    char              slot[MAX_RANKS][64];
} group_t;

static int     g_nranks, g_inner;   /* inner == nranks: one level */
static group_t g_groups[2][MAX_RANKS], g_solo[MAX_RANKS];
static int     g_failures;

static kccl_result_t group_allgather(void* ctx, const void* local, void* all,
                                     size_t elem_size, int nranks, int rank) {
    group_t* g = ctx;
    memcpy(g->slot[rank], local, elem_size);
    pthread_barrier_wait(&g->bar);
    for (int i = 0; i < nranks; i++)
        memcpy((char*)all + (size_t)i * elem_size, g->slot[i], elem_size);
    pthread_barrier_wait(&g->bar);
    return KCCL_SUCCESS;
}

/* AVG divides by the total rank count for both float types. */
static void check_avg(int rank, kccl_comm_t* levels, const unsigned* flags, int nlevels,
                      float* send, float* recv, const char* tag) {
    const int n = g_nranks;
    static const size_t cnts[] = { 4099, 70001 };   /* below, above the host pool */
    for (int k = 0; k < 2; k++)
    for (int d = 0; d < 2; d++) {
        const kccl_dtype_t dt = d ? KCCL_DTYPE_FLOAT64 : KCCL_DTYPE_FLOAT32;
        const size_t cnt = cnts[k];
        for (size_t i = 0; i < cnt; i++) {
            const double v = rank + 1 + (double)(i % 7);
            if (d) ((double*)send)[i] = v; else send[i] = (float)v;
        }
        kccl_result_t r = kccl_allreduce_hier(send, recv, NULL, cnt, dt, KCCL_REDUCE_AVG,
                                              levels, flags, nlevels, NULL);
        size_t bad = cnt;
        for (size_t i = 0; i < cnt && r == KCCL_SUCCESS; i++) {
            const double got = d ? ((double*)recv)[i] : recv[i];
            if (!(fabs(got - ((n + 1) / 2.0 + (double)(i % 7))) <= 1e-5)) { bad = i; break; }
        }
        if (r != KCCL_SUCCESS || bad != cnt) {
            fprintf(stderr, "FAIL %dx%d rank %d avg%s %s count %zu: %s at %zu\n", g_inner,
                    n / g_inner, rank, tag, d ? "f64" : "f32", cnt, kccl_result_str(r), bad);
            __atomic_add_fetch(&g_failures, 1, __ATOMIC_RELAXED);
        }
    }
}

static void* rank_main(void* arg) {
    const int rank = (int)(long)arg;
    const int n = g_nranks, inner = g_inner, outer = n / inner;
    static const size_t counts[] = { 7, 4099, 65539, MAX_COUNT };
    const size_t bytes = MAX_COUNT * sizeof(float);

    float* recv = malloc(bytes);
    float* send = malloc(bytes);
    float* work = malloc(bytes);
    if (!recv || !send || !work) exit(1);

    /* Level 0: consecutive groups of `inner` ranks; level 1: across them. */
    const int sizes[2] = { inner, outer };
    const int ranks[2] = { rank % inner, rank / inner };
    group_t*  grps[2]  = { &g_groups[0][rank / inner], &g_groups[1][rank % inner] };
    kccl_comm_t levels[2];
    int nlevels = 0;
    for (int l = 0; l < 2; l++) {
        if (sizes[l] < 2) continue;
        kccl_config_t cfg = { .device_type = KCCL_DEVICE_KDPU,
                              .max_buffer_size = bytes };
        if (kccl_comm_create(&levels[nlevels], sizes[l], ranks[l],
                             kccl_plugin_register(), &cfg) != KCCL_SUCCESS ||
            kccl_dpu_bootstrap(levels[nlevels], recv, bytes, group_allgather,
                               grps[l]) != KCCL_SUCCESS) {
            fprintf(stderr, "rank %d: setup failed\n", rank);
            exit(1);
        }
        nlevels++;
    }

    for (int wb = 0; wb < 2; wb++) {
        for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
            const size_t cnt = counts[c];
            for (size_t i = 0; i < cnt; i++) send[i] = (float)(rank + 1 + i % 7);
            memset(recv, 0, cnt * sizeof(float));
            kccl_result_t r = kccl_allreduce_hier(send, recv, wb ? work : NULL, cnt,
                                                  KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                                                  levels, NULL, nlevels, NULL);
            size_t bad = cnt;
            for (size_t i = 0; i < cnt && r == KCCL_SUCCESS; i++)
                if (recv[i] != (float)(n * (n + 1) / 2 + n * (int)(i % 7))) { bad = i; break; }
            if (r != KCCL_SUCCESS || bad != cnt) {
                fprintf(stderr, "FAIL %dx%d rank %d count %zu workbuf %d: %s at %zu\n",
                        inner, outer, rank, cnt, wb, kccl_result_str(r), bad);
                __atomic_add_fetch(&g_failures, 1, __ATOMIC_RELAXED);
            }
        }
    }

    check_avg(rank, levels, NULL, nlevels, send, recv, "");

    if (inner == 2 && outer == 2) {
        static const unsigned flags[2] = { KCCL_HIER_LEVEL_PROXY, KCCL_HIER_LEVEL_RS_AG };
        kccl_comm_t pl[2] = { levels[0], levels[1] }, solo = NULL;
        if (ranks[0] == 1) {
            kccl_config_t cfg = { .device_type = KCCL_DEVICE_KDPU, .max_buffer_size = bytes };
            if (kccl_comm_create(&solo, 1, 0, kccl_plugin_register(), &cfg) != KCCL_SUCCESS ||
                kccl_dpu_bootstrap(solo, recv, bytes, group_allgather,
                                   &g_solo[rank]) != KCCL_SUCCESS) {
                fprintf(stderr, "rank %d: setup failed\n", rank);
                exit(1);
            }
            pl[1] = solo;
        }
        check_avg(rank, pl, flags, 2, send, recv, " proxy");
        if (solo) kccl_comm_destroy(solo);
    }

    for (int l = 0; l < nlevels; l++) kccl_comm_destroy(levels[l]);
    free(recv); free(send); free(work);
    return NULL;
}

static void run(int inner, int outer) {
    g_inner = inner;
    g_nranks = inner * outer;
    for (int g = 0; g < outer; g++) pthread_barrier_init(&g_groups[0][g].bar, NULL, inner);
    for (int g = 0; g < inner; g++) pthread_barrier_init(&g_groups[1][g].bar, NULL, outer);
    for (int r = 0; r < g_nranks; r++) pthread_barrier_init(&g_solo[r].bar, NULL, 1);
    pthread_t t[MAX_RANKS];
    for (int r = 0; r < g_nranks; r++) pthread_create(&t[r], NULL, rank_main, (void*)(long)r);
    for (int r = 0; r < g_nranks; r++) pthread_join(t[r], NULL);
    for (int g = 0; g < outer; g++) pthread_barrier_destroy(&g_groups[0][g].bar);
    for (int g = 0; g < inner; g++) pthread_barrier_destroy(&g_groups[1][g].bar);
    for (int r = 0; r < g_nranks; r++) pthread_barrier_destroy(&g_solo[r].bar);
    printf("%dx%d: %s\n", inner, outer, g_failures ? "FAILED" : "ok");
}

int main(void) {
    setenv("KCCL_RING_PIECE_BYTES", "65536", 1);
    setenv("KCCL_RING_WINDOW", "3", 1);
    for (int n = 2; n <= 5; n++) run(n, 1);
    run(2, 2);
    run(3, 2);
    run(2, 3);
    printf("%s\n", g_failures ? "FAILED" : "PASSED");
    return g_failures != 0;
}
