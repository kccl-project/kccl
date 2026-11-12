/**
 * test_reduce_nranks.c
 *
 * kccl_reduce over pthread ranks of the CPU plugin, for 2-5 ranks, every
 * rank as root in turn, in-place and out-of-place at the root, at counts
 * that are not multiples of anything.  One rank, a different one each call,
 * enters late.  The last pass runs calls back to back with no host barrier
 * in between.
 */

#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "kccl/kccl.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define MAX_RANKS 8
#define MAX_COUNT ((1 << 20) + 3)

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

static void* rank_main(void* arg) {
    const int rank = (int)(long)arg;
    const int n = g_nranks;
    static const size_t counts[] = { 7, 4099, 65539, MAX_COUNT };

    kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU,
                          .max_buffer_size = 64u << 20 };
    kccl_comm_t comm;
    float* recv = malloc(MAX_COUNT * sizeof(float));
    float* send = malloc(MAX_COUNT * sizeof(float));
    if (!recv || !send ||
        kccl_comm_create(&comm, n, rank, kccl_plugin_register(), &cfg) != KCCL_SUCCESS ||
        kccl_comm_exchange_peer_info(comm, recv, MAX_COUNT * sizeof(float),
                                     thread_allgather, NULL) != KCCL_SUCCESS) {
        fprintf(stderr, "rank %d: setup failed\n", rank);
        exit(1);
    }

    int call = 0;
    for (int pass = 0; pass < 3; pass++) {
        const int inplace = pass == 1, synced = pass != 2;
        const kccl_reduce_op_t op = pass == 1 ? KCCL_REDUCE_MAX : KCCL_REDUCE_SUM;
        for (int root = 0; root < n; root++) {
            for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++, call++) {
                const size_t cnt = counts[c];
                float* src = inplace && rank == root ? recv : send;
                for (size_t i = 0; i < cnt; i++) src[i] = (float)(rank + 1 + (i + call) % 5);
                if (synced) pthread_barrier_wait(&g_bar);
                if (rank == call % n) usleep(5000);
                kccl_result_t r = kccl_reduce(src, recv, cnt, KCCL_DTYPE_FLOAT32,
                                              op, root, comm, NULL);
                size_t bad = cnt;
                if (rank == root)
                    for (size_t i = 0; i < cnt && bad == cnt; i++) {
                        const int want = op == KCCL_REDUCE_SUM
                                       ? n * (n + 1) / 2 + n * (int)((i + call) % 5)
                                       : n + (int)((i + call) % 5);
                        if (recv[i] != (float)want) bad = i;
                    }
                if (r != KCCL_SUCCESS || bad != cnt) {
                    fprintf(stderr, "  [FAIL] nranks=%d root=%d %s %s count=%zu: %s\n",
                            n, root, inplace ? "in-place" : "out-of-place",
                            op == KCCL_REDUCE_SUM ? "sum" : "max", cnt,
                            r != KCCL_SUCCESS ? kccl_result_str(r) : "wrong result");
                    __atomic_fetch_add(&g_failures, 1, __ATOMIC_RELAXED);
                }
                if (synced) pthread_barrier_wait(&g_bar);
            }
        }
    }
    pthread_barrier_wait(&g_bar);

    kccl_comm_destroy(comm);
    free(recv);
    free(send);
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
    printf(g_failures ? "  SOME TESTS FAILED\n" : "  All reduce rank-count tests PASSED\n");
    return g_failures != 0;
}
