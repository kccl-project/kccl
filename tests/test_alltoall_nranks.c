/**
 * test_alltoall_nranks.c
 *
 * kccl_alltoall over pthread ranks of the CPU plugin, for 2-5 ranks, with no
 * host barrier between calls:
 *   - on two ranks, a large kccl_reduce followed by a small kccl_alltoall
 *     into the same window, checking both the reduce result at the root and
 *     the alltoall result on every rank;
 *   - back-to-back kccl_alltoall calls with per-call inputs, with small chunks
 *     and with 1 MiB chunks;
 *   - count 0, which must succeed, and a window smaller than nranks * count
 *     or a count whose size overflows, which every rank must reject, each
 *     followed by a regular call;
 *   - a recvbuf outside the registered window.
 * One rank, a different one each call, enters late, and one reads its
 * result late.
 */

#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "kccl/kccl.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define MAX_RANKS    8
#define REDUCE_COUNT ((1 << 20) + 3)
#define A2A_COUNT    7
#define BIG_COUNT    (1 << 18)
#define ITERS        12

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

static void fail(int n, int rank, const char* what, int call) {
    fprintf(stderr, "  [FAIL] nranks=%d rank=%d call=%d: %s\n", n, rank, call, what);
    __atomic_fetch_add(&g_failures, 1, __ATOMIC_RELAXED);
}

/* Value rank s sends to rank d in call `call`. */
static float a2a_val(int s, int d, int call, size_t i) {
    return (float)(s * 1000 + d * 10 + (call + (int)i) % 7);
}

static void fill_a2a(float* send, int n, int rank, int call, size_t cnt) {
    for (int d = 0; d < n; d++)
        for (size_t i = 0; i < cnt; i++) send[(size_t)d * cnt + i] = a2a_val(rank, d, call, i);
}

static int check_a2a(const float* win, int n, int rank, int call, size_t cnt) {
    for (int s = 0; s < n; s++)
        for (size_t i = 0; i < cnt; i++)
            if (win[(size_t)s * cnt + i] != a2a_val(s, rank, call, i)) return 0;
    return 1;
}

static void* rank_main(void* arg) {
    const int rank = (int)(long)arg;
    const int n = g_nranks;
    const size_t win_count = (size_t)n * BIG_COUNT > REDUCE_COUNT ? (size_t)n * BIG_COUNT
                                                                   : REDUCE_COUNT;

    kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU,
                          .max_buffer_size = 64u << 20 };
    kccl_comm_t comm;
    float* win  = malloc(win_count * sizeof(float));
    float* send = malloc((win_count + (size_t)n) * sizeof(float));
    float* res  = malloc(win_count * sizeof(float));
    if (!win || !send || !res ||
        kccl_comm_create(&comm, n, rank, kccl_plugin_register(), &cfg) != KCCL_SUCCESS ||
        kccl_comm_exchange_peer_info(comm, win, win_count * sizeof(float),
                                     thread_allgather, NULL) != KCCL_SUCCESS) {
        fprintf(stderr, "rank %d: setup failed\n", rank);
        exit(1);
    }

    for (int call = 0; n == 2 && call < ITERS; call++) {
        const int root = call % n;

        for (size_t i = 0; i < REDUCE_COUNT; i++) send[i] = (float)(rank + 1 + (i + call) % 5);
        if (rank == (call + 1) % n) usleep(2000);
        if (kccl_reduce(send, win, REDUCE_COUNT, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                        root, comm, NULL) != KCCL_SUCCESS)
            fail(n, rank, "reduce error", call);
        if (rank == root) {
            usleep(2000);
            memcpy(res, win, REDUCE_COUNT * sizeof(float));
        }

        fill_a2a(send, n, rank, call, A2A_COUNT);
        if (kccl_alltoall(send, win, A2A_COUNT, KCCL_DTYPE_FLOAT32, comm, NULL) != KCCL_SUCCESS)
            fail(n, rank, "alltoall error", call);
        if (!check_a2a(win, n, rank, call, A2A_COUNT)) fail(n, rank, "alltoall after reduce", call);

        if (rank == root)
            for (size_t i = 0; i < REDUCE_COUNT; i++)
                if (res[i] != (float)(n * (n + 1) / 2 + n * (int)((i + call) % 5))) {
                    fail(n, rank, "reduce before alltoall", call);
                    break;
                }
    }

    for (int call = ITERS; call < 5 * ITERS; call++) {
        const size_t cnt = call < 4 * ITERS ? A2A_COUNT : BIG_COUNT;
        fill_a2a(send, n, rank, call, cnt);
        if (rank == call % n) usleep(500);
        if (kccl_alltoall(send, win, cnt, KCCL_DTYPE_FLOAT32, comm, NULL) != KCCL_SUCCESS)
            fail(n, rank, "alltoall error", call);
        if (rank == (call + 1) % n) usleep(500);
        if (!check_a2a(win, n, rank, call, cnt)) fail(n, rank, "back-to-back alltoall", call);
    }

    const int last = 5 * ITERS;
    if (kccl_alltoall(send, win, 0, KCCL_DTYPE_FLOAT32, comm, NULL) != KCCL_SUCCESS)
        fail(n, rank, "count 0", last);
    if (kccl_alltoall(send, win, win_count / (size_t)n + 1, KCCL_DTYPE_FLOAT32, comm,
                      NULL) != KCCL_ERR_INVALID_ARGUMENT)
        fail(n, rank, "undersized window accepted", last);
    if (kccl_alltoall(send, win, SIZE_MAX / 4 + 1, KCCL_DTYPE_FLOAT32, comm,
                      NULL) != KCCL_ERR_INVALID_ARGUMENT)
        fail(n, rank, "overflowing count accepted", last);
    fill_a2a(send, n, rank, last, A2A_COUNT);
    if (kccl_alltoall(send, win, A2A_COUNT, KCCL_DTYPE_FLOAT32, comm, NULL) != KCCL_SUCCESS ||
        !check_a2a(win, n, rank, last, A2A_COUNT))
        fail(n, rank, "alltoall after count 0 and undersized window", last);
    fill_a2a(send, n, rank, last + 1, A2A_COUNT);
    if (kccl_alltoall(send, res, A2A_COUNT, KCCL_DTYPE_FLOAT32, comm, NULL) != KCCL_SUCCESS ||
        !check_a2a(res, n, rank, last + 1, A2A_COUNT))
        fail(n, rank, "alltoall into a recvbuf outside the window", last + 1);
    pthread_barrier_wait(&g_bar);

    kccl_comm_destroy(comm);
    free(win);
    free(send);
    free(res);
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
    printf(g_failures ? "  SOME TESTS FAILED\n" : "  All alltoall rank-count tests PASSED\n");
    return g_failures != 0;
}
