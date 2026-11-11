/**
 * test_reducescatter_nranks.c
 *
 * kccl_reducescatter over pthread ranks of the CPU plugin, for 2-5 ranks:
 * into a private buffer, into the registered window itself, one element into
 * the window (overlapping its own chunk), and in place in the window.  A
 * window smaller than nranks * count, on every rank or on rank 0 only, must
 * be rejected by every rank.
 */

#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kccl/kccl.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define MAX_RANKS 8
#define COUNT     65539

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

static void fail(const char* what, int n, int rank, const char* why) {
    fprintf(stderr, "  [FAIL] %s nranks=%d rank=%d: %s\n", what, n, rank, why);
    __atomic_fetch_add(&g_failures, 1, __ATOMIC_RELAXED);
}

/* Rank r contributes r + 1 + (i % 5) at global element i; the sum over ranks
 * of block `rank` is checked. */
static void fill(float* p, int rank, int n) {
    for (size_t i = 0; i < (size_t)n * COUNT; i++) p[i] = (float)(rank + 1 + i % 5);
}

static void check(const char* what, int n, int rank, kccl_result_t r, const float* out) {
    if (r != KCCL_SUCCESS) { fail(what, n, rank, kccl_result_str(r)); return; }
    for (size_t i = 0; i < COUNT; i++) {
        const size_t g = (size_t)rank * COUNT + i;
        if (out[i] != (float)(n * (n + 1) / 2 + n * (int)(g % 5))) {
            fail(what, n, rank, "wrong value");
            return;
        }
    }
}

static void* rank_main(void* arg) {
    const int rank = (int)(long)arg;
    const int n = g_nranks;
    const size_t win_bytes = ((size_t)n * COUNT + 1) * sizeof(float);

    kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU, .max_buffer_size = win_bytes };
    kccl_comm_t comm, small, mixed;
    float* win  = malloc(win_bytes);
    float* send = malloc(win_bytes);
    float* out  = malloc(COUNT * sizeof(float));
    float* sw   = malloc(COUNT * sizeof(float));
    if (!win || !send || !out || !sw ||
        kccl_comm_create(&comm, n, rank, kccl_plugin_register(), &cfg) != KCCL_SUCCESS ||
        kccl_comm_exchange_peer_info(comm, win, win_bytes, thread_allgather, NULL) != KCCL_SUCCESS ||
        kccl_comm_create(&small, n, rank, kccl_plugin_register(), &cfg) != KCCL_SUCCESS ||
        kccl_comm_exchange_peer_info(small, sw, COUNT * sizeof(float), thread_allgather, NULL)
            != KCCL_SUCCESS ||
        kccl_comm_create(&mixed, n, rank, kccl_plugin_register(), &cfg) != KCCL_SUCCESS ||
        kccl_comm_exchange_peer_info(mixed, rank == 0 ? sw : win,
                                     rank == 0 ? COUNT * sizeof(float) : win_bytes,
                                     thread_allgather, NULL) != KCCL_SUCCESS) {
        fprintf(stderr, "rank %d: setup failed\n", rank);
        exit(1);
    }

    for (int rep = 0; rep < 3; rep++) {
        fill(send, rank, n);
        check("private recvbuf", n, rank,
              kccl_reducescatter(send, out, COUNT, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL),
              out);
        pthread_barrier_wait(&g_bar);

        fill(send, rank, n);
        check("recvbuf is the window", n, rank,
              kccl_reducescatter(send, win, COUNT, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL),
              win);
        pthread_barrier_wait(&g_bar);

        fill(send, rank, n);
        check("recvbuf inside the window", n, rank,
              kccl_reducescatter(send, win + 1, COUNT, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL),
              win + 1);
        pthread_barrier_wait(&g_bar);

        fill(win, rank, n);
        check("in place in the window", n, rank,
              kccl_reducescatter(win, win, COUNT, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL),
              win);
        pthread_barrier_wait(&g_bar);
    }

    fill(send, rank, n);
    if (kccl_reducescatter(send, out, COUNT, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, small, NULL)
            != KCCL_ERR_INVALID_ARGUMENT)
        fail("window too small", n, rank, "not rejected with KCCL_ERR_INVALID_ARGUMENT");
    pthread_barrier_wait(&g_bar);
    if (kccl_reducescatter(send, out, COUNT, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, mixed, NULL)
            != KCCL_ERR_INVALID_ARGUMENT)
        fail("rank 0 window too small", n, rank, "not rejected with KCCL_ERR_INVALID_ARGUMENT");
    pthread_barrier_wait(&g_bar);

    kccl_comm_destroy(mixed);
    kccl_comm_destroy(small);
    kccl_comm_destroy(comm);
    free(win);
    free(send);
    free(out);
    free(sw);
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
    printf(g_failures ? "  SOME TESTS FAILED\n" : "  All reducescatter rank-count tests PASSED\n");
    return g_failures != 0;
}
