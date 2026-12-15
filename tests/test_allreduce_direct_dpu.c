/**
 * test_allreduce_direct_dpu.c
 *
 * kccl_allreduce on the K-DPU plugin (CPU fallback, one thread per rank) with
 * a window large enough for the direct-exchange schedule, for 2-5 ranks.
 * Sizes alternate below and above the one-shot ceiling, in place and out of
 * place, with one rank entering late, so consecutive calls of different
 * schedules overlap.
 */

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "kccl/kccl.h"
#include "kccl_plugin_dpu_ext.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define MAX_RANKS 5
#define MAX_COUNT (64u << 10)

static int g_nranks;
static pthread_barrier_t g_bar;
static char g_slot[MAX_RANKS][256];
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

static float val(int rank, int call, size_t i) {
    return (float)((rank * 3 + call + (int)(i % 7)) % 11);
}

static void* rank_main(void* arg) {
    const int rank = (int)(long)arg;
    const int n = g_nranks;
    static const size_t counts[] = { 1, 4099, 7, 65536, 300, 8195, 2, 32771, 1000 };

    size_t bytes = kccl_allreduce_direct_reserve(n);
    if (bytes < MAX_COUNT * sizeof(float)) bytes = MAX_COUNT * sizeof(float);
    /* Rank 0's buffer ceiling is below the reserve: every rank must still
     * judge by the registered windows and pick the same schedule. */
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_KDPU,
                          .max_buffer_size = rank == 0 ? (64u << 10) : bytes };
    kccl_comm_t comm;
    float* win  = aligned_alloc(4096, bytes);
    float* send = malloc(MAX_COUNT * sizeof(float));
    if (!win || !send ||
        kccl_comm_create(&comm, n, rank, kccl_plugin_register(), &cfg) != KCCL_SUCCESS ||
        kccl_dpu_bootstrap(comm, win, bytes, thread_allgather, NULL) != KCCL_SUCCESS) {
        fprintf(stderr, "rank %d: setup failed\n", rank);
        exit(1);
    }

    int call = 0;
    for (int pass = 0; pass < 4; pass++) {
        const int inplace = pass & 1;
        const kccl_reduce_op_t op = pass < 2 ? KCCL_REDUCE_SUM : KCCL_REDUCE_MAX;
        for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++, call++) {
            const size_t cnt = counts[c];
            float* src = inplace ? win : send;
            for (size_t i = 0; i < cnt; i++) src[i] = val(rank, call, i);
            if (rank == call % n) usleep(2000);
            kccl_result_t r = kccl_allreduce(src, win, cnt, KCCL_DTYPE_FLOAT32, op,
                                             comm, NULL);
            /* The source may be reused as soon as the call returns. */
            if (!inplace) memset(send, 0xff, cnt * sizeof(float));
            size_t bad = cnt;
            for (size_t i = 0; i < cnt && bad == cnt; i++) {
                float want = op == KCCL_REDUCE_SUM ? 0.f : val(0, call, i);
                for (int q = 0; q < n; q++) {
                    const float v = val(q, call, i);
                    want = op == KCCL_REDUCE_SUM ? want + v : (v > want ? v : want);
                }
                if (win[i] != want) bad = i;
            }
            if (r != KCCL_SUCCESS || bad != cnt) {
                fprintf(stderr, "  [FAIL] nranks=%d rank=%d %s %s count=%zu: %s\n",
                        n, rank, inplace ? "in-place" : "out-of-place",
                        op == KCCL_REDUCE_SUM ? "sum" : "max", cnt,
                        r != KCCL_SUCCESS ? kccl_result_str(r) : "wrong result");
                __atomic_fetch_add(&g_failures, 1, __ATOMIC_RELAXED);
            }
        }
    }
    pthread_barrier_wait(&g_bar);

    kccl_comm_destroy(comm);
    free(win);
    free(send);
    return NULL;
}

int main(void) {
    for (g_nranks = 2; g_nranks <= MAX_RANKS; g_nranks++) {
        pthread_t t[MAX_RANKS];
        pthread_barrier_init(&g_bar, NULL, (unsigned)g_nranks);
        for (long r = 0; r < g_nranks; r++) pthread_create(&t[r], NULL, rank_main, (void*)r);
        for (int r = 0; r < g_nranks; r++) pthread_join(t[r], NULL);
        pthread_barrier_destroy(&g_bar);
        printf("  nranks=%d done\n", g_nranks);
    }
    printf(g_failures ? "  SOME TESTS FAILED\n" : "  All direct-exchange allreduce tests PASSED\n");
    return g_failures != 0;
}
