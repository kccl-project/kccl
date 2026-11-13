/**
 * test_alltoall_trace.c
 *
 * kccl_alltoall over 2-5 pthread ranks of the K-DPU plugin in CPU-fallback
 * mode (TRACE_DPU), whose posted signals let large chunks go pairwise, or of
 * the CPU plugin, which has no posted signals.  The plugin is wrapped so that
 * each rank also checks the order of its calls:
 *   - with posted signals, every put is followed by signal_post() and
 *     flushed before returning; without, by signal();
 *   - with posted signals and chunks of at least KCCL_ALLTOALL_PAIRWISE_MIN
 *     bytes (1 MiB if unset, 0 never) on three or more ranks, each put after
 *     the first waits for the previous step's data, otherwise none does;
 *   - count 0 and a window smaller than nranks * count issue nothing.
 */

#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "kccl/kccl.h"
#ifdef TRACE_DPU
#include "kccl_plugin_dpu_ext.h"
#endif
#include "kccl_trace_plugin.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define MAX_RANKS 8
#define BIG_COUNT (1 << 18)
#define ITERS     3

static const size_t g_counts[] = { 7, BIG_COUNT - 1, BIG_COUNT, 2 * BIG_COUNT + 3 };
#define NCOUNTS (sizeof(g_counts) / sizeof(g_counts[0]))
#define WIN_COUNT (MAX_RANKS * (2 * BIG_COUNT + 3))

static int g_nranks;
static long long g_pairwise_min;
static kccl_plugin_ops_t* g_ops;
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

static void fail(int rank, const char* what, size_t cnt, const char* log) {
    fprintf(stderr, "  [FAIL] nranks=%d rank=%d count=%zu: %s (calls: %s)\n",
            g_nranks, rank, cnt, what, log);
    __atomic_fetch_add(&g_failures, 1, __ATOMIC_RELAXED);
}

static float a2a_val(int s, int d, int call, size_t i) {
    return (float)(s * 1000 + d * 10 + (call + (int)i) % 7);
}

static int count_of(const char* s, char c) {
    int k = 0;
    for (; *s; s++) k += *s == c;
    return k;
}

/* Waits issued between the first and the last put. */
static int waits_between_puts(const char* log) {
    const char* first = strchr(log, 'P');
    const char* last = strrchr(log, 'P');
    int k = 0;
    for (const char* q = first; q && q < last; q++) k += *q == 'W';
    return k;
}

static void check_order(int rank, size_t cnt, const char* log) {
    const int n = g_nranks;
    const size_t bytes = cnt * sizeof(float);
    const int posted = kccl_trace_has_ext();
    const int pairwise = posted && n > 2 && g_pairwise_min > 0 &&
                         bytes >= (size_t)g_pairwise_min;
    const char* first = strchr(log, 'P');
    const int sigs = first ? count_of(first, 'S') : 0;
    if (count_of(log, 'P') != n - 1 || count_of(log, 'p') != (posted ? n - 1 : 0) ||
        count_of(log, 'F') != (posted ? n - 1 : 0) || sigs != (posted ? 0 : n - 1))
        fail(rank, "wrong signal kind or flush", cnt, log);
    if (waits_between_puts(log) != (pairwise ? n - 2 : 0))
        fail(rank, pairwise ? "not pairwise" : "pairwise", cnt, log);
}

static void* rank_main(void* arg) {
    const int rank = (int)(long)arg;
    const int n = g_nranks;
    const size_t win_bytes = WIN_COUNT * sizeof(float);
    float* win  = malloc(win_bytes);
    float* send = malloc(win_bytes);
#ifdef TRACE_DPU
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_KDPU, .max_buffer_size = win_bytes };
#else
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU, .max_buffer_size = win_bytes };
#endif
    kccl_comm_t comm;
    if (!win || !send ||
        kccl_comm_create(&comm, n, rank, g_ops, &cfg) != KCCL_SUCCESS ||
#ifdef TRACE_DPU
        kccl_dpu_bootstrap(comm, win, win_bytes, thread_allgather, NULL) != KCCL_SUCCESS) {
#else
        kccl_comm_exchange_peer_info(comm, win, win_bytes, thread_allgather,
                                     NULL) != KCCL_SUCCESS) {
#endif
        fprintf(stderr, "rank %d: setup failed\n", rank);
        exit(1);
    }

    int call = 0;
    for (int it = 0; it < ITERS; it++) {
        for (size_t c = 0; c < NCOUNTS; c++, call++) {
            const size_t cnt = g_counts[c];
            for (int d = 0; d < n; d++)
                for (size_t i = 0; i < cnt; i++)
                    send[(size_t)d * cnt + i] = a2a_val(rank, d, call, i);
            if (rank == call % n) usleep(500);
            kccl_trace_reset();
            if (kccl_alltoall(send, win, cnt, KCCL_DTYPE_FLOAT32, comm, NULL) != KCCL_SUCCESS)
                fail(rank, "alltoall error", cnt, kccl_trace_log());
            check_order(rank, cnt, kccl_trace_log());
            if (rank == (call + 1) % n) usleep(500);
            for (int s = 0; s < n; s++)
                for (size_t i = 0; i < cnt; i++)
                    if (win[(size_t)s * cnt + i] != a2a_val(s, rank, call, i)) {
                        fail(rank, "wrong data", cnt, "");
                        s = n;
                        break;
                    }
        }
    }

    kccl_trace_reset();
    if (kccl_alltoall(send, win, 0, KCCL_DTYPE_FLOAT32, comm, NULL) != KCCL_SUCCESS ||
        kccl_trace_log()[0])
        fail(rank, "count 0 not skipped", 0, kccl_trace_log());
    kccl_trace_reset();
    if (kccl_alltoall(send, win, WIN_COUNT / (size_t)n + 1, KCCL_DTYPE_FLOAT32, comm,
                      NULL) != KCCL_ERR_INVALID_ARGUMENT || kccl_trace_log()[0])
        fail(rank, "undersized window not rejected up front", WIN_COUNT / (size_t)n + 1,
             kccl_trace_log());
    pthread_barrier_wait(&g_bar);

    kccl_comm_destroy(comm);
    free(win);
    free(send);
    return NULL;
}

int main(void) {
    const char* e = getenv("KCCL_ALLTOALL_PAIRWISE_MIN");
    g_pairwise_min = e && *e && atoll(e) >= 0 ? atoll(e) : 1 << 20;
    g_ops = kccl_trace_wrap(kccl_plugin_register());
    for (g_nranks = 2; g_nranks <= 5; g_nranks++) {
        pthread_t t[MAX_RANKS];
        pthread_barrier_init(&g_bar, NULL, (unsigned)g_nranks);
        for (long r = 0; r < g_nranks; r++) pthread_create(&t[r], NULL, rank_main, (void*)r);
        for (int r = 0; r < g_nranks; r++) pthread_join(t[r], NULL);
        pthread_barrier_destroy(&g_bar);
        printf("  nranks=%d done\n", g_nranks);
    }
    printf(g_failures ? "  SOME TESTS FAILED\n" : "  All traced alltoall tests PASSED\n");
    return g_failures != 0;
}
