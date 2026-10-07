/**
 * test_allreduce_multirank.c
 *
 * L4 kccl_allreduce, kccl_allgather, kccl_barrier correctness test.
 * Uses 2 pthread "ranks" in a single process (shared address space),
 * bootstrapped via kccl_comm_exchange_peer_info with a pthread-barrier
 * all-gather.
 *
 * Expected output:
 *   [PASS] allreduce SUM   N=8
 *   [PASS] allreduce SUM   N=1048576
 *   [PASS] allreduce MAX   N=256
 *   [PASS] allreduce AVG   N=1024
 *   [PASS] allgather       N=512
 *   [PASS] barrier
 *   All multi-rank L4 tests PASSED
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <assert.h>

#include "kccl/kccl.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

/* ── Bootstrap helpers for intra-process exchange ─────────────────────── */

#define NRANKS 2

typedef struct {
    pthread_barrier_t bar;
    /* Exchange slot: each rank writes its data before the barrier,
       reads peer's after. */
    void*   exchange_ptr[NRANKS];
    size_t  exchange_size[NRANKS];
    kccl_semaphore_t exchange_sem[NRANKS];
} shared_t;

/* kccl_bootstrap_allgather_fn implementation for intra-process.
 * user_ctx = shared_t* */
static kccl_result_t pthread_allgather(
    void* user_ctx,
    const void* local_data,
    void*       all_data,
    size_t      elem_size,
    int         nranks,
    int         rank)
{
    shared_t* sh = (shared_t*)user_ctx;

    /* Phase 1: write our data into the shared slot */
    memcpy(sh->exchange_ptr[rank],    /* repurposed field for allgather payload */
           local_data, elem_size);

    /* Barrier: wait for all ranks to write */
    pthread_barrier_wait(&sh->bar);

    /* Phase 2: read everyone's data */
    for (int i = 0; i < nranks; i++)
        memcpy((char*)all_data + (size_t)i * elem_size,
               sh->exchange_ptr[i], elem_size);

    pthread_barrier_wait(&sh->bar);   /* ensure reads complete before next write */
    return KCCL_SUCCESS;
}

/* ── Per-rank context ─────────────────────────────────────────────────── */

typedef struct {
    int      rank;
    shared_t *sh;

    /* Results */
    int results[8];
    int nresults;
} rank_ctx_t;

#define FAIL(msg) do { printf("  [FAIL] %s (rank %d)\n", msg, ctx->rank); \
                       ctx->results[ctx->nresults++] = 0; return; } while(0)
#define PASS(msg) do { printf("  [PASS] %s\n", msg); \
                       ctx->results[ctx->nresults++] = 1; } while(0)
#define CHECK_R(expr) do { kccl_result_t _r = (expr); \
    if (_r != KCCL_SUCCESS) { \
        fprintf(stderr, "  kccl error %d at %s:%d\n", _r, __FILE__, __LINE__); \
        ctx->results[ctx->nresults++] = 0; return; } } while(0)

/* ── Setup: create comm + bootstrap ──────────────────────────────────────
 * Returns allocated recvbuf (caller frees) and initialised comm.          */
static float* setup_comm(rank_ctx_t* ctx, kccl_comm_t* comm_out,
                          int nelem, kccl_plugin_ops_t* ops)
{
    const int rank = ctx->rank;
    shared_t* sh   = ctx->sh;

    kccl_config_t cfg = {
        .device_type        = KCCL_DEVICE_CPU,
        .device_id          = 0,
        .preferred_transport= KCCL_TRANSPORT_INTRA_NODE,
        .max_buffer_size    = 64 * 1024 * 1024,
    };

    kccl_comm_t comm;
    kccl_result_t r = kccl_comm_create(&comm, NRANKS, rank, ops, &cfg);
    if (r != KCCL_SUCCESS) { fprintf(stderr,"comm_create failed\n"); return NULL; }

    /* Allocate recvbuf */
    float* recvbuf = malloc((size_t)nelem * sizeof(float));
    if (!recvbuf) { kccl_comm_destroy(comm); return NULL; }

    /* Use exchange_ptr[] to carry the allgather payload.
     * Repurpose as a generic byte array: write elem-sized data there. */

    /* We need a temporary buffer large enough for the allgather payload.
     * For buf_info (ptr + size) and semaphore: use stack locals staged via exchange_ptr. */
    static __thread char exchange_buf[sizeof(void*) + sizeof(size_t) +
                                      sizeof(kccl_semaphore_t) + 16];

    /* Re-point exchange_ptr[rank] to per-rank stack space.
     * (This works for intra-process: all threads see the same shared_t) */
    sh->exchange_ptr[rank] = exchange_buf;

    /* exchange_peer_info calls allgather_fn twice (buf + sem).
     * Our pthread_allgather copies data via exchange_ptr[rank].
     * Each call to allgather_fn requires exchange_ptr[rank] to hold
     * the caller's local_data (elem_size bytes). pthread_allgather
     * copies local_data INTO exchange_ptr[rank] (memcpy to sh->exchange_ptr[rank]),
     * so exchange_ptr[rank] must be writable and big enough. */

    /* Barrier: all ranks have created comms and set exchange_ptr */
    pthread_barrier_wait(&sh->bar);

    r = kccl_comm_exchange_peer_info(comm, recvbuf, (size_t)nelem * sizeof(float),
                                     pthread_allgather, sh);
    if (r != KCCL_SUCCESS) {
        fprintf(stderr, "exchange_peer_info failed: %d\n", r);
        free(recvbuf); kccl_comm_destroy(comm); return NULL;
    }

    *comm_out = comm;
    return recvbuf;
}

/* ── Individual tests ─────────────────────────────────────────────────── */

static void test_allreduce_sum_small(rank_ctx_t* ctx,
                                      kccl_plugin_ops_t* ops)
{
    const int nelem = 8;
    kccl_comm_t comm;
    float* recvbuf = setup_comm(ctx, &comm, nelem, ops);
    if (!recvbuf) { FAIL("allreduce SUM N=8 (setup)"); return; }

    float sendbuf[8];
    for (int i = 0; i < nelem; i++) sendbuf[i] = (float)(ctx->rank + 1);
    memcpy(recvbuf, sendbuf, nelem * sizeof(float));

    pthread_barrier_wait(&ctx->sh->bar);   /* all ranks ready */

    CHECK_R(kccl_allreduce(sendbuf, recvbuf, nelem,
                           KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                           comm, NULL));

    pthread_barrier_wait(&ctx->sh->bar);   /* verify after both done */

    for (int i = 0; i < nelem; i++) {
        if (fabsf(recvbuf[i] - 3.0f) > 1e-3f) {
            fprintf(stderr, "  rank%d recvbuf[%d]=%f expected 3.0\n",
                    ctx->rank, i, recvbuf[i]);
            free(recvbuf); kccl_comm_destroy(comm);
            FAIL("allreduce SUM N=8"); return;
        }
    }

    free(recvbuf); kccl_comm_destroy(comm);
    if (ctx->rank == 0) PASS("allreduce SUM   N=8");
    else ctx->results[ctx->nresults++] = 1;
}

static void test_allreduce_sum_large(rank_ctx_t* ctx,
                                      kccl_plugin_ops_t* ops)
{
    const int nelem = 1024 * 1024;   /* 1M floats = 4 MB */
    kccl_comm_t comm;
    float* recvbuf = setup_comm(ctx, &comm, nelem, ops);
    if (!recvbuf) { FAIL("allreduce SUM N=1M (setup)"); return; }

    float* sendbuf = malloc((size_t)nelem * sizeof(float));
    if (!sendbuf) { free(recvbuf); kccl_comm_destroy(comm);
                    FAIL("allreduce SUM N=1M (malloc)"); return; }

    float val = (float)(ctx->rank + 1);
    for (int i = 0; i < nelem; i++) sendbuf[i] = val;
    memcpy(recvbuf, sendbuf, (size_t)nelem * sizeof(float));

    pthread_barrier_wait(&ctx->sh->bar);

    CHECK_R(kccl_allreduce(sendbuf, recvbuf, nelem,
                           KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                           comm, NULL));

    pthread_barrier_wait(&ctx->sh->bar);

    int ok = 1;
    for (int i = 0; i < nelem; i++) {
        if (fabsf(recvbuf[i] - 3.0f) > 1e-3f) { ok = 0; break; }
    }

    free(sendbuf); free(recvbuf); kccl_comm_destroy(comm);

    if (!ok) { FAIL("allreduce SUM N=1M"); return; }
    if (ctx->rank == 0) PASS("allreduce SUM   N=1048576");
    else ctx->results[ctx->nresults++] = 1;
}

static void test_allreduce_max(rank_ctx_t* ctx,
                                kccl_plugin_ops_t* ops)
{
    const int nelem = 256;
    kccl_comm_t comm;
    float* recvbuf = setup_comm(ctx, &comm, nelem, ops);
    if (!recvbuf) { FAIL("allreduce MAX (setup)"); return; }

    float sendbuf[256];
    /* rank0 = 5.0, rank1 = 3.0 → max = 5.0 */
    float val = ctx->rank == 0 ? 5.0f : 3.0f;
    for (int i = 0; i < nelem; i++) sendbuf[i] = val;
    memcpy(recvbuf, sendbuf, nelem * sizeof(float));

    pthread_barrier_wait(&ctx->sh->bar);

    CHECK_R(kccl_allreduce(sendbuf, recvbuf, nelem,
                           KCCL_DTYPE_FLOAT32, KCCL_REDUCE_MAX,
                           comm, NULL));

    pthread_barrier_wait(&ctx->sh->bar);

    int ok = 1;
    for (int i = 0; i < nelem; i++) {
        if (fabsf(recvbuf[i] - 5.0f) > 1e-3f) { ok = 0; break; }
    }

    free(recvbuf); kccl_comm_destroy(comm);

    if (!ok) { FAIL("allreduce MAX N=256"); return; }
    if (ctx->rank == 0) PASS("allreduce MAX   N=256");
    else ctx->results[ctx->nresults++] = 1;
}

static void test_allreduce_avg(rank_ctx_t* ctx,
                                kccl_plugin_ops_t* ops)
{
    const int nelem = 1024;
    kccl_comm_t comm;
    float* recvbuf = setup_comm(ctx, &comm, nelem, ops);
    if (!recvbuf) { FAIL("allreduce AVG (setup)"); return; }

    float* sendbuf = malloc((size_t)nelem * sizeof(float));
    /* rank0=2.0, rank1=4.0 → avg = 3.0 */
    float val = ctx->rank == 0 ? 2.0f : 4.0f;
    for (int i = 0; i < nelem; i++) sendbuf[i] = val;
    memcpy(recvbuf, sendbuf, (size_t)nelem * sizeof(float));

    pthread_barrier_wait(&ctx->sh->bar);

    CHECK_R(kccl_allreduce(sendbuf, recvbuf, nelem,
                           KCCL_DTYPE_FLOAT32, KCCL_REDUCE_AVG,
                           comm, NULL));

    pthread_barrier_wait(&ctx->sh->bar);

    int ok = 1;
    for (int i = 0; i < nelem; i++) {
        if (fabsf(recvbuf[i] - 3.0f) > 1e-3f) { ok = 0; break; }
    }

    free(sendbuf); free(recvbuf); kccl_comm_destroy(comm);

    if (!ok) { FAIL("allreduce AVG N=1024"); return; }
    if (ctx->rank == 0) PASS("allreduce AVG   N=1024");
    else ctx->results[ctx->nresults++] = 1;
}

static void test_allgather(rank_ctx_t* ctx,
                            kccl_plugin_ops_t* ops)
{
    const int per_rank = 512;
    const int nelem    = per_rank * NRANKS;
    kccl_comm_t comm;
    float* recvbuf = setup_comm(ctx, &comm, nelem, ops);
    if (!recvbuf) { FAIL("allgather (setup)"); return; }

    float* sendbuf = malloc((size_t)per_rank * sizeof(float));
    float val = (float)(ctx->rank + 1);
    for (int i = 0; i < per_rank; i++) sendbuf[i] = val;
    memset(recvbuf, 0, (size_t)nelem * sizeof(float));

    pthread_barrier_wait(&ctx->sh->bar);

    CHECK_R(kccl_allgather(sendbuf, recvbuf, per_rank,
                           KCCL_DTYPE_FLOAT32, comm, NULL));

    pthread_barrier_wait(&ctx->sh->bar);

    int ok = 1;
    /* recvbuf[0..511] = 1.0 (rank0), recvbuf[512..1023] = 2.0 (rank1) */
    for (int r = 0; r < NRANKS && ok; r++) {
        float expected = (float)(r + 1);
        for (int i = 0; i < per_rank && ok; i++) {
            if (fabsf(recvbuf[r * per_rank + i] - expected) > 1e-3f) ok = 0;
        }
    }

    free(sendbuf); free(recvbuf); kccl_comm_destroy(comm);

    if (!ok) { FAIL("allgather N=512"); return; }
    if (ctx->rank == 0) PASS("allgather       N=512");
    else ctx->results[ctx->nresults++] = 1;
}

static void test_barrier(rank_ctx_t* ctx, kccl_plugin_ops_t* ops)
{
    const int nelem = 4;
    kccl_comm_t comm;
    float* recvbuf = setup_comm(ctx, &comm, nelem, ops);
    if (!recvbuf) { FAIL("barrier (setup)"); return; }

    pthread_barrier_wait(&ctx->sh->bar);

    CHECK_R(kccl_barrier(comm, NULL));

    free(recvbuf); kccl_comm_destroy(comm);

    if (ctx->rank == 0) PASS("barrier");
    else ctx->results[ctx->nresults++] = 1;
}

/* ── Thread entry point ────────────────────────────────────────────────── */

static void* rank_thread(void* arg)
{
    rank_ctx_t* ctx = (rank_ctx_t*)arg;
    kccl_plugin_ops_t* ops = kccl_plugin_register();

    test_allreduce_sum_small(ctx, ops);
    test_allreduce_sum_large(ctx, ops);
    test_allreduce_max(ctx, ops);
    test_allreduce_avg(ctx, ops);
    test_allgather(ctx, ops);
    test_barrier(ctx, ops);

    return NULL;
}

/* ── main ──────────────────────────────────────────────────────────────── */

int main(void)
{
    printf("\n=== KCCL Multi-Rank L4 Collective Tests (CPU, nranks=%d) ===\n\n",
           NRANKS);

    kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU };
    kccl_init(&cfg);

    /* Number of barriers in setup_comm per test:
     *   1 (after comm_create)
     *   + 2 * 2 (two allgather rounds inside exchange_peer_info)
     *   + 1 (after setup, before collective)
     *   + 1 (after collective, before verify)
     *   = 7 barriers per test
     * We use a single shared barrier reset each time setup_comm is called. */
    const int BARRIERS_PER_TEST = 7;
    const int NTESTS = 6;

    shared_t sh;
    pthread_barrier_init(&sh.bar, NULL,
                         NRANKS * BARRIERS_PER_TEST * NTESTS / (BARRIERS_PER_TEST * NTESTS));

    /* Re-initialise barrier to just NRANKS for simplicity — we call
     * pthread_barrier_wait exactly once at each sync point in both threads. */
    pthread_barrier_destroy(&sh.bar);
    pthread_barrier_init(&sh.bar, NULL, NRANKS);

    rank_ctx_t ctx[NRANKS];
    for (int r = 0; r < NRANKS; r++) {
        ctx[r].rank    = r;
        ctx[r].sh      = &sh;
        ctx[r].nresults= 0;
    }

    pthread_t threads[NRANKS];
    for (int r = 0; r < NRANKS; r++)
        pthread_create(&threads[r], NULL, rank_thread, &ctx[r]);
    for (int r = 0; r < NRANKS; r++)
        pthread_join(threads[r], NULL);

    pthread_barrier_destroy(&sh.bar);
    kccl_finalize();

    /* Aggregate results */
    int total = 0, passed = 0;
    for (int r = 0; r < NRANKS; r++) {
        for (int i = 0; i < ctx[r].nresults; i++) {
            total++;
            if (ctx[r].results[i]) passed++;
        }
    }

    printf("\n  Results: %d / %d passed\n", passed, total);

    if (passed == total) {
        printf("  All multi-rank L4 tests PASSED\n\n");
        return 0;
    } else {
        printf("  SOME TESTS FAILED\n\n");
        return 1;
    }
}
