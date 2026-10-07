/**
 * myapp.c — KCCL CPU plugin usage example
 *
 * Demonstrates how an application links against the KCCL CPU plugin after a
 * system-wide KCCL install. Two threads (ranks) perform a Ring AllReduce
 * through CPU shared memory.
 *
 *   rank0 input = 1.0,  rank1 input = 2.0
 *   AllReduce(SUM) → recvbuf = 3.0 on every rank
 *
 * Build:
 *   gcc myapp.c \
 *       -I/usr/local/include \
 *       -L/usr/local/lib/kccl -lkccl -lkccl_plugin_cpu \
 *       -Wl,-rpath,/usr/local/lib/kccl \
 *       -lpthread -lm -o myapp
 *
 * Run:
 *   ./myapp
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

#include <kccl/kccl.h>

/* CPU plugin linked directly (no dlopen) */
extern kccl_plugin_ops_t* kccl_plugin_register(void);

/* ── Global shared state ────────────────────────────────────────────────── */
#define NELEM 8

static kccl_plugin_ops_t* g_ops;
static kccl_semaphore_t   g_sem[2];   /* g_sem[r]: receive semaphore of rank r */
static pthread_barrier_t  g_barrier;

typedef struct {
    int      rank;
    float    sendbuf[NELEM];   /* input buffer (never modified) */
    float    recvbuf[NELEM];   /* AllReduce result buffer */
    float*   peer_recvbuf;     /* peer rank's recvbuf (shared within the process) */
    uint64_t wait_count;       /* monotonically increasing wait counter */
    int      ok;               /* result check: 1 = PASS */
} rank_ctx_t;

/* ── 2-rank Ring AllReduce ────────────────────────────────────────────── */
/*
 * Phase 1 – ReduceScatter
 *   rank r: PUT sendbuf[peer_off..] → peer.recvbuf[peer_off..]
 *           signal peer / wait peer's signal
 *           reduce: recvbuf[my_off] += sendbuf[my_off]
 *             (recvbuf[my_off] holds peer.sendbuf[my_off] as PUT by the peer)
 *
 * Phase 2 – AllGather
 *   rank r: PUT recvbuf[my_off..] → peer.recvbuf[my_off..]
 *           signal peer / wait peer's signal
 */
static void ring_allreduce(rank_ctx_t* ctx)
{
    int    rank     = ctx->rank;
    int    peer     = 1 - rank;
    size_t half     = NELEM / 2;
    size_t my_off   = (rank == 0) ? 0    : half;
    size_t my_cnt   = (rank == 0) ? half : NELEM - half;
    size_t peer_off = (rank == 0) ? half : 0;
    size_t peer_cnt = NELEM - my_cnt;

    /* ── Phase 1: ReduceScatter ─────────────────────────────────────── */
    kccl_buffer_t lb1 = { ctx->sendbuf + peer_off, peer_cnt * sizeof(float),
                           KCCL_DTYPE_FLOAT32, peer_cnt, NULL };
    kccl_buffer_t rb1 = { ctx->peer_recvbuf + peer_off, peer_cnt * sizeof(float),
                           KCCL_DTYPE_FLOAT32, peer_cnt, NULL };
    g_ops->put(NULL, peer, &lb1, &rb1, peer_cnt * sizeof(float), NULL);

    ctx->wait_count++;
    g_ops->signal(NULL, peer, g_sem[peer], NULL);
    g_ops->wait(NULL, peer, g_sem[rank], ctx->wait_count, 5000000ULL, NULL);

    /* reduce: recvbuf[my_off] (= peer.sendbuf[my_off]) += own sendbuf[my_off] */
    for (size_t i = 0; i < my_cnt; i++)
        ctx->recvbuf[my_off + i] += ctx->sendbuf[my_off + i];

    /* ── Phase 2: AllGather ─────────────────────────────────────────── */
    kccl_buffer_t lb2 = { ctx->recvbuf + my_off, my_cnt * sizeof(float),
                           KCCL_DTYPE_FLOAT32, my_cnt, NULL };
    kccl_buffer_t rb2 = { ctx->peer_recvbuf + my_off, my_cnt * sizeof(float),
                           KCCL_DTYPE_FLOAT32, my_cnt, NULL };
    g_ops->put(NULL, peer, &lb2, &rb2, my_cnt * sizeof(float), NULL);

    ctx->wait_count++;
    g_ops->signal(NULL, peer, g_sem[peer], NULL);
    g_ops->wait(NULL, peer, g_sem[rank], ctx->wait_count, 5000000ULL, NULL);
}

static void* rank_thread(void* arg)
{
    rank_ctx_t* ctx = (rank_ctx_t*)arg;
    float val = (float)(ctx->rank + 1);   /* rank0=1.0, rank1=2.0 */

    for (int i = 0; i < NELEM; i++) {
        ctx->sendbuf[i] = val;
        ctx->recvbuf[i] = val;   /* the Phase 1 PUT overwrites the peer_off range */
    }

    pthread_barrier_wait(&g_barrier);   /* wait until both ranks are initialized */
    ring_allreduce(ctx);
    pthread_barrier_wait(&g_barrier);   /* wait until both ranks finished the allreduce */

    ctx->ok = 1;
    for (int i = 0; i < NELEM; i++) {
        if (fabsf(ctx->recvbuf[i] - 3.0f) > 1e-3f) { ctx->ok = 0; break; }
    }
    return NULL;
}

int main(void)
{
    printf("=== KCCL CPU Plugin minimal example ===\n");
    printf("  2 ranks, %d floats, Ring AllReduce\n\n", NELEM);

    /* Initialize the plugin */
    g_ops = kccl_plugin_register();
    kccl_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.device_type = KCCL_DEVICE_CPU;
    cfg.device_id   = 0;
    g_ops->init(&cfg);
    g_ops->sem_create(&g_sem[0], NULL);
    g_ops->sem_create(&g_sem[1], NULL);
    pthread_barrier_init(&g_barrier, NULL, 2);

    /* Set up rank contexts (each points at the other's recvbuf) */
    rank_ctx_t ctx[2];
    memset(ctx, 0, sizeof(ctx));
    ctx[0].rank = 0;
    ctx[1].rank = 1;
    ctx[0].peer_recvbuf = ctx[1].recvbuf;
    ctx[1].peer_recvbuf = ctx[0].recvbuf;

    /* Run the threads */
    pthread_t threads[2];
    for (int r = 0; r < 2; r++)
        pthread_create(&threads[r], NULL, rank_thread, &ctx[r]);
    for (int r = 0; r < 2; r++)
        pthread_join(threads[r], NULL);

    /* Print the results */
    printf("  input  : rank0=%.1f, rank1=%.1f\n",
           ctx[0].sendbuf[0], ctx[1].sendbuf[0]);
    printf("  recvbuf: [");
    for (int i = 0; i < NELEM; i++)
        printf("%.1f%s", ctx[0].recvbuf[i], i < NELEM - 1 ? ", " : "");
    printf("]\n");
    printf("  AllReduce(SUM) result: %s\n\n",
           (ctx[0].ok && ctx[1].ok) ? "[PASS]" : "[FAIL]");

    /* Cleanup */
    g_ops->sem_destroy(g_sem[0]);
    g_ops->sem_destroy(g_sem[1]);
    g_ops->finalize();
    pthread_barrier_destroy(&g_barrier);

    return (ctx[0].ok && ctx[1].ok) ? 0 : 1;
}
