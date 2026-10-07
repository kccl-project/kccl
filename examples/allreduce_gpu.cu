/**
 * KCCL GPU AllReduce Benchmark (CUDA)
 * ============================================================
 * 2-GPU intra-node Ring AllReduce using KCCL GPU plugin primitives.
 * Two GPUs in the same process, one pthread each, drive the KCCL
 * primitives (put / signal / wait / reduce) directly.
 *
 * Usage:
 *   ./allreduce_gpu [nelem=1048576] [iters=100] [warmup=20]
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <pthread.h>

#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"

/* GPU plugin direct link (no dlopen needed) */
extern "C" kccl_plugin_ops_t* kccl_plugin_register(void);

/* ── macros ─────────────────────────────────────────────────────────────── */
#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t _e = (x);                                                \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA %s at %s:%d\n",                           \
                    cudaGetErrorString(_e), __FILE__, __LINE__);             \
            exit(1);                                                         \
        }                                                                    \
    } while(0)

/* ── CUDA reduce kernel ─────────────────────────────────────────────────── */
__global__ void reduce_sum_f32(float* __restrict__ dst,
                                const float* __restrict__ src,
                                size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

/* ── timing ─────────────────────────────────────────────────────────────── */
static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* ── global plugin state (shared by both rank threads) ──────────────────── */
static kccl_plugin_ops_t* g_ops  = NULL;
static kccl_semaphore_t   g_sem[2];     /* g_sem[r]: rank r blocks on this */
static pthread_once_t     g_once = PTHREAD_ONCE_INIT;

static void init_plugin(void)
{
    g_ops = kccl_plugin_register();
    if (!g_ops) { fprintf(stderr, "kccl_plugin_register failed\n"); exit(1); }

    kccl_config_t cfg = {};
    cfg.device_type         = KCCL_DEVICE_GPU;
    cfg.device_id           = 0;
    cfg.preferred_transport = KCCL_TRANSPORT_INTRA_NODE;
    cfg.max_buffer_size     = 256 * 1024 * 1024;
    cfg.num_threads         = 1;

    if (g_ops->init(&cfg) != KCCL_SUCCESS) {
        fprintf(stderr, "GPU plugin init failed\n"); exit(1);
    }
    g_ops->sem_create(&g_sem[0], NULL);
    g_ops->sem_create(&g_sem[1], NULL);
}

/* ── per-rank context ─────────────────────────────────────────────────────── */
typedef struct {
    int    rank;
    int    nranks;
    size_t nelem;
    int    iters;
    int    warmup;
    float* d_sendbuf;
    float* d_recvbuf;
    float* d_peer;            /* peer's d_recvbuf (P2P pointer) */
    uint64_t   wait_count;    /* monotonically increasing wait target */
    pthread_barrier_t* barrier;
    double elapsed_us;
} rank_ctx_t;

/* ── 2-rank Ring AllReduce via KCCL GPU plugin primitives ───────────────── */
/*
 * Phase 1 – ReduceScatter  (rank 0 owns [0,half), rank 1 owns [half,n))
 *   rank r: put sendbuf[peer_off..] → peer.recvbuf[peer_off..]
 *             (peer_off = offset of the chunk owned by the peer, i.e. the other half)
 *           signal peer, wait for peer's signal
 *           reduce (own chunk): recvbuf[my_off] += sendbuf[my_off]
 *             (recvbuf[my_off] holds peer.sendbuf[my_off] as put by the peer)
 *
 * Phase 2 – AllGather
 *   rank r: put recvbuf[my_off..] → peer.recvbuf[my_off..] (broadcast the reduced result)
 *           signal peer, wait for peer's signal
 *
 * Notes:
 *   - channel = NULL → GPU plugin uses cudaMemcpyDefault fallback (P2P-aware)
 *   - sem[r] is shared in the same process; CPU atomics propagate across threads
 */
static void ring_allreduce_2rank(rank_ctx_t* ctx)
{
    const int    rank = ctx->rank;
    const int    peer = 1 - rank;
    const size_t n    = ctx->nelem;
    const size_t half = n / 2;

    /* Chunk owned by this rank (the range that receives the final reduced result) */
    const size_t my_off   = (rank == 0) ? 0    : half;
    const size_t my_cnt   = (rank == 0) ? half : n - half;
    /* Chunk owned by the peer (the range sent to the peer during ReduceScatter) */
    const size_t peer_off = (rank == 0) ? half : 0;
    const size_t peer_cnt = n - my_cnt;

    CUDA_CHECK(cudaSetDevice(rank));

    /* ── Phase 1: ReduceScatter ─────────────────────────────────────────── */
    /*
     * Rank r PUTs the part of its own sendbuf that corresponds to the peer's
     * chunk into peer.recvbuf[peer_off].
     * The peer then reduces it with its own sendbuf: peer.recvbuf[peer_off] += peer.sendbuf[peer_off]
     *
     * Example: rank0 (my_off=0, peer_off=half):
     *   sendbuf[half..n) → peer(rank1).recvbuf[half..n)
     *   rank1 reduce: recvbuf[half..n) (= rank0 data) += sendbuf[half..n) (= rank1 data) = 3.0
     */
    kccl_buffer_t lb1 = { ctx->d_sendbuf + peer_off, peer_cnt * sizeof(float),
                          KCCL_DTYPE_FLOAT32, peer_cnt, NULL };
    kccl_buffer_t rb1 = { ctx->d_peer    + peer_off, peer_cnt * sizeof(float),
                          KCCL_DTYPE_FLOAT32, peer_cnt, NULL };
    g_ops->put(NULL, peer, &lb1, &rb1, peer_cnt * sizeof(float), NULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    ctx->wait_count++;
    g_ops->signal(NULL, peer, g_sem[peer], NULL);
    g_ops->wait(NULL, peer, g_sem[rank], ctx->wait_count, 5000000ULL, NULL);

    /* recvbuf[my_off] now holds the peer's sendbuf[my_off] data as PUT by the peer.
     * Add own sendbuf[my_off] → complete reduced result */
    int threads = 256;
    int blocks  = ((int)my_cnt + threads - 1) / threads;
    reduce_sum_f32<<<blocks, threads>>>(ctx->d_recvbuf + my_off,
                                        ctx->d_sendbuf + my_off,
                                        my_cnt);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* ── Phase 2: AllGather ─────────────────────────────────────────────── */
    /* Broadcast the locally reduced chunk (my_off) into peer.recvbuf[my_off] */
    kccl_buffer_t lb2 = { ctx->d_recvbuf + my_off, my_cnt * sizeof(float),
                          KCCL_DTYPE_FLOAT32, my_cnt, NULL };
    kccl_buffer_t rb2 = { ctx->d_peer    + my_off, my_cnt * sizeof(float),
                          KCCL_DTYPE_FLOAT32, my_cnt, NULL };
    g_ops->put(NULL, peer, &lb2, &rb2, my_cnt * sizeof(float), NULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    ctx->wait_count++;
    g_ops->signal(NULL, peer, g_sem[peer], NULL);
    g_ops->wait(NULL, peer, g_sem[rank], ctx->wait_count, 5000000ULL, NULL);
}

/* ── thread function ────────────────────────────────────────────────────── */
static void* rank_thread(void* arg)
{
    rank_ctx_t* ctx = (rank_ctx_t*)arg;
    CUDA_CHECK(cudaSetDevice(ctx->rank));

    /* Init: sendbuf = recvbuf = (rank+1).0f */
    size_t nbytes = ctx->nelem * sizeof(float);
    float* h = (float*)malloc(nbytes);
    for (size_t i = 0; i < ctx->nelem; i++) h[i] = (float)(ctx->rank + 1);
    CUDA_CHECK(cudaMemcpy(ctx->d_sendbuf, h, nbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_recvbuf, h, nbytes, cudaMemcpyHostToDevice));
    free(h);

    pthread_barrier_wait(ctx->barrier);

    /* Warmup — no reinit needed: the Phase 1 PUT overwrites the peer chunk every iteration */
    for (int i = 0; i < ctx->warmup; i++) {
        ring_allreduce_2rank(ctx);
        pthread_barrier_wait(ctx->barrier);
    }
    pthread_barrier_wait(ctx->barrier);

    /* Benchmark — measure only the allreduce time (no reinit, so the last result is preserved) */
    double t0 = now_us();
    for (int i = 0; i < ctx->iters; i++) {
        ring_allreduce_2rank(ctx);
        pthread_barrier_wait(ctx->barrier);
    }
    ctx->elapsed_us = (now_us() - t0) / ctx->iters;

    return NULL;
}

/* ── main ───────────────────────────────────────────────────────────────── */
int main(int argc, char** argv)
{
    size_t nelem  = argc > 1 ? (size_t)atoll(argv[1]) : 1048576;
    int    iters  = argc > 2 ? atoi(argv[2]) : 100;
    int    warmup = argc > 3 ? atoi(argv[3]) : 20;
    const int nranks = 2;

    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) { fprintf(stderr, "Need 2 GPUs (found %d)\n", ndev); return 1; }

    /* Enable P2P */
    int p2p_01 = 0, p2p_10 = 0;
    cudaDeviceCanAccessPeer(&p2p_01, 0, 1);
    cudaDeviceCanAccessPeer(&p2p_10, 1, 0);
    if (p2p_01) { cudaSetDevice(0); cudaDeviceEnablePeerAccess(1, 0); }
    if (p2p_10) { cudaSetDevice(1); cudaDeviceEnablePeerAccess(0, 0); }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    printf("\n╔══════════════════════════════════════════════════════════╗\n");
    printf("║      KCCL GPU AllReduce Benchmark (intra-node NVLink)   ║\n");
    printf("╠══════════════════════════════════════════════════════════╣\n");
    printf("║  GPU: %-51s║\n", prop.name);
    printf("║  P2P: %-51s║\n",
           (p2p_01 && p2p_10) ? "ENABLED (NVLink GPUDirect P2P)" : "DISABLED (PCIe fallback)");
    printf("║  nranks=2  nelem=%-8zu (%.1f MB)  iters=%d  warmup=%d   ║\n",
           nelem, nelem * 4.0 / 1e6, iters, warmup);
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    /* Init plugin once */
    pthread_once(&g_once, init_plugin);

    /* Allocate GPU buffers */
    rank_ctx_t ctx[2];
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, nranks);

    for (int r = 0; r < nranks; r++) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMalloc(&ctx[r].d_sendbuf, nelem * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ctx[r].d_recvbuf, nelem * sizeof(float)));
        ctx[r].rank       = r;
        ctx[r].nranks     = nranks;
        ctx[r].nelem      = nelem;
        ctx[r].iters      = iters;
        ctx[r].warmup     = warmup;
        ctx[r].wait_count = 0;
        ctx[r].barrier    = &barrier;
        ctx[r].elapsed_us = 0.0;
    }

    /* Cross-map peer recvbuf for P2P puts */
    ctx[0].d_peer = ctx[1].d_recvbuf;
    ctx[1].d_peer = ctx[0].d_recvbuf;

    /* Launch per-rank threads */
    pthread_t threads[2];
    for (int r = 0; r < nranks; r++)
        pthread_create(&threads[r], NULL, rank_thread, &ctx[r]);
    for (int r = 0; r < nranks; r++)
        pthread_join(threads[r], NULL);

    /* Verify result on CPU */
    float expected = 1.0f + 2.0f;   /* rank0=1, rank1=2 → sum=3 */
    float* h = (float*)malloc(nelem * sizeof(float));
    cudaSetDevice(0);
    cudaMemcpy(h, ctx[0].d_recvbuf, nelem * sizeof(float), cudaMemcpyDeviceToHost);
    int ok = 1;
    for (size_t i = 0; i < nelem; i++) {
        if (fabsf(h[i] - expected) > 1e-3f) { ok = 0; break; }
    }
    free(h);

    printf("── Correctness ─────────────────────────────────────────────\n");
    printf("  AllReduce (GPU0=1.0 + GPU1=2.0, expected=%.1f): %s\n\n",
           expected, ok ? "[PASS]" : "[FAIL]");

    /* Performance */
    double avg_us  = (ctx[0].elapsed_us + ctx[1].elapsed_us) / 2.0;
    double algo_bw = (double)(nelem * sizeof(float)) / (avg_us * 1e-6) / 1e9;
    double bus_bw  = algo_bw * 2.0 * (nranks - 1.0) / nranks;

    printf("── Performance ─────────────────────────────────────────────\n");
    printf("  Size         : %.2f MB\n",   nelem * 4.0 / 1e6);
    printf("  Avg latency  : %.2f us\n",   avg_us);
    printf("  AlgoBW       : %.2f GB/s\n", algo_bw);
    printf("  BusBW        : %.2f GB/s\n", bus_bw);
    printf("\n");
    printf("  Expected (A5000 NVLink NV4, cudaMemcpyDefault):\n");
    printf("    BusBW ~20–25 GB/s  (~50%% of NVLink ~50 GB/s; synchronization overhead)\n\n");

    /* Cleanup */
    g_ops->sem_destroy(g_sem[0]);
    g_ops->sem_destroy(g_sem[1]);
    g_ops->finalize();

    for (int r = 0; r < nranks; r++) {
        cudaSetDevice(r);
        cudaFree(ctx[r].d_sendbuf);
        cudaFree(ctx[r].d_recvbuf);
    }
    pthread_barrier_destroy(&barrier);

    return ok ? 0 : 1;
}
