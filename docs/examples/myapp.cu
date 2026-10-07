/**
 * myapp.cu — KCCL GPU plugin usage example
 *
 * Demonstrates how a CUDA application links against the GPU plugin after a
 * KCCL install. Two GPUs (ranks) perform a Ring AllReduce over NVLink P2P.
 *
 *   rank0 (GPU0) input = 1.0,  rank1 (GPU1) input = 2.0
 *   AllReduce(SUM) → recvbuf = 3.0 on every GPU
 *
 * Build:
 *   nvcc myapp.cu \
 *       -I/usr/local/include \
 *       -L/usr/local/lib/kccl -lkccl -lkccl_plugin_gpu \
 *       -Xlinker -rpath -Xlinker /usr/local/lib/kccl \
 *       -lpthread -arch=sm_86 -o myapp_gpu
 *
 * Run:
 *   ./myapp_gpu
 */

#include <cstdio>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <pthread.h>

#include <kccl/kccl.h>

/* GPU plugin linked directly */
extern "C" kccl_plugin_ops_t* kccl_plugin_register(void);

#define NELEM 1024

#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t _e = (x);                                                \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error: %s at %s:%d\n",                    \
                    cudaGetErrorString(_e), __FILE__, __LINE__);             \
            exit(1);                                                         \
        }                                                                    \
    } while(0)

/* ── CUDA reduce kernel ─────────────────────────────────────────────────── */
__global__ void add_f32(float* dst, const float* src, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

/* ── Global shared state ────────────────────────────────────────────────── */
static kccl_plugin_ops_t* g_ops;
static kccl_semaphore_t   g_sem[2];
static pthread_barrier_t  g_barrier;

typedef struct {
    int      rank;
    float*   d_sendbuf;      /* GPU input buffer */
    float*   d_recvbuf;      /* GPU AllReduce result buffer */
    float*   d_peer_recv;    /* peer GPU's d_recvbuf (P2P-accessible pointer) */
    uint64_t wait_count;
    int      ok;
} rank_ctx_t;

/* ── 2-rank Ring AllReduce (GPU plugin primitives) ────────────────────── */
static void ring_allreduce_gpu(rank_ctx_t* ctx)
{
    int    rank     = ctx->rank;
    int    peer     = 1 - rank;
    size_t half     = NELEM / 2;
    size_t my_off   = (rank == 0) ? 0    : half;
    size_t my_cnt   = (rank == 0) ? half : NELEM - half;
    size_t peer_off = (rank == 0) ? half : 0;
    size_t peer_cnt = NELEM - my_cnt;

    CUDA_CHECK(cudaSetDevice(rank));

    /* ── Phase 1: ReduceScatter ─────────────────────────────────────── */
    kccl_buffer_t lb1 = { ctx->d_sendbuf + peer_off, peer_cnt * sizeof(float),
                           KCCL_DTYPE_FLOAT32, peer_cnt, NULL };
    kccl_buffer_t rb1 = { ctx->d_peer_recv + peer_off, peer_cnt * sizeof(float),
                           KCCL_DTYPE_FLOAT32, peer_cnt, NULL };
    g_ops->put(NULL, peer, &lb1, &rb1, peer_cnt * sizeof(float), NULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    ctx->wait_count++;
    g_ops->signal(NULL, peer, g_sem[peer], NULL);
    g_ops->wait(NULL, peer, g_sem[rank], ctx->wait_count, 5000000ULL, NULL);

    /* reduce: d_recvbuf[my_off] (= peer's sendbuf) += own d_sendbuf[my_off] */
    int blocks = ((int)my_cnt + 255) / 256;
    add_f32<<<blocks, 256>>>(ctx->d_recvbuf + my_off,
                              ctx->d_sendbuf + my_off, my_cnt);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* ── Phase 2: AllGather ─────────────────────────────────────────── */
    kccl_buffer_t lb2 = { ctx->d_recvbuf + my_off, my_cnt * sizeof(float),
                           KCCL_DTYPE_FLOAT32, my_cnt, NULL };
    kccl_buffer_t rb2 = { ctx->d_peer_recv + my_off, my_cnt * sizeof(float),
                           KCCL_DTYPE_FLOAT32, my_cnt, NULL };
    g_ops->put(NULL, peer, &lb2, &rb2, my_cnt * sizeof(float), NULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    ctx->wait_count++;
    g_ops->signal(NULL, peer, g_sem[peer], NULL);
    g_ops->wait(NULL, peer, g_sem[rank], ctx->wait_count, 5000000ULL, NULL);
}

static void* rank_thread(void* arg)
{
    rank_ctx_t* ctx = (rank_ctx_t*)arg;
    float val = (float)(ctx->rank + 1);   /* GPU0=1.0, GPU1=2.0 */

    CUDA_CHECK(cudaSetDevice(ctx->rank));

    float h[NELEM];
    for (int i = 0; i < NELEM; i++) h[i] = val;
    CUDA_CHECK(cudaMemcpy(ctx->d_sendbuf, h, NELEM * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_recvbuf, h, NELEM * sizeof(float),
                          cudaMemcpyHostToDevice));

    pthread_barrier_wait(&g_barrier);
    ring_allreduce_gpu(ctx);
    pthread_barrier_wait(&g_barrier);

    CUDA_CHECK(cudaMemcpy(h, ctx->d_recvbuf, NELEM * sizeof(float),
                          cudaMemcpyDeviceToHost));
    ctx->ok = 1;
    for (int i = 0; i < NELEM; i++) {
        if (fabsf(h[i] - 3.0f) > 1e-3f) { ctx->ok = 0; break; }
    }
    return NULL;
}

int main(void)
{
    printf("=== KCCL GPU Plugin minimal example ===\n");
    printf("  2 GPUs, %d floats, Ring AllReduce\n\n", NELEM);

    int ndev;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        fprintf(stderr, "ERROR: at least 2 GPUs are required (found %d)\n", ndev);
        return 1;
    }

    /* Enable NVLink P2P */
    int p2p = 0;
    cudaDeviceCanAccessPeer(&p2p, 0, 1);
    if (p2p) { cudaSetDevice(0); cudaDeviceEnablePeerAccess(1, 0); }
    cudaDeviceCanAccessPeer(&p2p, 1, 0);
    if (p2p) { cudaSetDevice(1); cudaDeviceEnablePeerAccess(0, 0); }
    printf("  NVLink P2P: %s\n\n", p2p ? "ENABLED" : "DISABLED (PCIe fallback)");

    /* Initialize the plugin */
    g_ops = kccl_plugin_register();
    kccl_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.device_type = KCCL_DEVICE_GPU;
    cfg.device_id   = 0;
    g_ops->init(&cfg);
    g_ops->sem_create(&g_sem[0], NULL);
    g_ops->sem_create(&g_sem[1], NULL);
    pthread_barrier_init(&g_barrier, NULL, 2);

    /* Allocate GPU buffers */
    rank_ctx_t ctx[2];
    memset(ctx, 0, sizeof(ctx));
    for (int r = 0; r < 2; r++) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMalloc(&ctx[r].d_sendbuf, NELEM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ctx[r].d_recvbuf, NELEM * sizeof(float)));
        ctx[r].rank = r;
    }
    ctx[0].d_peer_recv = ctx[1].d_recvbuf;
    ctx[1].d_peer_recv = ctx[0].d_recvbuf;

    /* Run the threads */
    pthread_t threads[2];
    for (int r = 0; r < 2; r++)
        pthread_create(&threads[r], NULL, rank_thread, &ctx[r]);
    for (int r = 0; r < 2; r++)
        pthread_join(threads[r], NULL);

    /* Print the results */
    int ok = ctx[0].ok && ctx[1].ok;
    float h[8];
    cudaSetDevice(0);
    cudaMemcpy(h, ctx[0].d_recvbuf, 8 * sizeof(float), cudaMemcpyDeviceToHost);
    printf("  input  : GPU0=1.0, GPU1=2.0\n");
    printf("  recvbuf[0..8): [");
    for (int i = 0; i < 8; i++) printf("%.1f%s", h[i], i < 7 ? ", " : "");
    printf(", ...]\n");
    printf("  AllReduce(SUM) result: %s\n\n", ok ? "[PASS]" : "[FAIL]");

    /* Cleanup */
    g_ops->sem_destroy(g_sem[0]);
    g_ops->sem_destroy(g_sem[1]);
    g_ops->finalize();
    for (int r = 0; r < 2; r++) {
        cudaSetDevice(r);
        cudaFree(ctx[r].d_sendbuf);
        cudaFree(ctx[r].d_recvbuf);
    }
    pthread_barrier_destroy(&g_barrier);

    return ok ? 0 : 1;
}
