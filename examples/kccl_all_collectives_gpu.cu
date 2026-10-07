/**
 * kccl_all_collectives_gpu.cu — KCCL all-collectives GPU example
 *
 * Runs every collective in sequence using two GPUs (GPU 0, GPU 1) as ranks:
 *   AllReduce, AllGather, ReduceScatter, Broadcast, Barrier
 *
 * Build:
 *   nvcc -o kccl_all_collectives_gpu kccl_all_collectives_gpu.cu \
 *        -I/usr/local/include -L/usr/local/lib/kccl \
 *        -lkccl -lkccl_plugin_gpu -ldl -lpthread -lcudart
 *
 * Run:
 *   export LD_LIBRARY_PATH=/usr/local/lib/kccl:$LD_LIBRARY_PATH
 *   ./kccl_all_collectives_gpu
 *
 * Expected output:
 *   [AllReduce SUM] result[0]=3  (expected: 3)
 *   [AllGather]     result[0..1]=0 1  (expected: 0 1)
 *   [ReduceScatter] result[0]=3  (expected: 3)
 *   [Broadcast]     rank0 buf[0]=1  (expected: 1)
 *   [Broadcast]     rank1 buf[0]=1  (expected: 1)
 *   [Barrier]       rank0 passed
 *   [Barrier]       rank1 passed
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <cuda_runtime.h>
#include "kccl/kccl.h"

#define NRANKS 2
#define N      256

extern "C" kccl_plugin_ops_t* kccl_plugin_register(void);

#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t _e = (x);                                                \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                     \
                    cudaGetErrorString(_e), __FILE__, __LINE__);             \
            exit(1);                                                         \
        }                                                                    \
    } while(0)

#define KCCL_CHECK(x)                                                        \
    do {                                                                     \
        kccl_result_t _r = (x);                                             \
        if (_r != KCCL_SUCCESS) {                                           \
            fprintf(stderr, "KCCL error %s at %s:%d\n",                    \
                    kccl_result_str(_r), __FILE__, __LINE__);               \
            exit(1);                                                         \
        }                                                                    \
    } while(0)

/* ── Bootstrap shared state ── */
static pthread_barrier_t g_boot_bar;   /* 2-rank bootstrap barrier */
static pthread_barrier_t g_run_bar;    /* synchronization barrier between collectives */

typedef struct {
    pthread_barrier_t* bar;
    void*              slots[NRANKS];
} bg_ctx_t;

static bg_ctx_t g_bg_ctx;
static pthread_barrier_t g_bg_bar;

static kccl_result_t pthread_allgather(
    void* user_ctx, const void* local_data,
    void* all_data, size_t elem_sz, int nranks, int rank)
{
    bg_ctx_t* ctx = (bg_ctx_t*)user_ctx;

    void* slot = malloc(elem_sz);
    memcpy(slot, local_data, elem_sz);
    ctx->slots[rank] = slot;

    pthread_barrier_wait(ctx->bar);

    for (int i = 0; i < nranks; i++)
        memcpy((char*)all_data + (size_t)i * elem_sz, ctx->slots[i], elem_sz);

    pthread_barrier_wait(ctx->bar);

    if (rank == 0) {
        for (int i = 0; i < nranks; i++) { free(ctx->slots[i]); ctx->slots[i] = NULL; }
    }
    pthread_barrier_wait(ctx->bar);

    return KCCL_SUCCESS;
}

typedef struct { int rank; int nranks; } rank_arg_t;

static void* rank_main(void* arg)
{
    rank_arg_t* ra = (rank_arg_t*)arg;
    int rank = ra->rank, nranks = ra->nranks;

    CUDA_CHECK(cudaSetDevice(rank));

    kccl_plugin_ops_t* ops = kccl_plugin_register();
    if (!ops) { fprintf(stderr, "[rank %d] GPU plugin registration failed\n", rank); return NULL; }

    kccl_config_t cfg = {};
    cfg.device_type         = KCCL_DEVICE_GPU;
    cfg.device_id           = rank;
    cfg.preferred_transport = KCCL_TRANSPORT_INTRA_NODE;
    cfg.max_buffer_size     = 64 * 1024 * 1024;
    kccl_init(&cfg);

    /* recvbuf: GPU memory (N float32) */
    float* d_recvbuf = NULL;
    CUDA_CHECK(cudaMalloc(&d_recvbuf, N * sizeof(float)));

    kccl_comm_t comm = NULL;
    KCCL_CHECK(kccl_comm_create(&comm, nranks, rank, ops, &cfg));

    /* Bootstrap: exchange recvbuf pointers and semaphores */
    KCCL_CHECK(kccl_comm_exchange_peer_info(
        comm, d_recvbuf, N * sizeof(float), pthread_allgather, &g_bg_ctx));

    /* Enable NVLink P2P */
    KCCL_CHECK(kccl_comm_setup_p2p_channels(comm));

    pthread_barrier_wait(&g_boot_bar);   /* all ranks ready */

    /* ── Utilities: GPU buffer init/read helpers ── */
    auto fill_buf = [&](float* d_buf, int n, float val) {
        float* h = (float*)malloc(n * sizeof(float));
        for (int i = 0; i < n; i++) h[i] = val;
        cudaMemcpy(d_buf, h, n * sizeof(float), cudaMemcpyHostToDevice);
        free(h);
    };
    auto read_buf = [&](float* d_buf, int n) -> float* {
        float* h = (float*)malloc(n * sizeof(float));
        cudaMemcpy(h, d_buf, n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        return h;
    };

    /* ─── AllReduce SUM ─── */
    fill_buf(d_recvbuf, N, (float)(rank + 1));
    KCCL_CHECK(kccl_allreduce(d_recvbuf, d_recvbuf, N,
                               KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL));
    CUDA_CHECK(cudaDeviceSynchronize());
    if (rank == 0) {
        float* h = read_buf(d_recvbuf, N);
        printf("[AllReduce SUM] result[0]=%.0f  (expected: %d)\n", h[0], 1+2);
        free(h);
    }
    pthread_barrier_wait(&g_run_bar);

    /* ─── AllGather ─── */
    int chunk = N / nranks;
    /* sendbuf: prepared on the host, uploaded to the GPU */
    float* h_send_ag = (float*)malloc(chunk * sizeof(float));
    for (int i = 0; i < chunk; i++) h_send_ag[i] = (float)(rank * 10 + i);

    float* d_sendbuf_ag = NULL;
    CUDA_CHECK(cudaMalloc(&d_sendbuf_ag, chunk * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_sendbuf_ag, h_send_ag, chunk * sizeof(float),
                          cudaMemcpyHostToDevice));
    free(h_send_ag);

    float* d_recvbuf_ag = NULL;
    CUDA_CHECK(cudaMalloc(&d_recvbuf_ag, N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_recvbuf_ag, 0, N * sizeof(float)));

    KCCL_CHECK(kccl_allgather(d_sendbuf_ag, d_recvbuf_ag, chunk,
                               KCCL_DTYPE_FLOAT32, comm, NULL));
    CUDA_CHECK(cudaDeviceSynchronize());
    if (rank == 0) {
        float* h = read_buf(d_recvbuf_ag, N);
        printf("[AllGather]     result[0..1]=%.0f %.0f  (expected: 0 1)\n",
               h[0], h[1]);
        free(h);
    }
    CUDA_CHECK(cudaFree(d_sendbuf_ag));
    CUDA_CHECK(cudaFree(d_recvbuf_ag));
    pthread_barrier_wait(&g_run_bar);

    /* ─── ReduceScatter ─── */
    float* d_sendbuf_rs = NULL;
    CUDA_CHECK(cudaMalloc(&d_sendbuf_rs, N * sizeof(float)));
    fill_buf(d_sendbuf_rs, N, (float)(rank + 1));

    float* d_recvbuf_rs = NULL;
    CUDA_CHECK(cudaMalloc(&d_recvbuf_rs, chunk * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_recvbuf_rs, 0, chunk * sizeof(float)));

    KCCL_CHECK(kccl_reducescatter(d_sendbuf_rs, d_recvbuf_rs, chunk,
                                   KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL));
    CUDA_CHECK(cudaDeviceSynchronize());
    if (rank == 0) {
        float* h = read_buf(d_recvbuf_rs, chunk);
        printf("[ReduceScatter] result[0]=%.0f  (expected: 3)\n", h[0]);
        free(h);
    }
    CUDA_CHECK(cudaFree(d_sendbuf_rs));
    CUDA_CHECK(cudaFree(d_recvbuf_rs));
    pthread_barrier_wait(&g_run_bar);

    /* ─── Broadcast ─── */
    float* d_bcast = NULL;
    CUDA_CHECK(cudaMalloc(&d_bcast, 16 * sizeof(float)));
    if (rank == 0) {
        float h_bcast[16];
        for (int i = 0; i < 16; i++) h_bcast[i] = (float)(i + 1);
        CUDA_CHECK(cudaMemcpy(d_bcast, h_bcast, 16 * sizeof(float),
                              cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemset(d_bcast, 0, 16 * sizeof(float)));
    }

    KCCL_CHECK(kccl_broadcast(d_bcast, 16, KCCL_DTYPE_FLOAT32, 0, comm, NULL));
    CUDA_CHECK(cudaDeviceSynchronize());
    {
        float* h = read_buf(d_bcast, 16);
        printf("[Broadcast]     rank%d buf[0]=%.0f  (expected: 1)\n", rank, h[0]);
        free(h);
    }
    CUDA_CHECK(cudaFree(d_bcast));
    pthread_barrier_wait(&g_run_bar);

    /* ─── Barrier ─── */
    KCCL_CHECK(kccl_barrier(comm, NULL));
    printf("[Barrier]       rank%d passed\n", rank);

    /* Cleanup */
    CUDA_CHECK(cudaFree(d_recvbuf));
    kccl_comm_destroy(comm);
    kccl_finalize();
    return NULL;
}

int main(void)
{
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < NRANKS) {
        fprintf(stderr, "[ERROR] %d GPUs required (found: %d)\n", NRANKS, ndev);
        return 1;
    }

    int p2p_ok = 0;
    cudaDeviceCanAccessPeer(&p2p_ok, 0, 1);
    if (p2p_ok) {
        cudaSetDevice(0); cudaDeviceEnablePeerAccess(1, 0);
        cudaSetDevice(1); cudaDeviceEnablePeerAccess(0, 0);
        printf("[main] NVLink P2P enabled\n");
    }

    pthread_barrier_init(&g_bg_bar, NULL, NRANKS);
    g_bg_ctx.bar = &g_bg_bar;
    memset(g_bg_ctx.slots, 0, sizeof(g_bg_ctx.slots));

    pthread_barrier_init(&g_boot_bar, NULL, NRANKS);
    pthread_barrier_init(&g_run_bar,  NULL, NRANKS);

    pthread_t  threads[NRANKS];
    rank_arg_t args[NRANKS];
    for (int r = 0; r < NRANKS; r++) {
        args[r].rank = r; args[r].nranks = NRANKS;
        pthread_create(&threads[r], NULL, rank_main, &args[r]);
    }
    for (int r = 0; r < NRANKS; r++) pthread_join(threads[r], NULL);

    pthread_barrier_destroy(&g_boot_bar);
    pthread_barrier_destroy(&g_run_bar);
    pthread_barrier_destroy(&g_bg_bar);
    return 0;
}
