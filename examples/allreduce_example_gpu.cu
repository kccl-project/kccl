/**
 * allreduce_example_gpu.cu — KCCL AllReduce GPU example
 *
 * Runs a float32 SUM AllReduce using two GPUs (GPU 0, GPU 1) as ranks.
 * Each rank holds a buffer in GPU device memory initialized to (rank+1);
 * after the AllReduce every rank must observe 1+2 = 3.0.
 *
 * Build:
 *   nvcc -o allreduce_example_gpu allreduce_example_gpu.cu \
 *        -I/usr/local/include -L/usr/local/lib/kccl \
 *        -lkccl -lkccl_plugin_gpu -ldl -lpthread -lcudart
 *
 * Run:
 *   export LD_LIBRARY_PATH=/usr/local/lib/kccl:$LD_LIBRARY_PATH
 *   ./allreduce_example_gpu
 *
 * Or, from the build directory:
 *   nvcc -o allreduce_example_gpu allreduce_example_gpu.cu \
 *        -I../include -L. -lkccl -lkccl_plugin_gpu -ldl -lpthread
 *   export LD_LIBRARY_PATH=.:$LD_LIBRARY_PATH
 *   ./allreduce_example_gpu
 *
 * Note: the GPU plugin is linked statically here (via kccl_plugin_register).
 *       dlopen alternative: kccl_plugin_load("libkccl_plugin_gpu.so", &ops)
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <cuda_runtime.h>
#include "kccl/kccl.h"

#define NRANKS 2
#define N      1024

/* Statically linked GPU plugin (requires -lkccl_plugin_gpu at build time) */
extern "C" kccl_plugin_ops_t* kccl_plugin_register(void);

/* ── CUDA error-check macro ── */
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

/* ── Shared state for intra-process bootstrap ── */
static void*    g_recvbuf_ptrs[NRANKS];   /* GPU device pointers */
static size_t   g_recvbuf_sizes[NRANKS];
static void*    g_sem_ptrs[NRANKS];
static pthread_barrier_t g_barrier;
static pthread_mutex_t   g_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    int rank;
    int nranks;
} rank_arg_t;

/* Bootstrap allgather callback (pthread-barrier based) */
typedef struct {
    pthread_barrier_t* bar;
    void*              slots[NRANKS];  /* one slot written by each rank */
} bg_ctx_t;

static kccl_result_t pthread_allgather(
    void* user_ctx, const void* local_data,
    void* all_data, size_t elem_sz, int nranks, int rank)
{
    bg_ctx_t* ctx = (bg_ctx_t*)user_ctx;

    /* Copy own data into the slot */
    void* slot = malloc(elem_sz);
    memcpy(slot, local_data, elem_sz);
    ctx->slots[rank] = slot;

    pthread_barrier_wait(ctx->bar);

    /* Gather data from every rank */
    for (int i = 0; i < nranks; i++)
        memcpy((char*)all_data + (size_t)i * elem_sz, ctx->slots[i], elem_sz);

    pthread_barrier_wait(ctx->bar);

    if (rank == 0) {
        for (int i = 0; i < nranks; i++) {
            free(ctx->slots[i]);
            ctx->slots[i] = NULL;
        }
    }
    pthread_barrier_wait(ctx->bar);

    return KCCL_SUCCESS;
}

static bg_ctx_t g_bg_ctx;
static pthread_barrier_t g_bg_bar;

static void* rank_main(void* arg)
{
    rank_arg_t* ra   = (rank_arg_t*)arg;
    int rank         = ra->rank;
    int nranks       = ra->nranks;

    /* 1. Select the GPU used by this thread */
    CUDA_CHECK(cudaSetDevice(rank));

    /* 2. Load the GPU plugin (static link) */
    kccl_plugin_ops_t* ops = kccl_plugin_register();
    if (!ops) {
        fprintf(stderr, "[rank %d] GPU plugin registration failed\n", rank);
        return NULL;
    }

    /* 3. Configure and initialize */
    kccl_config_t cfg = {};
    cfg.device_type          = KCCL_DEVICE_GPU;
    cfg.device_id            = rank;
    cfg.preferred_transport  = KCCL_TRANSPORT_INTRA_NODE;
    cfg.max_buffer_size      = 64 * 1024 * 1024;

    kccl_init(&cfg);

    /* 4. Create the communicator */
    kccl_comm_t comm = NULL;
    KCCL_CHECK(kccl_comm_create(&comm, nranks, rank, ops, &cfg));

    /* 5. Allocate and initialize GPU device memory: each rank uses (rank+1) */
    float* d_recvbuf = NULL;
    size_t nbytes    = N * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_recvbuf, nbytes));

    float* h_init = (float*)malloc(nbytes);
    for (int i = 0; i < N; i++) h_init[i] = (float)(rank + 1);
    CUDA_CHECK(cudaMemcpy(d_recvbuf, h_init, nbytes, cudaMemcpyHostToDevice));
    free(h_init);

    /* 6. Bootstrap via kccl_comm_exchange_peer_info */
    KCCL_CHECK(kccl_comm_exchange_peer_info(
        comm, d_recvbuf, nbytes, pthread_allgather, &g_bg_ctx));

    /* 7. Enable NVLink P2P channels */
    KCCL_CHECK(kccl_comm_setup_p2p_channels(comm));

    pthread_barrier_wait(&g_barrier);   /* wait until every rank finished P2P setup */

    /* 8. AllReduce SUM (in-place, GPU memory) */
    KCCL_CHECK(kccl_allreduce(
        d_recvbuf, d_recvbuf, N,
        KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
        comm, NULL
    ));

    CUDA_CHECK(cudaDeviceSynchronize());

    /* 9. Verify the result (2 ranks: 1+2 = 3) */
    float* h_result = (float*)malloc(nbytes);
    CUDA_CHECK(cudaMemcpy(h_result, d_recvbuf, nbytes, cudaMemcpyDeviceToHost));

    int pass = 1;
    for (int i = 0; i < N; i++) {
        if (h_result[i] != 3.0f) { pass = 0; break; }
    }
    printf("[rank %d / GPU %d] recvbuf[0] = %.1f  (expected: 3.0)  %s\n",
           rank, rank, h_result[0], pass ? "PASS" : "FAIL");

    free(h_result);

    /* 10. Cleanup */
    CUDA_CHECK(cudaFree(d_recvbuf));
    kccl_comm_destroy(comm);
    kccl_finalize();
    return NULL;
}

int main(void)
{
    /* Check the GPU count */
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < NRANKS) {
        fprintf(stderr, "[ERROR] %d GPUs required (found: %d)\n", NRANKS, ndev);
        return 1;
    }

    /* Enable P2P access */
    int p2p_ok = 0;
    cudaDeviceCanAccessPeer(&p2p_ok, 0, 1);
    if (p2p_ok) {
        cudaSetDevice(0); cudaDeviceEnablePeerAccess(1, 0);
        cudaSetDevice(1); cudaDeviceEnablePeerAccess(0, 0);
        printf("[main] NVLink P2P enabled\n");
    } else {
        printf("[main] P2P not supported — PCIe fallback mode\n");
    }

    /* Initialize the bootstrap shared state */
    pthread_barrier_init(&g_bg_bar, NULL, NRANKS);
    g_bg_ctx.bar = &g_bg_bar;
    memset(g_bg_ctx.slots, 0, sizeof(g_bg_ctx.slots));

    pthread_barrier_init(&g_barrier, NULL, NRANKS);

    pthread_t  threads[NRANKS];
    rank_arg_t args[NRANKS];
    for (int r = 0; r < NRANKS; r++) {
        args[r].rank   = r;
        args[r].nranks = NRANKS;
        pthread_create(&threads[r], NULL, rank_main, &args[r]);
    }
    for (int r = 0; r < NRANKS; r++)
        pthread_join(threads[r], NULL);

    pthread_barrier_destroy(&g_barrier);
    pthread_barrier_destroy(&g_bg_bar);
    return 0;
}
