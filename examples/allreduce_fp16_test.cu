/**
 * allreduce_fp16_test.cu — KCCL FLOAT16 / BFLOAT16 AllReduce accuracy check
 *
 * Verifies that the FP16/BF16 dtypes work correctly in the 2-GPU
 * intra-node Ring AllReduce.
 *
 * Check condition:
 *   rank0 input = 1.0, rank1 input = 2.0
 *   after SUM AllReduce every element ≈ 3.0  (tolerance 0.1)
 *
 * Usage:
 *   ./allreduce_fp16_test
 *
 * Build:
 *   cd ~/kccl/build && make -j$(nproc) allreduce_fp16_test
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <pthread.h>

#include "kccl/kccl.h"

extern "C" kccl_plugin_ops_t* kccl_plugin_register(void);

/* ── Macros ─────────────────────────────────────────────────────────────── */
#define CUDA_CHECK(x)                                                          \
    do {                                                                       \
        cudaError_t _e = (x);                                                  \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                        \
                    cudaGetErrorString(_e), __FILE__, __LINE__);                \
            exit(1);                                                           \
        }                                                                      \
    } while(0)

#define KCCL_CHECK(x)                                                          \
    do {                                                                       \
        kccl_result_t _r = (x);                                                \
        if (_r != KCCL_SUCCESS) {                                              \
            fprintf(stderr, "KCCL error %s (%d) at %s:%d\n",                  \
                    kccl_result_str(_r), _r, __FILE__, __LINE__);              \
            exit(1);                                                           \
        }                                                                      \
    } while(0)

#define NRANKS 2

/* ── Intraproc bootstrap (same pattern as allreduce_gpu_api.cu) ──────────── */
#define EXCHANGE_SLOT_SZ 256
typedef struct {
    pthread_barrier_t bar;
    char              slot[NRANKS][EXCHANGE_SLOT_SZ];
} shared_t;

static kccl_result_t intraproc_allgather(
    void* ctx, const void* local, void* all,
    size_t elem_sz, int nranks, int rank)
{
    shared_t* sh = (shared_t*)ctx;
    memcpy(sh->slot[rank], local, elem_sz);
    pthread_barrier_wait(&sh->bar);
    for (int i = 0; i < nranks; i++)
        memcpy((char*)all + (size_t)i * elem_sz, sh->slot[i], elem_sz);
    pthread_barrier_wait(&sh->bar);
    return KCCL_SUCCESS;
}

/* ── GPU initialization kernels ─────────────────────────────────────────── */
__global__ void init_fp16_kernel(__half* buf, size_t n, float val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = __float2half(val);
}
__global__ void init_bf16_kernel(__nv_bfloat16* buf, size_t n, float val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = __float2bfloat16(val);
}

/* ── Rank thread arguments ──────────────────────────────────────────────── */
typedef struct {
    int                rank;
    size_t             nelem;
    size_t             nbytes;        /* nelem × sizeof(dtype) */
    kccl_dtype_t       dtype;
    void*              d_sendbuf;
    void*              d_recvbuf;
    shared_t*          sh;
    kccl_plugin_ops_t* ops;
    pthread_barrier_t* bench_bar;
} rank_ctx_t;

static void* rank_thread(void* arg)
{
    rank_ctx_t* ctx = (rank_ctx_t*)arg;

    CUDA_CHECK(cudaSetDevice(ctx->rank));

    kccl_config_t cfg = {};
    cfg.device_type         = KCCL_DEVICE_GPU;
    cfg.device_id           = ctx->rank;
    cfg.preferred_transport = KCCL_TRANSPORT_INTRA_NODE;
    cfg.max_buffer_size     = ctx->nbytes;

    kccl_comm_t comm;
    KCCL_CHECK(kccl_comm_create(&comm, NRANKS, ctx->rank, ctx->ops, &cfg));

    pthread_barrier_wait(&ctx->sh->bar);   /* bootstrap after both comms are created */

    KCCL_CHECK(kccl_comm_exchange_peer_info(
        comm, ctx->d_recvbuf, ctx->nbytes,
        intraproc_allgather, ctx->sh));
    KCCL_CHECK(kccl_comm_setup_p2p_channels(comm));

    /* Buffer initialization: rank0=1.0, rank1=2.0 */
    const float init_val = (float)(ctx->rank + 1);
    const int   THREADS  = 256;
    const int   BLOCKS   = (int)((ctx->nelem + THREADS - 1) / THREADS);
    if (ctx->dtype == KCCL_DTYPE_FLOAT16) {
        init_fp16_kernel<<<BLOCKS, THREADS>>>(
            (__half*)ctx->d_sendbuf, ctx->nelem, init_val);
        init_fp16_kernel<<<BLOCKS, THREADS>>>(
            (__half*)ctx->d_recvbuf, ctx->nelem, init_val);
    } else {
        init_bf16_kernel<<<BLOCKS, THREADS>>>(
            (__nv_bfloat16*)ctx->d_sendbuf, ctx->nelem, init_val);
        init_bf16_kernel<<<BLOCKS, THREADS>>>(
            (__nv_bfloat16*)ctx->d_recvbuf, ctx->nelem, init_val);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    pthread_barrier_wait(ctx->bench_bar);  /* both ranks initialized */

    KCCL_CHECK(kccl_allreduce(
        ctx->d_sendbuf, ctx->d_recvbuf, ctx->nelem,
        ctx->dtype, KCCL_REDUCE_SUM, comm, NULL));

    pthread_barrier_wait(ctx->bench_bar);  /* synchronize after AllReduce */

    kccl_comm_destroy(comm);
    return NULL;
}

/* ── Accuracy check ─────────────────────────────────────────────────────── */
static int verify(void* d_buf, size_t nelem, kccl_dtype_t dtype,
                  float expected, float tol)
{
    const size_t dtype_sz = (dtype == KCCL_DTYPE_FLOAT16 ||
                             dtype == KCCL_DTYPE_BFLOAT16) ? 2 : 4;
    void* h = malloc(nelem * dtype_sz);
    cudaMemcpy(h, d_buf, nelem * dtype_sz, cudaMemcpyDeviceToHost);

    int ok = 1;
    for (size_t i = 0; i < nelem; i++) {
        float v = (dtype == KCCL_DTYPE_FLOAT16)
                  ? __half2float(((__half*)h)[i])
                  : __bfloat162float(((__nv_bfloat16*)h)[i]);
        if (fabsf(v - expected) > tol) {
            fprintf(stderr, "  [%zu] got %.4f, expected %.4f\n", i, v, expected);
            ok = 0;
            break;
        }
    }
    free(h);
    return ok;
}

/* ── main ────────────────────────────────────────────────────────────────── */
int main(void)
{
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        fprintf(stderr, "[ERROR] 2 GPUs required (found %d)\n", ndev);
        return 1;
    }

    kccl_plugin_ops_t* ops = kccl_plugin_register();
    if (!ops) { fprintf(stderr, "[ERROR] kccl_plugin_register failed\n"); return 1; }

    const size_t NELEM = 1048576;   /* 1M elements — FP16: 2MB, BF16: 2MB */

    printf("\n╔══════════════════════════════════════════════════════════╗\n");
    printf("║  KCCL FP16 / BF16 AllReduce accuracy check               ║\n");
    printf("║  nelem=%zu  rank0=1.0 + rank1=2.0 -> expected=3.0     ║\n", NELEM);
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    typedef struct { const char* name; kccl_dtype_t dtype; } tc_t;
    const tc_t TEST_CASES[] = {
        { "FLOAT16  (FP16)", KCCL_DTYPE_FLOAT16  },
        { "BFLOAT16 (BF16)", KCCL_DTYPE_BFLOAT16 },
    };
    const int N = (int)(sizeof(TEST_CASES) / sizeof(TEST_CASES[0]));

    int all_pass = 1;

    for (int t = 0; t < N; t++) {
        const kccl_dtype_t dtype    = TEST_CASES[t].dtype;
        const size_t       dtype_sz = 2;   /* both FP16 and BF16 are 2 bytes */
        const size_t       nbytes   = NELEM * dtype_sz;

        printf("-- %s ------------------------------------------\n",
               TEST_CASES[t].name);

        shared_t sh;
        pthread_barrier_init(&sh.bar, NULL, NRANKS);
        pthread_barrier_t bench_bar;
        pthread_barrier_init(&bench_bar, NULL, NRANKS);

        rank_ctx_t ctx[NRANKS];
        for (int r = 0; r < NRANKS; r++) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaMalloc(&ctx[r].d_sendbuf, nbytes));
            CUDA_CHECK(cudaMalloc(&ctx[r].d_recvbuf, nbytes));
            ctx[r].rank      = r;
            ctx[r].nelem     = NELEM;
            ctx[r].nbytes    = nbytes;
            ctx[r].dtype     = dtype;
            ctx[r].sh        = &sh;
            ctx[r].ops       = ops;
            ctx[r].bench_bar = &bench_bar;
        }

        pthread_t threads[NRANKS];
        for (int r = 0; r < NRANKS; r++)
            pthread_create(&threads[r], NULL, rank_thread, &ctx[r]);
        for (int r = 0; r < NRANKS; r++)
            pthread_join(threads[r], NULL);

        cudaSetDevice(0);
        int ok = verify(ctx[0].d_recvbuf, NELEM, dtype, 3.0f, 0.1f);
        printf("  AllReduce SUM (1.0 + 2.0 = 3.0): %s\n\n",
               ok ? "[PASS]" : "[FAIL]");
        if (!ok) all_pass = 0;

        for (int r = 0; r < NRANKS; r++) {
            cudaSetDevice(r);
            cudaFree(ctx[r].d_sendbuf);
            cudaFree(ctx[r].d_recvbuf);
        }
        pthread_barrier_destroy(&sh.bar);
        pthread_barrier_destroy(&bench_bar);
    }

    printf("==========================================================\n");
    printf("  Final: %s\n\n", all_pass ? "[ALL PASS]" : "[FAIL]");
    return all_pass ? 0 : 1;
}
