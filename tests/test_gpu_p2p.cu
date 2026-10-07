/**
 * KCCL GPU P2P Bandwidth Test
 * ============================================================
 * Directly measures intra-node NVLink (GPU0 ↔ GPU1) PUT/GET bandwidth.
 * Uses cudaMemcpyPeer to validate the core path of the KCCL GPU plugin.
 *
 * Usage:
 *   ./test_gpu_p2p [min_bytes=4096] [max_bytes=134217728] [iters=50]
 *
 * Output:
 *   Size(MB)  PUT(GB/s)  GET(GB/s)  Bidirectional(GB/s)
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda.h>

#define CUDA_CHECK(x)                                                       \
    do {                                                                    \
        cudaError_t _e = (x);                                               \
        if (_e != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(_e), __FILE__, __LINE__);            \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

/* ── CUDA kernel: element-wise sum reduce ─────────────────────────────────── */
__global__ void reduce_sum_f32(float* __restrict__ dst,
                                const float* __restrict__ src,
                                size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

static double now_us()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* ── GPU warmup ─────────────────────────────────────────────────────────────── */
static void warmup(void* dst, void* src, size_t bytes,
                   int dst_dev, int src_dev)
{
    for (int i = 0; i < 5; i++)
        cudaMemcpyPeer(dst, dst_dev, src, src_dev, bytes);
    cudaDeviceSynchronize();
}

/* ── measure one-way bandwidth ─────────────────────────────────────────────── */
static double measure_bw(void* dst, int dst_dev,
                          void* src, int src_dev,
                          size_t bytes, int iters)
{
    cudaEvent_t start_ev, stop_ev;
    CUDA_CHECK(cudaSetDevice(src_dev));
    CUDA_CHECK(cudaEventCreate(&start_ev));
    CUDA_CHECK(cudaEventCreate(&stop_ev));

    CUDA_CHECK(cudaEventRecord(start_ev));
    for (int i = 0; i < iters; i++)
        CUDA_CHECK(cudaMemcpyPeer(dst, dst_dev, src, src_dev, bytes));
    CUDA_CHECK(cudaEventRecord(stop_ev));
    CUDA_CHECK(cudaEventSynchronize(stop_ev));

    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_ev, stop_ev));
    cudaEventDestroy(start_ev);
    cudaEventDestroy(stop_ev);

    return (double)bytes * iters / (ms * 1e-3) / 1e9;   /* GB/s */
}

/* ── correctness: AllReduce over 2 GPUs ──────────────────────────────────── */
static int verify_allreduce(int gpu0, int gpu1, size_t nfloats)
{
    float *d0, *d1, *tmp;
    CUDA_CHECK(cudaSetDevice(gpu0)); CUDA_CHECK(cudaMalloc(&d0, nfloats*4));
    CUDA_CHECK(cudaSetDevice(gpu1)); CUDA_CHECK(cudaMalloc(&d1, nfloats*4));
    CUDA_CHECK(cudaSetDevice(gpu0)); CUDA_CHECK(cudaMalloc(&tmp, nfloats*4));

    /* Init: gpu0 = 1.0f, gpu1 = 2.0f */
    CUDA_CHECK(cudaSetDevice(gpu0));
    CUDA_CHECK(cudaMemset(d0, 0, nfloats*4));
    {
        float* h = (float*)malloc(nfloats*4);
        for (size_t i=0;i<nfloats;i++) h[i]=1.0f;
        CUDA_CHECK(cudaMemcpy(d0, h, nfloats*4, cudaMemcpyHostToDevice));
        for (size_t i=0;i<nfloats;i++) h[i]=2.0f;
        CUDA_CHECK(cudaSetDevice(gpu1));
        CUDA_CHECK(cudaMemcpy(d1, h, nfloats*4, cudaMemcpyHostToDevice));
        free(h);
    }

    /* ReduceScatter: gpu1 → gpu0 tmp, then reduce */
    CUDA_CHECK(cudaMemcpyPeer(tmp, gpu0, d1, gpu1, nfloats*4));
    CUDA_CHECK(cudaSetDevice(gpu0));
    int threads=256;
    int blocks=(nfloats+threads-1)/threads;
    reduce_sum_f32<<<blocks,threads>>>(d0, tmp, nfloats);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* AllGather: broadcast result to gpu1 */
    CUDA_CHECK(cudaMemcpyPeer(d1, gpu1, d0, gpu0, nfloats*4));

    /* Verify on CPU */
    float* h = (float*)malloc(nfloats*4);
    CUDA_CHECK(cudaSetDevice(gpu0));
    CUDA_CHECK(cudaMemcpy(h, d0, nfloats*4, cudaMemcpyDeviceToHost));

    int ok = 1;
    for (size_t i=0; i<nfloats; i++) {
        if (fabsf(h[i] - 3.0f) > 1e-4f) {
            printf("  [FAIL] AllReduce mismatch at [%zu]: %.4f (expected 3.0)\n", i, h[i]);
            ok=0; break;
        }
    }
    free(h);
    cudaFree(d0); cudaFree(d1); cudaFree(tmp);
    return ok;
}

int main(int argc, char** argv)
{
    size_t min_bytes = argc > 1 ? (size_t)atoll(argv[1]) : 4096;
    size_t max_bytes = argc > 2 ? (size_t)atoll(argv[2]) : 128*1024*1024;
    int    iters     = argc > 3 ? atoi(argv[3]) : 50;

    /* ── Detect GPUs ── */
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        fprintf(stderr, "Need at least 2 GPUs (found %d)\n", ndev);
        return 1;
    }

    cudaDeviceProp prop0, prop1;
    CUDA_CHECK(cudaGetDeviceProperties(&prop0, 0));
    CUDA_CHECK(cudaGetDeviceProperties(&prop1, 1));

    printf("\n╔══════════════════════════════════════════════════════════╗\n");
    printf("║        KCCL GPU P2P Bandwidth Test (intra-node)         ║\n");
    printf("╠══════════════════════════════════════════════════════════╣\n");
    printf("║  GPU 0: %-48s║\n", prop0.name);
    printf("║  GPU 1: %-48s║\n", prop1.name);

    /* Check P2P accessibility */
    int can_access_01 = 0, can_access_10 = 0;
    cudaDeviceCanAccessPeer(&can_access_01, 0, 1);
    cudaDeviceCanAccessPeer(&can_access_10, 1, 0);

    if (can_access_01) { cudaSetDevice(0); cudaDeviceEnablePeerAccess(1, 0); }
    if (can_access_10) { cudaSetDevice(1); cudaDeviceEnablePeerAccess(0, 0); }

    printf("║  P2P (0→1): %-44s║\n", can_access_01 ? "ENABLED (NVLink)" : "DISABLED (PCIe fallback)");
    printf("║  P2P (1→0): %-44s║\n", can_access_10 ? "ENABLED (NVLink)" : "DISABLED (PCIe fallback)");
    printf("║  Iters: %-49d║\n", iters);
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    /* ── Correctness test ── */
    printf("── Correctness: GPU AllReduce (2 GPUs, 1M floats) ─────────\n");
    int correct = verify_allreduce(0, 1, 1024*1024);
    printf("  AllReduce (GPU0+GPU1): %s\n\n", correct ? "[PASS] sum=3.0" : "[FAIL]");

    /* ── Bandwidth sweep ── */
    printf("─────────────────────────────────────────────────────────────────────\n");
    printf("  %-12s  %10s  %10s  %10s  %14s\n",
           "Size", "PUT 0→1", "PUT 1→0", "GET 0→1", "Bidir (PUT+GET)");
    printf("  %-12s  %10s  %10s  %10s  %14s\n",
           "(MB)", "(GB/s)", "(GB/s)", "(GB/s)", "(GB/s)");
    printf("─────────────────────────────────────────────────────────────────────\n");

    for (size_t bytes = min_bytes; bytes <= max_bytes; bytes *= 2) {
        void *d0, *d1, *d1b;
        CUDA_CHECK(cudaSetDevice(0)); CUDA_CHECK(cudaMalloc(&d0,  bytes));
        CUDA_CHECK(cudaSetDevice(1)); CUDA_CHECK(cudaMalloc(&d1,  bytes));
        CUDA_CHECK(cudaSetDevice(0)); CUDA_CHECK(cudaMalloc(&d1b, bytes));

        CUDA_CHECK(cudaSetDevice(0)); CUDA_CHECK(cudaMemset(d0, 0xAB, bytes));
        CUDA_CHECK(cudaSetDevice(1)); CUDA_CHECK(cudaMemset(d1, 0xCD, bytes));

        warmup(d1, d0, bytes, 1, 0);

        double put_01 = measure_bw(d1,  1, d0, 0, bytes, iters);  /* put: 0→1 */
        double put_10 = measure_bw(d0,  0, d1, 1, bytes, iters);  /* put: 1→0 */
        double get_01 = measure_bw(d1b, 0, d1, 1, bytes, iters);  /* get: pull from 1 */
        double bidir  = put_01 + get_01;

        printf("  %-12.3f  %10.2f  %10.2f  %10.2f  %14.2f\n",
               bytes / 1e6, put_01, put_10, get_01, bidir);

        cudaFree(d0); cudaFree(d1); cudaFree(d1b);
    }
    printf("─────────────────────────────────────────────────────────────────────\n\n");

    printf("Expected (RTX A5000, NVLink NV4):\n");
    printf("  PUT (large buf) : ~47-50 GB/s per direction\n");
    printf("  Bidirectional   : ~90-100 GB/s\n\n");

    return correct ? 0 : 1;
}
