/**
 * bench_fence_reduce.cu — isolate the cost of the reduce kernel's memory fence.
 *
 * The IB plugin's reduce kernel opens with __threadfence_system() in *every*
 * thread, to make GPUDirect RDMA writes visible before they are read.  At 32 MB
 * that is 8 M threads each issuing a system-scope fence.  This measures what
 * that costs against the same add with no fence, and against a single-thread
 * fence kernel launched once ahead of the add.
 *
 * Build: nvcc -O3 -o bench_fence_reduce bench_fence_reduce.cu
 */
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA %s @%d\n",cudaGetErrorString(e),__LINE__); exit(1);} } while(0)

/* exactly the reduce kernel that src/plugins/gpu_ib/kccl_plugin_gpu_ib.cu currently ships */
__global__ static void k_add_f32_fence(float* __restrict__ dst,
                                       const float* __restrict__ src, size_t n)
{
    __threadfence_system();
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

/* same, fence removed */
__global__ static void k_add_f32_plain(float* __restrict__ dst,
                                       const float* __restrict__ src, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

/* volatile source loads: bypass L2 for the RDMA-written buffer without fencing */
__global__ static void k_add_f32_vol(float* __restrict__ dst,
                                     const volatile float* __restrict__ src, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

/* grid-stride, 4 elements per thread, plain */
__global__ static void k_add_f32_gs(float* __restrict__ dst,
                                    const float* __restrict__ src, size_t n)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] += src[i];
}

__global__ static void k_system_fence(void) { __threadfence_system(); }

static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

int main(int argc, char** argv)
{
    size_t bytes = (argc > 1) ? (size_t)atol(argv[1]) << 20 : (32ull << 20);
    int iters    = (argc > 2) ? atoi(argv[2]) : 50;
    size_t n     = bytes / sizeof(float);

    float *d, *s;
    CK(cudaMalloc(&d, bytes)); CK(cudaMalloc(&s, bytes));
    CK(cudaMemset(d, 0, bytes)); CK(cudaMemset(s, 0, bytes));

    int tpb = 256;
    int blk = (int)((n + tpb - 1) / tpb);
    int blk_gs = 1024;

    printf("size=%zu MB  n=%zu  blocks=%d  iters=%d\n", bytes >> 20, n, blk, iters);

    struct { const char* name; int kind; } cases[] = {
        {"fence-per-thread (current)", 0},
        {"plain add",                  1},
        {"volatile-src add",           2},
        {"grid-stride plain",          3},
        {"fence-once + plain add",     4},
    };

    for (unsigned c = 0; c < sizeof(cases)/sizeof(cases[0]); c++) {
        /* warm up */
        for (int i = 0; i < 5; i++) {
            switch (cases[c].kind) {
            case 0: k_add_f32_fence<<<blk,tpb>>>(d,s,n); break;
            case 1: k_add_f32_plain<<<blk,tpb>>>(d,s,n); break;
            case 2: k_add_f32_vol  <<<blk,tpb>>>(d,s,n); break;
            case 3: k_add_f32_gs   <<<blk_gs,tpb>>>(d,s,n); break;
            case 4: k_system_fence<<<1,1>>>(); k_add_f32_plain<<<blk,tpb>>>(d,s,n); break;
            }
        }
        CK(cudaDeviceSynchronize());

        double t0 = now_us();
        for (int i = 0; i < iters; i++) {
            switch (cases[c].kind) {
            case 0: k_add_f32_fence<<<blk,tpb>>>(d,s,n); break;
            case 1: k_add_f32_plain<<<blk,tpb>>>(d,s,n); break;
            case 2: k_add_f32_vol  <<<blk,tpb>>>(d,s,n); break;
            case 3: k_add_f32_gs   <<<blk_gs,tpb>>>(d,s,n); break;
            case 4: k_system_fence<<<1,1>>>(); k_add_f32_plain<<<blk,tpb>>>(d,s,n); break;
            }
        }
        CK(cudaDeviceSynchronize());
        double us = (now_us() - t0) / iters;

        /* 2 reads + 1 write per element */
        double gbs = (double)bytes * 3.0 / (us * 1e3);
        printf("  %-28s %9.1f us   %6.1f GB/s effective\n", cases[c].name, us, gbs);
    }

    CK(cudaFree(d)); CK(cudaFree(s));
    return 0;
}
