/**
 * KCCL - test_gpu_primitives.cu
 * Unit tests for all 8 primitives using the GPU plugin.
 * Single-rank, single-GPU (self-loopback) to verify GPU-path correctness.
 *
 * When MSCCL++ is disabled (default), the GPU plugin falls back to
 * cudaMemcpy for put/get/read/write and CUDA kernels for reduce.
 * Signal/wait use CPU atomics, matching the same interface as test_primitives.c.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cassert>
#include <cuda_runtime.h>

#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"

/* Extern from GPU plugin (directly linked, not dlopen) */
extern "C" kccl_plugin_ops_t* kccl_plugin_register(void);

/* ─────────────────────────────────────────────────────────────────────────── */
#define CUDA_CHECK(x)                                                           \
    do {                                                                        \
        cudaError_t _e = (x);                                                   \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                        \
                    cudaGetErrorString(_e), __FILE__, __LINE__);                \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#define TEST_PASS(name) printf("  [PASS] %s\n", name)
#define TEST_FAIL(name, msg) do { \
    printf("  [FAIL] %s: %s\n", name, msg); exit(1); } while(0)
#define CHECK(expr, name) do { \
    kccl_result_t _r = (expr); \
    if (_r != KCCL_SUCCESS) { \
        printf("  [FAIL] %s: %s\n", name, kccl_result_str(_r)); exit(1); \
    } } while(0)

#define NELEM  (256 * 1024)          /* 1 MB in float32 */
#define NBYTES (NELEM * sizeof(float))

static kccl_plugin_ops_t* ops = NULL;
static kccl_channel_t     ch  = NULL;

/* ─────────────────────────────────────────────────────────────────────────── */
/* Helpers */

static float* gpu_seq(size_t n) {
    float* h = (float*)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) h[i] = (float)i;
    float* d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    free(h);
    return d;
}

static float* gpu_fill(size_t n, float val) {
    float* h = (float*)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) h[i] = val;
    float* d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    free(h);
    return d;
}

static float* gpu_zeros(size_t n) {
    float* d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d, 0, n * sizeof(float)));
    /* cudaMemset is asynchronous on the legacy stream; the plugin issues its
     * copies on its own non-blocking stream, so make the zeroing visible
     * before a primitive is allowed to touch the buffer. */
    CUDA_CHECK(cudaDeviceSynchronize());
    return d;
}

static void d2h(float* dst, float* src, size_t n) {
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost));
}

/* ─────────────────────────────────────────────────────────────────────────── */
static void setup(void) {
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 1) {
        fprintf(stderr, "No CUDA device found — skipping GPU tests\n");
        exit(0);
    }
    CUDA_CHECK(cudaSetDevice(0));

    ops = kccl_plugin_register();
    assert(ops);

    kccl_config_t cfg = {};
    cfg.device_type         = KCCL_DEVICE_GPU;
    cfg.device_id           = 0;
    cfg.preferred_transport = KCCL_TRANSPORT_INTRA_NODE;
    cfg.max_buffer_size     = 256 * 1024 * 1024;
    cfg.num_threads         = 1;
    cfg.plugin_path         = NULL;
    assert(ops->init(&cfg) == KCCL_SUCCESS);

    /* Self-loopback channel; comm_h=NULL is safe when MSCCL++ is disabled */
    assert(ops->channel_create(&ch, NULL, 0, KCCL_TRANSPORT_INTRA_NODE)
           == KCCL_SUCCESS);
}

static void teardown(void) {
    if (ch) ops->channel_destroy(ch);
    ops->finalize();
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Test 1: PUT — push local GPU buffer to remote GPU buffer */
static void test_put(void) {
    float* src = gpu_seq(NELEM);
    float* dst = gpu_zeros(NELEM);

    kccl_buffer_t lb = { src, NBYTES, KCCL_DTYPE_FLOAT32, NELEM, NULL };
    kccl_buffer_t rb = { dst, NBYTES, KCCL_DTYPE_FLOAT32, NELEM, NULL };

    CHECK(ops->put(ch, 0, &lb, &rb, NBYTES, NULL), "put");
    CUDA_CHECK(cudaDeviceSynchronize());

    float* h = (float*)malloc(NBYTES);
    d2h(h, dst, NELEM);
    for (size_t i = 0; i < NELEM; i++) {
        if (h[i] != (float)i) TEST_FAIL("PUT", "data mismatch");
    }
    free(h);
    cudaFree(src); cudaFree(dst);
    TEST_PASS("PUT");
}

/* Test 2: GET — pull remote GPU buffer into local GPU buffer */
static void test_get(void) {
    float* remote = gpu_fill(NELEM, 7.0f);
    float* local  = gpu_zeros(NELEM);

    kccl_buffer_t lb = { local,  NBYTES, KCCL_DTYPE_FLOAT32, NELEM, NULL };
    kccl_buffer_t rb = { remote, NBYTES, KCCL_DTYPE_FLOAT32, NELEM, NULL };

    CHECK(ops->get(ch, 0, &lb, &rb, NBYTES, NULL), "get");
    CUDA_CHECK(cudaDeviceSynchronize());

    float* h = (float*)malloc(NBYTES);
    d2h(h, local, NELEM);
    for (size_t i = 0; i < NELEM; i++) {
        if (h[i] != 7.0f) TEST_FAIL("GET", "data mismatch");
    }
    free(h);
    cudaFree(remote); cudaFree(local);
    TEST_PASS("GET");
}

/* Test 3: SIGNAL + WAIT — CPU-atomic semaphore path */
static void test_signal_wait(void) {
    kccl_semaphore_t sem2;
    ops->sem_create(&sem2, NULL);

    uint64_t val = 0;
    ops->sem_get_value(sem2, &val);
    assert(val == 0);

    CHECK(ops->signal(ch, 0, sem2, NULL), "signal");
    ops->sem_get_value(sem2, &val);
    assert(val == 1);

    CHECK(ops->wait(ch, 0, sem2, 1, 1000000 /* 1 s */, NULL), "wait");

    for (int i = 0; i < 9; i++)
        ops->signal(ch, 0, sem2, NULL);
    ops->sem_get_value(sem2, &val);
    assert(val == 10);

    ops->sem_destroy(sem2);
    TEST_PASS("SIGNAL+WAIT");
}

/* Test 4: READ — byte-offset read from remote GPU buffer */
static void test_read(void) {
    float* remote = gpu_seq(NELEM);           /* [0, 1, 2, ... N-1] */
    float* local  = gpu_zeros(NELEM / 2);

    kccl_buffer_t lb = { local,  NBYTES/2, KCCL_DTYPE_FLOAT32, NELEM/2, NULL };
    kccl_buffer_t rb = { remote, NBYTES,   KCCL_DTYPE_FLOAT32, NELEM,   NULL };

    /* Read second half of remote into local */
    CHECK(ops->read(ch, 0, &lb, &rb, NBYTES/2, NBYTES/2, NULL), "read");
    CUDA_CHECK(cudaDeviceSynchronize());

    float* h = (float*)malloc(NBYTES / 2);
    d2h(h, local, NELEM / 2);
    for (size_t i = 0; i < NELEM / 2; i++) {
        float expected = (float)(i + NELEM / 2);
        if (h[i] != expected) TEST_FAIL("READ", "data mismatch");
    }
    free(h);
    cudaFree(remote); cudaFree(local);
    TEST_PASS("READ");
}

/* Test 5: WRITE — byte-offset write into remote GPU buffer */
static void test_write(void) {
    float* local  = (float*)malloc(NBYTES / 2);
    for (size_t i = 0; i < NELEM / 2; i++) local[i] = (float)(i + 100);
    float* dlocal;
    CUDA_CHECK(cudaMalloc(&dlocal, NBYTES / 2));
    CUDA_CHECK(cudaMemcpy(dlocal, local, NBYTES/2, cudaMemcpyHostToDevice));
    free(local);

    float* remote = gpu_zeros(NELEM);

    kccl_buffer_t lb = { dlocal, NBYTES/2, KCCL_DTYPE_FLOAT32, NELEM/2, NULL };
    kccl_buffer_t rb = { remote, NBYTES,   KCCL_DTYPE_FLOAT32, NELEM,   NULL };

    /* Write local into second half of remote */
    CHECK(ops->write(ch, 0, &lb, &rb, NBYTES/2, NBYTES/2, NULL), "write");
    CUDA_CHECK(cudaDeviceSynchronize());

    float* h = (float*)malloc(NBYTES);
    d2h(h, remote, NELEM);
    for (size_t i = 0; i < NELEM / 2; i++) {
        float expected = (float)(i + 100);
        if (h[i + NELEM/2] != expected) TEST_FAIL("WRITE", "data mismatch");
    }
    free(h);
    cudaFree(dlocal); cudaFree(remote);
    TEST_PASS("WRITE");
}

/* Test 6: REDUCE — GPU CUDA kernel path (device memory → kernel dispatch) */
static void test_reduce(void) {
    /* SUM: dst[i] = i, src[i] = 1.0 → dst[i] = i+1 */
    float* dst = gpu_seq(NELEM);
    float* src = gpu_fill(NELEM, 1.0f);

    kccl_buffer_t db = { dst, NBYTES, KCCL_DTYPE_FLOAT32, NELEM, NULL };
    kccl_buffer_t sb = { src, NBYTES, KCCL_DTYPE_FLOAT32, NELEM, NULL };

    CHECK(ops->reduce(ch, 0, &db, &sb, NELEM, KCCL_DTYPE_FLOAT32,
                      KCCL_REDUCE_SUM, NULL), "reduce_sum");
    CUDA_CHECK(cudaDeviceSynchronize());

    float* h = (float*)malloc(NBYTES);
    d2h(h, dst, NELEM);
    for (size_t i = 0; i < NELEM; i++) {
        if (fabsf(h[i] - ((float)i + 1.0f)) > 1e-4f)
            TEST_FAIL("REDUCE_SUM", "mismatch");
    }

    /* MAX: dst[i] = i+1, src[i] = 0.5 → max(i+1, 0.5) = i+1 */
    float* htmp = (float*)malloc(NBYTES);
    for (size_t i = 0; i < NELEM; i++) htmp[i] = (float)i + 1.0f;
    CUDA_CHECK(cudaMemcpy(dst, htmp, NBYTES, cudaMemcpyHostToDevice));
    for (size_t i = 0; i < NELEM; i++) htmp[i] = 0.5f;
    CUDA_CHECK(cudaMemcpy(src, htmp, NBYTES, cudaMemcpyHostToDevice));
    free(htmp);

    CHECK(ops->reduce(ch, 0, &db, &sb, NELEM, KCCL_DTYPE_FLOAT32,
                      KCCL_REDUCE_MAX, NULL), "reduce_max");
    CUDA_CHECK(cudaDeviceSynchronize());

    d2h(h, dst, NELEM);
    for (size_t i = 0; i < NELEM; i++) {
        float expected = fmaxf((float)i + 1.0f, 0.5f);
        if (fabsf(h[i] - expected) > 1e-4f)
            TEST_FAIL("REDUCE_MAX", "mismatch");
    }
    free(h);
    cudaFree(dst); cudaFree(src);
    TEST_PASS("REDUCE (SUM, MAX)");
}

/* Test 7: BROADCAST — single-rank broadcast: data must be unchanged */
static void test_broadcast(void) {
    float* buf = gpu_seq(NELEM);

    kccl_buffer_t b = { buf, NBYTES, KCCL_DTYPE_FLOAT32, NELEM, NULL };

    CHECK(ops->broadcast(ch, 0, &b, NELEM, KCCL_DTYPE_FLOAT32, NULL), "broadcast");
    CUDA_CHECK(cudaDeviceSynchronize());

    float* h = (float*)malloc(NBYTES);
    d2h(h, buf, NELEM);
    for (size_t i = 0; i < NELEM; i++) {
        if (fabsf(h[i] - (float)i) > 1e-4f) TEST_FAIL("BROADCAST", "data corrupted");
    }
    free(h);
    cudaFree(buf);
    TEST_PASS("BROADCAST");
}

/* Test 8: WAIT timeout — semaphore that never fires */
static void test_wait_timeout(void) {
    kccl_semaphore_t sem2;
    ops->sem_create(&sem2, NULL);

    kccl_result_t r = ops->wait(ch, 0, sem2, 99, 10000 /* 10 ms */, NULL);
    if (r != KCCL_ERR_TIMEOUT) TEST_FAIL("WAIT_TIMEOUT", "expected KCCL_ERR_TIMEOUT");

    ops->sem_destroy(sem2);
    TEST_PASS("WAIT_TIMEOUT");
}

/* ─────────────────────────────────────────────────────────────────────────── */
int main(void) {
    printf("\n=== KCCL Primitive Tests (GPU Plugin) ===\n\n");

    setup();

    test_put();
    test_get();
    test_signal_wait();
    test_read();
    test_write();
    test_reduce();
    test_broadcast();
    test_wait_timeout();

    teardown();

    printf("\n  All 8 primitive tests PASSED\n\n");
    return 0;
}
