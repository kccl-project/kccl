/**
 * KCCL - test_bandwidth.c
 * Bandwidth benchmark for put/get primitives (CPU plugin, intra-process).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static void bench_put(kccl_plugin_ops_t* ops,
                       kccl_channel_t ch,
                       kccl_stream_t st,
                       size_t nbytes, int iters) {
    float* src = malloc(nbytes);
    float* dst = malloc(nbytes);
    memset(src, 1, nbytes);
    memset(dst, 0, nbytes);

    kccl_buffer_t lb = { .ptr=src, .size=nbytes, .dtype=KCCL_DTYPE_FLOAT32,
                         .count=nbytes/sizeof(float) };
    kccl_buffer_t rb = { .ptr=dst, .size=nbytes, .dtype=KCCL_DTYPE_FLOAT32,
                         .count=nbytes/sizeof(float) };

    /* Warmup */
    for (int i = 0; i < 5; i++)
        ops->put(ch, 0, &lb, &rb, nbytes, st);

    double t0 = now_us();
    for (int i = 0; i < iters; i++)
        ops->put(ch, 0, &lb, &rb, nbytes, st);
    double elapsed = now_us() - t0;

    double bw_gb = ((double)nbytes * iters) / elapsed / 1e3;  /* GB/s */
    printf("  PUT  %8zu KB  -> %8.2f GB/s  (%d iters, %.1f us/iter)\n",
           nbytes/1024, bw_gb, iters, elapsed/iters);

    free(src); free(dst);
}

static void bench_get(kccl_plugin_ops_t* ops,
                       kccl_channel_t ch,
                       kccl_stream_t st,
                       size_t nbytes, int iters) {
    float* src = malloc(nbytes);
    float* dst = malloc(nbytes);
    memset(src, 1, nbytes);
    memset(dst, 0, nbytes);

    kccl_buffer_t lb = { .ptr=dst, .size=nbytes, .dtype=KCCL_DTYPE_FLOAT32,
                         .count=nbytes/sizeof(float) };
    kccl_buffer_t rb = { .ptr=src, .size=nbytes, .dtype=KCCL_DTYPE_FLOAT32,
                         .count=nbytes/sizeof(float) };

    for (int i = 0; i < 5; i++)
        ops->get(ch, 0, &lb, &rb, nbytes, st);

    double t0 = now_us();
    for (int i = 0; i < iters; i++)
        ops->get(ch, 0, &lb, &rb, nbytes, st);
    double elapsed = now_us() - t0;

    double bw_gb = ((double)nbytes * iters) / elapsed / 1e3;
    printf("  GET  %8zu KB  -> %8.2f GB/s  (%d iters, %.1f us/iter)\n",
           nbytes/1024, bw_gb, iters, elapsed/iters);

    free(src); free(dst);
}

int main(void) {
    printf("\n=== KCCL Bandwidth Benchmark (CPU Plugin) ===\n\n");

    kccl_plugin_ops_t* ops = kccl_plugin_register();
    kccl_config_t cfg = {
        .device_type = KCCL_DEVICE_CPU, .device_id = 0,
        .preferred_transport = KCCL_TRANSPORT_INTRA_NODE,
    };
    ops->init(&cfg);

    kccl_channel_t ch;
    ops->channel_create(&ch, NULL, 0, KCCL_TRANSPORT_INTRA_NODE);
    kccl_stream_t st = (kccl_stream_t)calloc(1, 8);

    size_t sizes[]  = { 1024, 4096, 65536, 1048576, 16*1048576, 128*1048576 };
    int    iters[]  = { 10000, 5000, 1000,    200,        50,          20   };
    int    nsizes   = sizeof(sizes) / sizeof(sizes[0]);

    printf("  %-30s  %-12s  %s\n", "Operation / Size", "Bandwidth", "Timing");
    printf("  %s\n", "─────────────────────────────────────────────────────");

    for (int i = 0; i < nsizes; i++) bench_put(ops, ch, st, sizes[i], iters[i]);
    printf("\n");
    for (int i = 0; i < nsizes; i++) bench_get(ops, ch, st, sizes[i], iters[i]);

    free(st);
    ops->channel_destroy(ch);
    ops->finalize();

    printf("\n  Note: CPU memcpy baseline — GPU plugin will use GPUDirect P2P/RDMA\n\n");
    return 0;
}
