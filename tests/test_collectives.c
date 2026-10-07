/**
 * KCCL - test_collectives.c
 * Tests for high-level collective operations (single-rank, correctness only).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#include "kccl/kccl.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define NELEM  (64 * 1024)
#define NBYTES (NELEM * sizeof(float))

#define CHECK(expr) do { \
    kccl_result_t _r = (expr); \
    if (_r != KCCL_SUCCESS) { \
        fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, kccl_result_str(_r)); \
        exit(1); \
    } } while(0)

#define PASS(name) printf("  [PASS] %s\n", name)

static kccl_comm_t   comm   = NULL;
static kccl_stream_t stream = NULL;

static void setup(void) {
    kccl_plugin_ops_t* ops = kccl_plugin_register();

    kccl_config_t cfg = {
        .device_type        = KCCL_DEVICE_CPU,
        .device_id          = 0,
        .preferred_transport= KCCL_TRANSPORT_INTRA_NODE,
        .max_buffer_size    = 64 * 1024 * 1024,
        .num_threads        = 1,
    };

    CHECK(kccl_init(&cfg));
    CHECK(kccl_comm_create(&comm, 1 /*nranks*/, 0 /*rank*/, ops, &cfg));
    CHECK(kccl_stream_create(&stream, comm));
}

static void teardown(void) {
    kccl_stream_destroy(stream);
    kccl_comm_destroy(comm);
    kccl_finalize();
}

/* ─────────────────────────────────────────────────────────────────────────── */
static void test_allreduce_sum(void) {
    float* send = malloc(NBYTES);
    float* recv = malloc(NBYTES);
    for (size_t i = 0; i < NELEM; i++) send[i] = (float)i;

    CHECK(kccl_allreduce(send, recv, NELEM, KCCL_DTYPE_FLOAT32,
                         KCCL_REDUCE_SUM, comm, stream));

    /* 1 rank: recv == send */
    for (size_t i = 0; i < NELEM; i++) {
        if (recv[i] != send[i]) {
            fprintf(stderr, "AllReduce mismatch at %zu: %f vs %f\n",
                    i, recv[i], send[i]);
            exit(1);
        }
    }
    free(send); free(recv);
    PASS("AllReduce SUM (nranks=1)");
}

static void test_allreduce_inplace(void) {
    float* buf = malloc(NBYTES);
    for (size_t i = 0; i < NELEM; i++) buf[i] = (float)(i + 1);

    CHECK(kccl_allreduce(buf, buf, NELEM, KCCL_DTYPE_FLOAT32,
                         KCCL_REDUCE_MAX, comm, stream));

    for (size_t i = 0; i < NELEM; i++) {
        if (buf[i] != (float)(i + 1)) {
            fprintf(stderr, "AllReduce in-place mismatch at %zu\n", i);
            exit(1);
        }
    }
    free(buf);
    PASS("AllReduce MAX in-place");
}

static void test_allgather(void) {
    float* send = malloc(NBYTES);
    float* recv = calloc(1, NBYTES);   /* nranks=1, so same size */
    for (size_t i = 0; i < NELEM; i++) send[i] = (float)i;

    CHECK(kccl_allgather(send, recv, NELEM, KCCL_DTYPE_FLOAT32, comm, stream));

    for (size_t i = 0; i < NELEM; i++) {
        if (recv[i] != send[i]) {
            fprintf(stderr, "AllGather mismatch at %zu\n", i);
            exit(1);
        }
    }
    free(send); free(recv);
    PASS("AllGather (nranks=1)");
}

static void test_broadcast(void) {
    float* buf = malloc(NBYTES);
    for (size_t i = 0; i < NELEM; i++) buf[i] = (float)(i * 3);

    CHECK(kccl_broadcast(buf, NELEM, KCCL_DTYPE_FLOAT32, 0 /*root*/, comm, stream));

    for (size_t i = 0; i < NELEM; i++) {
        if (buf[i] != (float)(i * 3)) {
            fprintf(stderr, "Broadcast corruption at %zu\n", i);
            exit(1);
        }
    }
    free(buf);
    PASS("Broadcast (nranks=1)");
}

static void test_reduce(void) {
    float* send = malloc(NBYTES);
    float* recv = calloc(1, NBYTES);
    for (size_t i = 0; i < NELEM; i++) send[i] = (float)(i + 1);

    CHECK(kccl_reduce(send, recv, NELEM, KCCL_DTYPE_FLOAT32,
                      KCCL_REDUCE_SUM, 0 /*root*/, comm, stream));

    for (size_t i = 0; i < NELEM; i++) {
        if (recv[i] != send[i]) {
            fprintf(stderr, "Reduce mismatch at %zu: %f vs %f\n",
                    i, recv[i], send[i]);
            exit(1);
        }
    }
    free(send); free(recv);
    PASS("Reduce SUM to root=0 (nranks=1)");
}

static void test_reducescatter(void) {
    size_t n     = NELEM;
    float* send  = malloc(n * sizeof(float));
    float* recv  = malloc(n * sizeof(float));   /* nranks=1: recv has n elements */
    for (size_t i = 0; i < n; i++) send[i] = (float)i;

    CHECK(kccl_reducescatter(send, recv, n, KCCL_DTYPE_FLOAT32,
                             KCCL_REDUCE_SUM, comm, stream));

    for (size_t i = 0; i < n; i++) {
        if (recv[i] != send[i]) {
            fprintf(stderr, "ReduceScatter mismatch at %zu\n", i);
            exit(1);
        }
    }
    free(send); free(recv);
    PASS("ReduceScatter SUM (nranks=1)");
}

static void test_barrier(void) {
    CHECK(kccl_barrier(comm, stream));
    PASS("Barrier (nranks=1)");
}

/* Test version and result string helpers */
static void test_meta(void) {
    const char* ver = kccl_version();
    assert(ver != NULL && ver[0] != '\0');
    printf("  [INFO] KCCL version: %s\n", ver);

    assert(strcmp(kccl_result_str(KCCL_SUCCESS), "KCCL_SUCCESS") == 0);
    PASS("Meta (version, result_str)");
}

/* ─────────────────────────────────────────────────────────────────────────── */
int main(void) {
    printf("\n=== KCCL Collective Tests (CPU Plugin, nranks=1) ===\n\n");

    setup();

    test_meta();
    test_allreduce_sum();
    test_allreduce_inplace();
    test_allgather();
    test_broadcast();
    test_reduce();
    test_reducescatter();
    test_barrier();

    teardown();

    printf("\n  All collective tests PASSED\n\n");
    return 0;
}
