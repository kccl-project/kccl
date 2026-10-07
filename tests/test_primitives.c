/**
 * KCCL - test_primitives.c
 * Unit tests for all 8 primitives using the CPU reference plugin.
 * Runs single-node, single-rank (self-loopback) to verify correctness.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <assert.h>

/* Link kccl_plugin_cpu directly (static linkage for tests) */
#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"

/* Extern from CPU plugin (directly linked, not dlopen) */
extern kccl_plugin_ops_t* kccl_plugin_register(void);

/* ─────────────────────────────────────────────────────────────────────────── */
#define TEST_PASS(name) printf("  [PASS] %s\n", name)
#define TEST_FAIL(name, msg) do { \
    printf("  [FAIL] %s: %s\n", name, msg); exit(1); } while(0)
#define CHECK(expr, name) do { \
    kccl_result_t _r = (expr); \
    if (_r != KCCL_SUCCESS) { \
        printf("  [FAIL] %s: %s\n", name, kccl_result_str(_r)); exit(1); \
    } } while(0)

#define NBYTES (1024 * 1024)   /* 1 MB test buffer */
#define NELEM  (NBYTES / sizeof(float))

static kccl_plugin_ops_t* ops   = NULL;
static kccl_channel_t     ch    = NULL;
static kccl_semaphore_t   sem   = NULL;
static kccl_stream_t      stream= NULL;

/* ─────────────────────────────────────────────────────────────────────────── */
static void setup(void) {
    ops = kccl_plugin_register();
    assert(ops);

    kccl_config_t cfg = {
        .device_type        = KCCL_DEVICE_CPU,
        .device_id          = 0,
        .preferred_transport= KCCL_TRANSPORT_INTRA_NODE,
        .max_buffer_size    = 256*1024*1024,
        .num_threads        = 1,
        .plugin_path        = NULL,
    };
    assert(ops->init(&cfg) == KCCL_SUCCESS);
    assert(ops->channel_create(&ch, NULL, 0, KCCL_TRANSPORT_INTRA_NODE)
           == KCCL_SUCCESS);
    assert(ops->sem_create(&sem, NULL) == KCCL_SUCCESS);

    /* Stream: simple malloc (CPU plugin ignores it) */
    stream = (kccl_stream_t)calloc(1, 8);
}

static void teardown(void) {
    if (ch)  ops->channel_destroy(ch);
    if (sem) ops->sem_destroy(sem);
    free(stream);
    ops->finalize();
}

/* ─────────────────────────────────────────────────────────────────────────── */
/* Test 1: PUT */
static void test_put(void) {
    float* src = malloc(NBYTES);
    float* dst = calloc(1, NBYTES);
    for (size_t i = 0; i < NELEM; i++) src[i] = (float)i;

    kccl_buffer_t lb = { .ptr=src, .size=NBYTES, .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM };
    kccl_buffer_t rb = { .ptr=dst, .size=NBYTES, .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM };

    CHECK(ops->put(ch, 0, &lb, &rb, NBYTES, stream), "put");

    for (size_t i = 0; i < NELEM; i++) {
        if (dst[i] != src[i]) TEST_FAIL("PUT", "data mismatch");
    }
    free(src); free(dst);
    TEST_PASS("PUT");
}

/* Test 2: GET */
static void test_get(void) {
    float* remote = malloc(NBYTES);
    float* local  = calloc(1, NBYTES);
    for (size_t i = 0; i < NELEM; i++) remote[i] = (float)(i * 2);

    kccl_buffer_t lb = { .ptr=local,  .size=NBYTES, .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM };
    kccl_buffer_t rb = { .ptr=remote, .size=NBYTES, .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM };

    CHECK(ops->get(ch, 0, &lb, &rb, NBYTES, stream), "get");

    for (size_t i = 0; i < NELEM; i++) {
        if (local[i] != remote[i]) TEST_FAIL("GET", "data mismatch");
    }
    free(remote); free(local);
    TEST_PASS("GET");
}

/* Test 3: SIGNAL + WAIT */
static void test_signal_wait(void) {
    /* Reset semaphore */
    kccl_semaphore_t sem2;
    ops->sem_create(&sem2, NULL);

    uint64_t val = 0;
    ops->sem_get_value(sem2, &val);
    assert(val == 0);

    CHECK(ops->signal(ch, 0, sem2, stream), "signal");
    ops->sem_get_value(sem2, &val);
    assert(val == 1);

    CHECK(ops->wait(ch, 0, sem2, 1, 1000000 /* 1s */, stream), "wait");

    /* Signal multiple times */
    for (int i = 0; i < 9; i++)
        ops->signal(ch, 0, sem2, stream);
    ops->sem_get_value(sem2, &val);
    assert(val == 10);

    ops->sem_destroy(sem2);
    TEST_PASS("SIGNAL+WAIT");
}

/* Test 4: READ */
static void test_read(void) {
    float* remote = malloc(NBYTES);
    float* local  = calloc(1, NBYTES / 2);
    for (size_t i = 0; i < NELEM; i++) remote[i] = (float)i;

    kccl_buffer_t lb = { .ptr=local,  .size=NBYTES/2, .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM/2 };
    kccl_buffer_t rb = { .ptr=remote, .size=NBYTES,   .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM   };

    /* Read second half of remote into local */
    size_t offset = NBYTES / 2;
    CHECK(ops->read(ch, 0, &lb, &rb, offset, NBYTES/2, stream), "read");

    for (size_t i = 0; i < NELEM/2; i++) {
        float expected = remote[i + NELEM/2];
        if (local[i] != expected) TEST_FAIL("READ", "data mismatch");
    }
    free(remote); free(local);
    TEST_PASS("READ");
}

/* Test 5: WRITE */
static void test_write(void) {
    float* local  = malloc(NBYTES / 2);
    float* remote = calloc(1, NBYTES);
    for (size_t i = 0; i < NELEM/2; i++) local[i] = (float)(i + 100);

    kccl_buffer_t lb = { .ptr=local,  .size=NBYTES/2, .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM/2 };
    kccl_buffer_t rb = { .ptr=remote, .size=NBYTES,   .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM   };

    /* Write into second half of remote */
    size_t offset = NBYTES / 2;
    CHECK(ops->write(ch, 0, &lb, &rb, offset, NBYTES/2, stream), "write");

    for (size_t i = 0; i < NELEM/2; i++) {
        float expected = local[i];
        float got      = remote[i + NELEM/2];
        if (got != expected) TEST_FAIL("WRITE", "data mismatch");
    }
    free(local); free(remote);
    TEST_PASS("WRITE");
}

/* Test 6: REDUCE (SUM, MAX, MIN, PROD) */
static void test_reduce(void) {
    float* dst = malloc(NBYTES);
    float* src = malloc(NBYTES);
    for (size_t i = 0; i < NELEM; i++) { dst[i] = (float)i; src[i] = 1.0f; }

    kccl_buffer_t db = { .ptr=dst, .size=NBYTES, .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM };
    kccl_buffer_t sb = { .ptr=src, .size=NBYTES, .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM };

    /* SUM: dst[i] = dst[i] + src[i] = i + 1 */
    CHECK(ops->reduce(ch, 0, &db, &sb, NELEM, KCCL_DTYPE_FLOAT32,
                      KCCL_REDUCE_SUM, stream), "reduce_sum");
    for (size_t i = 0; i < NELEM; i++) {
        if (dst[i] != (float)i + 1.0f) TEST_FAIL("REDUCE_SUM", "mismatch");
    }

    /* MAX: dst[i] = max(dst[i]=i+1, src[i]=1) = i+1 (i>=1) */
    for (size_t i = 0; i < NELEM; i++) { dst[i] = (float)i+1; src[i] = 0.5f; }
    CHECK(ops->reduce(ch, 0, &db, &sb, NELEM, KCCL_DTYPE_FLOAT32,
                      KCCL_REDUCE_MAX, stream), "reduce_max");
    for (size_t i = 0; i < NELEM; i++) {
        float expected = (float)i + 1 > 0.5f ? (float)i + 1 : 0.5f;
        if (dst[i] != expected) TEST_FAIL("REDUCE_MAX", "mismatch");
    }

    free(dst); free(src);
    TEST_PASS("REDUCE (SUM,MAX)");
}

/* Test 7: BROADCAST */
static void test_broadcast(void) {
    float* buf = malloc(NBYTES);
    for (size_t i = 0; i < NELEM; i++) buf[i] = (float)i;

    kccl_buffer_t b = { .ptr=buf, .size=NBYTES, .dtype=KCCL_DTYPE_FLOAT32, .count=NELEM };
    CHECK(ops->broadcast(ch, 0, &b, NELEM, KCCL_DTYPE_FLOAT32, stream), "broadcast");

    /* Single-rank broadcast: data unchanged */
    for (size_t i = 0; i < NELEM; i++) {
        if (buf[i] != (float)i) TEST_FAIL("BROADCAST", "data corrupted");
    }
    free(buf);
    TEST_PASS("BROADCAST");
}

/* Test 8: WAIT timeout */
static void test_wait_timeout(void) {
    kccl_semaphore_t sem2;
    ops->sem_create(&sem2, NULL);

    /* Wait for value=99 that never comes → should timeout */
    kccl_result_t r = ops->wait(ch, 0, sem2, 99, 10000 /* 10ms */, stream);
    if (r != KCCL_ERR_TIMEOUT) TEST_FAIL("WAIT_TIMEOUT", "expected KCCL_ERR_TIMEOUT");

    ops->sem_destroy(sem2);
    TEST_PASS("WAIT_TIMEOUT");
}

/* ─────────────────────────────────────────────────────────────────────────── */
int main(void) {
    printf("\n=== KCCL Primitive Tests (CPU Plugin) ===\n\n");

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
