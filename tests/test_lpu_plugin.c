/**
 * test_lpu_plugin.c - collectives on the LPU plugin, one thread per rank, with
 * one LPU per rank and with all ranks on LPU 0, plus refusals and access
 * checks.  --reduce, --contract and --min-devices state what the run must see.
 */

#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kccl/kccl.h"
#include "kccl_plugin_lpu_ext.h"
#include "kccl_test_half.h"

#define MAX_RANKS     8
#define ROW           512u
#define RECV_BYTES    (8u << 20)   /* registered; >= kccl_allreduce_direct_reserve() */
#define SEND_BYTES    (4u << 20)
#define OUT_BYTES     (4u << 20)
#define SCRATCH_BYTES (8u << 20)

static int g_n, g_same_dev;
static int g_hw_contract, g_kernel;
static pthread_barrier_t g_bar;
static char g_slot[MAX_RANKS][64];
static atomic_int g_failures;

#define FAIL(rank, ...)                                                            \
    do {                                                                           \
        fprintf(stderr, "  [FAIL] nranks=%d%s rank=%d: ", g_n,                     \
                g_same_dev ? " (one LPU)" : "", (rank));                           \
        fprintf(stderr, __VA_ARGS__);                                              \
        fputc('\n', stderr);                                                       \
        atomic_fetch_add(&g_failures, 1);                                          \
    } while (0)

#define EXPECT(rank, cond, ...) do { if (!(cond)) FAIL(rank, __VA_ARGS__); } while (0)

static kccl_result_t thread_allgather(void* ctx, const void* local, void* all,
                                      size_t elem_size, int nranks, int rank) {
    (void)ctx;
    memcpy(g_slot[rank], local, elem_size);
    pthread_barrier_wait(&g_bar);
    for (int i = 0; i < nranks; i++)
        memcpy((char*)all + (size_t)i * elem_size, g_slot[i], elem_size);
    pthread_barrier_wait(&g_bar);
    return KCCL_SUCCESS;
}

static void enc(void* host, size_t i, kccl_dtype_t dt, int v) {
    switch (dt) {
        case KCCL_DTYPE_INT32:    ((int32_t*)host)[i]  = v;                        break;
        case KCCL_DTYPE_FLOAT16:  ((uint16_t*)host)[i] = kccl_test_f2h((float)v);  break;
        case KCCL_DTYPE_BFLOAT16: ((uint16_t*)host)[i] = kccl_test_f2bf((float)v); break;
        case KCCL_DTYPE_FLOAT32:  ((float*)host)[i]    = (float)v;                 break;
        default:                  break;
    }
}

static double dec(const void* host, size_t i, kccl_dtype_t dt) {
    switch (dt) {
        case KCCL_DTYPE_INT32:    return ((const int32_t*)host)[i];
        case KCCL_DTYPE_FLOAT16:  return kccl_test_h2f(((const uint16_t*)host)[i]);
        case KCCL_DTYPE_BFLOAT16: return kccl_test_bf2f(((const uint16_t*)host)[i]);
        case KCCL_DTYPE_FLOAT32:  return ((const float*)host)[i];
        default:                  return 0;
    }
}

/* Operands small enough that every result is exact in fp16 and bf16, so the
 * reduction order of the schedule does not matter.  The PROD operands do not
 * repeat with a short period, so a result at the wrong offset shows. */
static int val(kccl_reduce_op_t op, int rank, size_t i) {
    if (op == KCCL_REDUCE_PROD)
        return (i * 7 + (size_t)rank * 3) % 11 == 0 ? 2 : (i + (size_t)rank) % 5 == 0 ? -1 : 1;
    return (int)((i * 7 + (size_t)rank * 3) % 11) - 5;
}

static double expect(kccl_reduce_op_t op, int n, size_t i) {
    double acc = val(op, 0, i);
    for (int r = 1; r < n; r++) {
        const double v = val(op, r, i);
        acc = op == KCCL_REDUCE_PROD ? acc * v
            : op == KCCL_REDUCE_MAX  ? (v > acc ? v : acc)
            : op == KCCL_REDUCE_MIN  ? (v < acc ? v : acc) : acc + v;
    }
    return acc;
}

static const char* dt_name(kccl_dtype_t dt) {
    return dt == KCCL_DTYPE_FLOAT16 ? "fp16" : dt == KCCL_DTYPE_BFLOAT16 ? "bf16"
         : dt == KCCL_DTYPE_FLOAT32 ? "fp32" : "int32";
}

typedef struct {
    int         rank;
    kccl_comm_t comm;
    void       *recv, *send, *out;     /* LPU buffers */
    uint8_t    *h, *h2;                /* host staging, SEND_BYTES each */
} rank_ctx_t;

static void sentinel(void* dev, size_t bytes, uint8_t* h) {
    memset(h, 0x7f, bytes);
    kccl_lpu_memcpy_h2d(dev, 0, h, bytes);
}

static void check_allreduce(rank_ctx_t* c, kccl_dtype_t dt, kccl_reduce_op_t op,
                            size_t bytes, int inplace) {
    const size_t esz = kccl_dtype_size(dt), cnt = bytes / esz;
    for (size_t i = 0; i < cnt; i++) enc(c->h, i, dt, val(op, c->rank, i));
    if (!inplace) sentinel(c->recv, bytes, c->h2);
    void* src = inplace ? c->recv : c->send;
    kccl_lpu_memcpy_h2d(src, 0, c->h, bytes);

    kccl_result_t r = kccl_allreduce(src, c->recv, cnt, dt, op, c->comm, NULL);
    if (r != KCCL_SUCCESS) {
        FAIL(c->rank, "allreduce %s op=%d %zu B %s: %s", dt_name(dt), (int)op, bytes,
             inplace ? "in-place" : "out-of-place", kccl_result_str(r));
        return;
    }
    kccl_lpu_memcpy_d2h(c->h, c->recv, 0, bytes);
    for (size_t i = 0; i < cnt; i++) {
        if (dec(c->h, i, dt) != expect(op, g_n, i)) {
            FAIL(c->rank, "allreduce %s op=%d %zu B %s: element %zu is %g, want %g",
                 dt_name(dt), (int)op, bytes, inplace ? "in-place" : "out-of-place",
                 i, dec(c->h, i, dt), expect(op, g_n, i));
            return;
        }
    }
}

/* Operands in [1, 2) with every mantissa bit in use, so that about half of
 * the additions round, ties included — which the small integers above never
 * do. */
static uint16_t frac16(kccl_dtype_t dt, int rank, size_t i) {
    const uint32_t h = (uint32_t)i * 2654435761u + (uint32_t)rank * 40503u;
    return dt == KCCL_DTYPE_FLOAT16 ? (uint16_t)(0x3C00u + (h >> 7) % 0x400u)
                                    : (uint16_t)(0x3F80u + (h >> 7) % 0x80u);
}

static uint16_t* g_bits[MAX_RANKS];

/* Every rank must return the same bits, whatever order its schedule adds in;
 * with two ranks each sum is also one addition, rounded to nearest even. */
static void check_same_bits(rank_ctx_t* c, kccl_dtype_t dt, size_t bytes) {
    const size_t cnt = bytes / 2;
    uint16_t* h = (uint16_t*)c->h;
    for (size_t i = 0; i < cnt; i++) h[i] = frac16(dt, c->rank, i);
    kccl_lpu_memcpy_h2d(c->send, 0, h, bytes);
    sentinel(c->recv, bytes, c->h2);
    kccl_result_t r = kccl_allreduce(c->send, c->recv, cnt, dt, KCCL_REDUCE_SUM, c->comm, NULL);
    if (r != KCCL_SUCCESS)
        FAIL(c->rank, "rounded allreduce %s %zu B: %s", dt_name(dt), bytes, kccl_result_str(r));
    kccl_lpu_memcpy_d2h(g_bits[c->rank], c->recv, 0, bytes);
    pthread_barrier_wait(&g_bar);
    for (int p = 1; c->rank == 0 && p < g_n; p++) {
        for (size_t i = 0; i < cnt; i++) {
            if (g_bits[p][i] != g_bits[0][i]) {
                FAIL(0, "rounded allreduce %s %zu B: ranks 0 and %d differ at element %zu "
                     "(%#06x, %#06x)", dt_name(dt), bytes, p, i, g_bits[0][i], g_bits[p][i]);
                break;
            }
        }
    }
    for (size_t i = 0; c->rank == 0 && g_n == 2 && i < cnt; i++) {
        const uint16_t a = frac16(dt, 0, i), b = frac16(dt, 1, i);
        const uint16_t want = dt == KCCL_DTYPE_FLOAT16
            ? kccl_test_f2h(kccl_test_h2f(a) + kccl_test_h2f(b))
            : kccl_test_f2bf(kccl_test_bf2f(a) + kccl_test_bf2f(b));
        if (g_bits[0][i] != want) {
            FAIL(0, "rounded allreduce %s %zu B: element %zu is %#06x, want %#06x",
                 dt_name(dt), bytes, i, g_bits[0][i], want);
            break;
        }
    }
    pthread_barrier_wait(&g_bar);
}

static void test_allreduce(rank_ctx_t* c) {
    /* With the default caps 512, 2560 and 66048 B are one-shot, 524800 B is
     * two-shot at N=3,4, 1049088 B (2049 rows) one-shot at N=2 and ring above,
     * and 3 MiB ring everywhere; under _ring, 2560 B leaves chunks short or
     * empty once rounded to rows.  On sim or hw, the 3 MiB ring chunks and the
     * 2049-row one-shot take several 1024-row launches per reduce. */
    static const size_t small[] = { ROW, 2560, 66048 };
    static const size_t large[] = { 524800, 1049088, 3u << 20 };
    static const struct { kccl_dtype_t dt; kccl_reduce_op_t op; } types[] = {
        { KCCL_DTYPE_FLOAT16,  KCCL_REDUCE_SUM  },
        { KCCL_DTYPE_BFLOAT16, KCCL_REDUCE_SUM  },
        { KCCL_DTYPE_FLOAT16,  KCCL_REDUCE_PROD },
        { KCCL_DTYPE_BFLOAT16, KCCL_REDUCE_PROD },
    };
    /* Only a host reduce takes these. */
    static const struct { kccl_dtype_t dt; kccl_reduce_op_t op; } host_types[] = {
        { KCCL_DTYPE_FLOAT32,  KCCL_REDUCE_SUM },
        { KCCL_DTYPE_INT32,    KCCL_REDUCE_SUM },
        { KCCL_DTYPE_FLOAT16,  KCCL_REDUCE_MAX },
        { KCCL_DTYPE_BFLOAT16, KCCL_REDUCE_MIN },
    };
    for (int inplace = 0; inplace < 2; inplace++) {
        for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++)
            for (size_t s = 0; s < sizeof(small) / sizeof(small[0]); s++)
                check_allreduce(c, types[t].dt, types[t].op, small[s], inplace);
        for (size_t s = 0; s < sizeof(large) / sizeof(large[0]); s++) {
            check_allreduce(c, KCCL_DTYPE_FLOAT16, KCCL_REDUCE_SUM, large[s], inplace);
            check_allreduce(c, KCCL_DTYPE_BFLOAT16, KCCL_REDUCE_SUM, large[s], inplace);
        }
        if (!g_hw_contract)
            for (size_t t = 0; t < sizeof(host_types) / sizeof(host_types[0]); t++)
                for (size_t s = 0; s < sizeof(small) / sizeof(small[0]); s++)
                    check_allreduce(c, host_types[t].dt, host_types[t].op, small[s], inplace);
    }
    check_allreduce(c, KCCL_DTYPE_FLOAT16, KCCL_REDUCE_PROD, 3u << 20, 0);
    if (g_n > 1) {
        static const size_t bits_sizes[] = { ROW, 66048, 524800 };
        for (size_t s = 0; s < sizeof(bits_sizes) / sizeof(bits_sizes[0]); s++) {
            check_same_bits(c, KCCL_DTYPE_FLOAT16, bits_sizes[s]);
            check_same_bits(c, KCCL_DTYPE_BFLOAT16, bits_sizes[s]);
        }
    }
}

static int val_ag(int rank, size_t i) { return (int)((size_t)rank * 13 + i) % 251 - 125; }

static void test_allgather(rank_ctx_t* c) {
    static const size_t chunks[] = { ROW, 4096, 65536 };
    const kccl_dtype_t dt = KCCL_DTYPE_FLOAT16;
    for (size_t k = 0; k < sizeof(chunks) / sizeof(chunks[0]); k++) {
        for (int inplace = 0; inplace < 2; inplace++) {
            const size_t cb = chunks[k], cnt = cb / 2;
            sentinel(c->recv, (size_t)g_n * cb, c->h2);
            for (size_t i = 0; i < cnt; i++) enc(c->h, i, dt, val_ag(c->rank, i));
            void* src = inplace ? kccl_lpu_ptr(c->recv, (size_t)c->rank * cb) : c->send;
            kccl_lpu_memcpy_h2d(src, 0, c->h, cb);
            kccl_result_t r = kccl_allgather(src, c->recv, cnt, dt, c->comm, NULL);
            if (r != KCCL_SUCCESS) {
                FAIL(c->rank, "allgather %zu B/rank: %s", cb, kccl_result_str(r));
                continue;
            }
            kccl_lpu_memcpy_d2h(c->h, c->recv, 0, (size_t)g_n * cb);
            for (int p = 0; p < g_n; p++) {
                for (size_t i = 0; i < cnt; i++) {
                    if (dec(c->h, (size_t)p * cnt + i, dt) != val_ag(p, i)) {
                        FAIL(c->rank, "allgather %zu B/rank %s: slot %d element %zu wrong", cb,
                             inplace ? "in-place" : "out-of-place", p, i);
                        p = g_n;
                        break;
                    }
                }
            }
        }
    }
}

static void test_reducescatter(rank_ctx_t* c) {
    static const size_t chunks[] = { ROW, 4096, 65536 };
    const kccl_dtype_t dt = KCCL_DTYPE_BFLOAT16;
    for (size_t k = 0; k < sizeof(chunks) / sizeof(chunks[0]); k++) {
        const size_t cb = chunks[k], cnt = cb / 2;
        for (size_t i = 0; i < (size_t)g_n * cnt; i++)
            enc(c->h, i, dt, val(KCCL_REDUCE_SUM, c->rank, i));
        kccl_lpu_memcpy_h2d(c->send, 0, c->h, (size_t)g_n * cb);
        sentinel(c->out, cb, c->h2);
        kccl_result_t r = kccl_reducescatter(c->send, c->out, cnt, dt, KCCL_REDUCE_SUM,
                                             c->comm, NULL);
        if (r != KCCL_SUCCESS) {
            FAIL(c->rank, "reducescatter %zu B/rank: %s", cb, kccl_result_str(r));
            continue;
        }
        kccl_lpu_memcpy_d2h(c->h, c->out, 0, cb);
        for (size_t i = 0; i < cnt; i++) {
            if (dec(c->h, i, dt) != expect(KCCL_REDUCE_SUM, g_n, (size_t)c->rank * cnt + i)) {
                FAIL(c->rank, "reducescatter %zu B/rank: element %zu wrong", cb, i);
                break;
            }
        }
    }
}

static void test_broadcast(rank_ctx_t* c) {
    const size_t bytes = 4096, cnt = bytes / 2;
    for (int root = 0; root < g_n; root++) {
        /* Non-roots alternate between the registered buffer itself and a
         * private one the framework copies into. */
        void* buf = c->rank == root ? c->send : (root % 2 ? c->out : c->recv);
        if (c->rank == root) {
            for (size_t i = 0; i < cnt; i++)
                enc(c->h, i, KCCL_DTYPE_FLOAT16, (root * 37 + (int)i) % 1000);
            kccl_lpu_memcpy_h2d(buf, 0, c->h, bytes);
        } else {
            sentinel(buf, bytes, c->h2);
        }
        kccl_result_t r = kccl_broadcast(buf, cnt, KCCL_DTYPE_FLOAT16, root, c->comm, NULL);
        if (r != KCCL_SUCCESS) {
            FAIL(c->rank, "broadcast root %d: %s", root, kccl_result_str(r));
            continue;
        }
        if (c->rank == root) continue;
        kccl_lpu_memcpy_d2h(c->h, buf, 0, bytes);
        for (size_t i = 0; i < cnt; i++) {
            if (dec(c->h, i, KCCL_DTYPE_FLOAT16) != (root * 37 + (int)i) % 1000) {
                FAIL(c->rank, "broadcast root %d: element %zu wrong", root, i);
                break;
            }
        }
    }
}

static void test_alltoall(rank_ctx_t* c) {
    static const size_t chunks[] = { ROW, 4096 };
    for (size_t k = 0; k < sizeof(chunks) / sizeof(chunks[0]); k++) {
        const size_t cb = chunks[k], cnt = cb / 2;
        for (int p = 0; p < g_n; p++)
            for (size_t i = 0; i < cnt; i++)
                enc(c->h, (size_t)p * cnt + i, KCCL_DTYPE_FLOAT16,
                    c->rank * 100 + p * 10 + (int)(i % 7));
        kccl_lpu_memcpy_h2d(c->send, 0, c->h, (size_t)g_n * cb);
        /* Peers write our recv only after every rank has entered
         * kccl_alltoall (its entry barrier), so it is ours to reset here. */
        sentinel(c->recv, (size_t)g_n * cb, c->h2);
        kccl_result_t r = kccl_alltoall(c->send, c->recv, cnt, KCCL_DTYPE_FLOAT16, c->comm, NULL);
        if (r != KCCL_SUCCESS) {
            FAIL(c->rank, "alltoall %zu B/rank: %s", cb, kccl_result_str(r));
            continue;
        }
        kccl_lpu_memcpy_d2h(c->h, c->recv, 0, (size_t)g_n * cb);
        for (int p = 0; p < g_n; p++) {
            for (size_t i = 0; i < cnt; i++) {
                if (dec(c->h, (size_t)p * cnt + i, KCCL_DTYPE_FLOAT16) !=
                    p * 100 + c->rank * 10 + (int)(i % 7)) {
                    FAIL(c->rank, "alltoall %zu B/rank: slot %d element %zu wrong", cb, p, i);
                    p = g_n;
                    break;
                }
            }
        }
    }
}

/* HART checks only that a copy starts in an allocation; the plugin must refuse
 * the rest itself. */
static void test_plugin_checks(rank_ctx_t* c) {
    uint8_t row[2 * ROW] = { 0 };
    kccl_result_t r;
    r = kccl_lpu_memcpy_h2d(c->recv, RECV_BYTES - ROW, row, 2 * ROW);
    EXPECT(c->rank, r == KCCL_ERR_INVALID_ARGUMENT, "upload past the end: %s", kccl_result_str(r));
    r = kccl_lpu_memcpy_h2d(c->recv, ROW / 2, row, ROW);
    EXPECT(c->rank, r == KCCL_ERR_INVALID_ARGUMENT, "upload off a row: %s", kccl_result_str(r));
    r = kccl_lpu_memcpy_h2d(c->recv, 0, row, ROW / 2);
    EXPECT(c->rank, r == KCCL_ERR_INVALID_ARGUMENT, "upload of half a row: %s", kccl_result_str(r));
    /* A base pointer off a word of its buffer reaches the plugin's own check. */
    r = kccl_lpu_memcpy_h2d((char*)c->recv + 32, 0, row, ROW);
    EXPECT(c->rank, r == KCCL_ERR_INVALID_ARGUMENT, "upload from inside a word: %s",
           kccl_result_str(r));
    EXPECT(c->rank, kccl_lpu_ptr(c->recv, ROW + 8) == NULL, "kccl_lpu_ptr off a row");
    r = kccl_lpu_memcpy_h2d((void*)(uintptr_t)0x1000, 0, row, ROW);
    EXPECT(c->rank, r == KCCL_ERR_INVALID_ARGUMENT, "upload to an unknown address: %s",
           kccl_result_str(r));
    kccl_memory_t reg = NULL;
    r = kccl_mem_register(&reg, row, sizeof(row), KCCL_MEM_HOST, c->comm);
    EXPECT(c->rank, r == KCCL_ERR_NOT_SUPPORTED, "KCCL_MEM_HOST registration: %s",
           kccl_result_str(r));
    kccl_memory_t m = NULL;
    void* p = NULL;
    r = kccl_mem_alloc(&m, &p, ROW, KCCL_MEM_HOST, c->comm);
    EXPECT(c->rank, r == KCCL_ERR_NOT_SUPPORTED, "KCCL_MEM_HOST allocation: %s", kccl_result_str(r));
}

static kccl_lpu_counts_t g_before, g_after;

/* Every rank refuses together, before any data moves. */
static void test_refusals(rank_ctx_t* c) {
    kccl_comm_t comm = c->comm;
    const int rk = c->rank;
    kccl_result_t r;

    pthread_barrier_wait(&g_bar);
    if (rk == 0) kccl_lpu_get_counts(&g_before);
    pthread_barrier_wait(&g_bar);

    r = kccl_allreduce(c->send, c->recv, 100, KCCL_DTYPE_FLOAT16, KCCL_REDUCE_SUM, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "allreduce of 200 B: %s", kccl_result_str(r));
    r = kccl_allreduce(c->send, c->recv, 1024, KCCL_DTYPE_FLOAT16, KCCL_REDUCE_AVG, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "allreduce AVG: %s", kccl_result_str(r));
    r = kccl_reduce(c->send, c->recv, 1024, KCCL_DTYPE_FLOAT16, KCCL_REDUCE_SUM, 0, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "reduce: %s", kccl_result_str(r));
    r = kccl_allgather(c->send, c->recv, 100, KCCL_DTYPE_FLOAT16, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "allgather of 200 B/rank: %s", kccl_result_str(r));
    if (g_hw_contract) {
        r = kccl_allreduce(c->send, c->recv, 1024, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL);
        EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "fp32 allreduce under the device contract: %s",
               kccl_result_str(r));
        r = kccl_allreduce(c->send, c->recv, 1024, KCCL_DTYPE_FLOAT16, KCCL_REDUCE_MAX, comm, NULL);
        EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "fp16 MAX under the device contract: %s",
               kccl_result_str(r));
    }

    pthread_barrier_wait(&g_bar);
    if (rk == 0) {
        kccl_lpu_get_counts(&g_after);
        EXPECT(rk, g_after.copy_local == g_before.copy_local &&
                   g_after.copy_relay == g_before.copy_relay && g_after.reduce == g_before.reduce,
               "refusals moved data: %ld local and %ld relayed copies, %ld reduces",
               g_after.copy_local - g_before.copy_local,
               g_after.copy_relay - g_before.copy_relay, g_after.reduce - g_before.reduce);
    }
    pthread_barrier_wait(&g_bar);

    /* None of that may have left a counter out of step. */
    check_allreduce(c, KCCL_DTYPE_FLOAT16, KCCL_REDUCE_SUM, 4096, 0);
}

static void* rank_main(void* arg) {
    rank_ctx_t c = { .rank = (int)(long)arg };
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_KNPU,
                          .device_id = g_same_dev ? 0 : c.rank,
                          .max_buffer_size = SCRATCH_BYTES };
    kccl_memory_t mr = NULL, ms = NULL, mo = NULL;
    c.h  = malloc(SEND_BYTES);
    c.h2 = malloc(SEND_BYTES);
    g_bits[c.rank] = malloc(SEND_BYTES);
    int ok = c.h && c.h2 && g_bits[c.rank] &&
             kccl_comm_create(&c.comm, g_n, c.rank, kccl_plugin_register(), &cfg) == KCCL_SUCCESS;
    for (int r = 0; ok && g_same_dev && r < g_n; r++)
        ok = kccl_comm_set_rank_device(c.comm, r, 0) == KCCL_SUCCESS;
    ok = ok &&
         kccl_mem_alloc(&mr, &c.recv, RECV_BYTES, KCCL_MEM_DEVICE, c.comm) == KCCL_SUCCESS &&
         kccl_mem_alloc(&ms, &c.send, SEND_BYTES, KCCL_MEM_DEVICE, c.comm) == KCCL_SUCCESS &&
         kccl_mem_alloc(&mo, &c.out, OUT_BYTES, KCCL_MEM_DEVICE, c.comm) == KCCL_SUCCESS &&
         kccl_lpu_bootstrap(c.comm, c.recv, RECV_BYTES, thread_allgather, NULL) == KCCL_SUCCESS;
    if (!ok) {
        fprintf(stderr, "rank %d: setup failed\n", c.rank);
        exit(1);
    }
    pthread_barrier_wait(&g_bar);

    test_allreduce(&c);
    test_allgather(&c);
    test_reducescatter(&c);
    test_broadcast(&c);
    test_alltoall(&c);
    if (g_n > 1) test_refusals(&c);
    else test_plugin_checks(&c);
    pthread_barrier_wait(&g_bar);

    kccl_mem_free(mr);
    kccl_mem_free(ms);
    kccl_mem_free(mo);
    kccl_comm_destroy(c.comm);
    free(c.h);
    free(c.h2);
    free(g_bits[c.rank]);
    return NULL;
}

static void run(int n, int same_dev) {
    g_n = n;
    g_same_dev = same_dev;
    kccl_lpu_reset_counts();
    pthread_t t[MAX_RANKS];
    pthread_barrier_init(&g_bar, NULL, (unsigned)n);
    for (long r = 0; r < n; r++) pthread_create(&t[r], NULL, rank_main, (void*)r);
    for (int r = 0; r < n; r++) pthread_join(t[r], NULL);
    pthread_barrier_destroy(&g_bar);

    kccl_lpu_counts_t k;
    kccl_lpu_get_counts(&k);
    kccl_lpu_info_t info;
    kccl_lpu_get_info(&info);
    printf("  nranks=%d %s: local copies=%ld relayed=%ld reduces=%ld launches=%ld\n", n,
           same_dev ? "on one LPU" : "one LPU each", k.copy_local, k.copy_relay, k.reduce,
           k.launches);
    if (n > 1) {
        EXPECT(-1, k.reduce > 0 && k.copy_local > 0, "the plugin was not used");
        EXPECT(-1, same_dev ? k.copy_relay == 0 : k.copy_relay > 0,
               "%ld relayed copies", k.copy_relay);
    }
    EXPECT(-1, strcmp(info.backend, "host") != 0 || k.launches == 0,
           "%ld kernel launches on host-mock", k.launches);
    /* Ranges longer than one launch must have been split. */
    EXPECT(-1, !g_kernel || n == 1 || k.launches > k.reduce,
           "%ld launches for %ld reduces", k.launches, k.reduce);
}

int main(int argc, char** argv) {
    const char* want_reduce = NULL;
    int want_contract = -1, min_devices = 0;
    for (int a = 1; a < argc; a++) {
        if (!strncmp(argv[a], "--reduce=", 9)) want_reduce = argv[a] + 9;
        else if (!strncmp(argv[a], "--contract=", 11)) want_contract = atoi(argv[a] + 11);
        else if (!strncmp(argv[a], "--min-devices=", 14)) min_devices = atoi(argv[a] + 14);
        else {
            fprintf(stderr, "usage: %s [--reduce=MODE] [--contract=0|1] [--min-devices=N]\n",
                    argv[0]);
            return 2;
        }
    }
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_KNPU };
    kccl_init(&cfg);

    /* One rank first: it brings HART up, which says how many devices there are. */
    run(1, 0);
    kccl_lpu_info_t info;
    if (kccl_lpu_get_info(&info) != KCCL_SUCCESS) {
        fprintf(stderr, "  [FAIL] no plugin configuration\n");
        return 1;
    }
    printf("  backend=%s reduce=%s%s p2p=%s devices=%d\n", info.backend, info.reduce,
           info.hw_contract ? " (device contract)" : "", info.p2p, info.devices);
    /* The run checks what it was configured for, not what the plugin says. */
    EXPECT(-1, !want_reduce || !strcmp(info.reduce, want_reduce),
           "the plugin reduces with %s, want %s", info.reduce, want_reduce);
    EXPECT(-1, want_contract < 0 || info.hw_contract == want_contract,
           "the plugin reports device contract %d, want %d", info.hw_contract, want_contract);
    EXPECT(-1, info.devices >= min_devices, "%d devices, want at least %d",
           info.devices, min_devices);
    g_hw_contract = want_contract >= 0 ? want_contract : info.hw_contract;
    g_kernel = !strcmp(info.reduce, "kernel");

    for (int n = 2; n <= 4; n++) {
        if (n > info.devices) {
            printf("  nranks=%d one LPU each: SKIPPED, %d devices\n", n, info.devices);
            continue;
        }
        run(n, 0);
    }
    run(2, 1);
    run(4, 1);

    kccl_finalize();
    printf(g_failures ? "  SOME TESTS FAILED\n" : "  All LPU plugin tests PASSED\n");
    return g_failures != 0;
}
