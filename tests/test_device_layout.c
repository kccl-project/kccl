/**
 * test_device_layout.c - every collective at 1-4 ranks on the ilvtest plugin
 * (kccl_plugin_ext_t v2), in and out of place, with the same bits on every
 * rank; and the refusals, which all ranks must return together and survive.
 */

#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kccl/kccl.h"
#include "kccl_plugin_ilvtest.h"
#include "kccl_test_half.h"

#define MAX_RANKS     8
/* One-shot and two-shot need every rank's registered buffer and, because the
 * core reads the size of its own from cfg.max_buffer_size, the scratch too
 * to hold kccl_allreduce_direct_reserve(): (1 + N) MiB at N=3,4 by default,
 * 6 MiB at N=2. */
#define RECV_BYTES    (8u << 20)
#define SEND_BYTES    (4u << 20)
#define OUT_BYTES     (4u << 20)
#define SCRATCH_BYTES (8u << 20)

static int g_n;
static pthread_barrier_t g_bar;
static char g_slot[MAX_RANKS][64];
static atomic_int g_failures;

#define FAIL(rank, ...)                                                    \
    do {                                                                   \
        fprintf(stderr, "  [FAIL] nranks=%d rank=%d: ", g_n, (rank));     \
        fprintf(stderr, __VA_ARGS__);                                      \
        fputc('\n', stderr);                                               \
        atomic_fetch_add(&g_failures, 1);                                  \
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
        case KCCL_DTYPE_INT8:     ((int8_t*)host)[i]   = (int8_t)v;              break;
        case KCCL_DTYPE_INT32:    ((int32_t*)host)[i]  = v;                      break;
        case KCCL_DTYPE_INT64:    ((int64_t*)host)[i]  = v;                      break;
        case KCCL_DTYPE_FLOAT16:  ((uint16_t*)host)[i] = kccl_test_f2h((float)v);  break;
        case KCCL_DTYPE_BFLOAT16: ((uint16_t*)host)[i] = kccl_test_f2bf((float)v); break;
        case KCCL_DTYPE_FLOAT32:  ((float*)host)[i]    = (float)v;               break;
        case KCCL_DTYPE_FLOAT64:  ((double*)host)[i]   = v;                      break;
    }
}

static double dec(const void* host, size_t i, kccl_dtype_t dt) {
    switch (dt) {
        case KCCL_DTYPE_INT8:     return ((const int8_t*)host)[i];
        case KCCL_DTYPE_INT32:    return ((const int32_t*)host)[i];
        case KCCL_DTYPE_INT64:    return (double)((const int64_t*)host)[i];
        case KCCL_DTYPE_FLOAT16:  return kccl_test_h2f(((const uint16_t*)host)[i]);
        case KCCL_DTYPE_BFLOAT16: return kccl_test_bf2f(((const uint16_t*)host)[i]);
        case KCCL_DTYPE_FLOAT32:  return ((const float*)host)[i];
        case KCCL_DTYPE_FLOAT64:  return ((const double*)host)[i];
    }
    return 0;
}

/* Operands small enough that every result is exact in every dtype tested,
 * so the reduction order of the schedule does not matter.  The PROD operands
 * do not repeat with a short period, so a result at the wrong offset shows. */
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
    switch (dt) {
        case KCCL_DTYPE_FLOAT16:  return "fp16";
        case KCCL_DTYPE_BFLOAT16: return "bf16";
        case KCCL_DTYPE_FLOAT32:  return "fp32";
        case KCCL_DTYPE_FLOAT64:  return "fp64";
        case KCCL_DTYPE_INT32:    return "int32";
        default:                  return "other";
    }
}

typedef struct {
    int         rank;
    kccl_comm_t comm;
    void       *recv, *send, *out;     /* device buffers */
    uint8_t    *h, *h2;                /* host staging, SEND_BYTES each */
} rank_ctx_t;

static void sentinel(void* dev, size_t bytes, uint8_t* h) {
    memset(h, 0x7f, bytes);
    ilvtest_h2d(dev, 0, h, bytes);
}

static void check_allreduce(rank_ctx_t* c, kccl_dtype_t dt, kccl_reduce_op_t op,
                            size_t bytes, int inplace) {
    const size_t esz = kccl_dtype_size(dt), cnt = bytes / esz;
    for (size_t i = 0; i < cnt; i++) enc(c->h, i, dt, val(op, c->rank, i));
    if (!inplace) sentinel(c->recv, bytes, c->h2);
    void* src = inplace ? c->recv : c->send;
    ilvtest_h2d(src, 0, c->h, bytes);

    kccl_result_t r = kccl_allreduce(src, c->recv, cnt, dt, op, c->comm, NULL);
    if (r != KCCL_SUCCESS) {
        FAIL(c->rank, "allreduce %s op=%d %zu B %s: %s", dt_name(dt), (int)op, bytes,
             inplace ? "in-place" : "out-of-place", kccl_result_str(r));
        return;
    }
    ilvtest_d2h(c->h, c->recv, 0, bytes);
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
 * the additions round, ties included. */
static uint16_t frac16(kccl_dtype_t dt, int rank, size_t i) {
    const uint32_t h = (uint32_t)i * 2654435761u + (uint32_t)rank * 40503u;
    return dt == KCCL_DTYPE_FLOAT16 ? (uint16_t)(0x3C00u + (h >> 7) % 0x400u)
                                    : (uint16_t)(0x3F80u + (h >> 7) % 0x80u);
}

static uint16_t* g_bits[MAX_RANKS];

/* Every rank must return the same bits, whatever order its schedule adds in;
 * with two ranks each sum is also one correctly rounded addition. */
static void check_same_bits(rank_ctx_t* c, kccl_dtype_t dt, size_t bytes) {
    const size_t cnt = bytes / 2;
    uint16_t* h = (uint16_t*)c->h;
    for (size_t i = 0; i < cnt; i++) h[i] = frac16(dt, c->rank, i);
    ilvtest_h2d(c->send, 0, h, bytes);
    sentinel(c->recv, bytes, c->h2);
    kccl_result_t r = kccl_allreduce(c->send, c->recv, cnt, dt, KCCL_REDUCE_SUM, c->comm, NULL);
    if (r != KCCL_SUCCESS)
        FAIL(c->rank, "rounded allreduce %s %zu B: %s", dt_name(dt), bytes, kccl_result_str(r));
    ilvtest_d2h(g_bits[c->rank], c->recv, 0, bytes);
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
     * two-shot at N=3,4 and one-shot at N=2, 1049088 B one-shot at N=2 and
     * ring above, and 3 MiB ring everywhere.  Under _ring, 2560 B leaves the
     * last chunks short or empty once chunks are rounded to the granule. */
    static const size_t small[] = { 512, 2560, 66048 };
    static const size_t large[] = { 524800, 1049088, 3u << 20 };
    static const struct { kccl_dtype_t dt; kccl_reduce_op_t op; } types[] = {
        { KCCL_DTYPE_FLOAT32,  KCCL_REDUCE_SUM  },
        { KCCL_DTYPE_FLOAT16,  KCCL_REDUCE_SUM  },
        { KCCL_DTYPE_BFLOAT16, KCCL_REDUCE_SUM  },
        { KCCL_DTYPE_INT32,    KCCL_REDUCE_SUM  },
        { KCCL_DTYPE_FLOAT16,  KCCL_REDUCE_PROD },
        { KCCL_DTYPE_BFLOAT16, KCCL_REDUCE_MAX  },
        { KCCL_DTYPE_FLOAT32,  KCCL_REDUCE_MIN  },
    };
    for (int inplace = 0; inplace < 2; inplace++) {
        for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++)
            for (size_t s = 0; s < sizeof(small) / sizeof(small[0]); s++)
                check_allreduce(c, types[t].dt, types[t].op, small[s], inplace);
        for (size_t s = 0; s < sizeof(large) / sizeof(large[0]); s++) {
            check_allreduce(c, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, large[s], inplace);
            check_allreduce(c, KCCL_DTYPE_FLOAT16, KCCL_REDUCE_SUM, large[s], inplace);
        }
    }
    if (g_n > 1) {
        static const size_t bits_sizes[] = { 512, 66048, 524800 };
        for (size_t s = 0; s < sizeof(bits_sizes) / sizeof(bits_sizes[0]); s++) {
            check_same_bits(c, KCCL_DTYPE_FLOAT16, bits_sizes[s]);
            check_same_bits(c, KCCL_DTYPE_BFLOAT16, bits_sizes[s]);
        }
    }
}

static int val_ag(int rank, size_t i) { return (int)((size_t)rank * 13 + i) % 251 - 125; }

static void test_allgather(rank_ctx_t* c) {
    static const size_t chunks[] = { 512, 4096, 65536 };
    static const kccl_dtype_t dts[] = { KCCL_DTYPE_FLOAT16, KCCL_DTYPE_FLOAT32 };
    for (size_t k = 0; k < sizeof(chunks) / sizeof(chunks[0]); k++) {
        for (size_t d = 0; d < 2; d++) {
            for (int inplace = 0; inplace < 2; inplace++) {
                const kccl_dtype_t dt = dts[d];
                const size_t cb = chunks[k], esz = kccl_dtype_size(dt), cnt = cb / esz;
                sentinel(c->recv, (size_t)g_n * cb, c->h2);
                for (size_t i = 0; i < cnt; i++) enc(c->h, i, dt, val_ag(c->rank, i));
                void* src = inplace ? ilvtest_ptr(c->recv, (size_t)c->rank * cb) : c->send;
                ilvtest_h2d(src, 0, c->h, cb);
                kccl_result_t r = kccl_allgather(src, c->recv, cnt, dt, c->comm, NULL);
                if (r != KCCL_SUCCESS) {
                    FAIL(c->rank, "allgather %s %zu B/rank: %s", dt_name(dt), cb,
                         kccl_result_str(r));
                    continue;
                }
                ilvtest_d2h(c->h, c->recv, 0, (size_t)g_n * cb);
                for (int p = 0; p < g_n; p++) {
                    for (size_t i = 0; i < cnt; i++) {
                        if (dec(c->h, (size_t)p * cnt + i, dt) != val_ag(p, i)) {
                            FAIL(c->rank, "allgather %s %zu B/rank %s: slot %d element %zu wrong",
                                 dt_name(dt), cb, inplace ? "in-place" : "out-of-place", p, i);
                            p = g_n;
                            break;
                        }
                    }
                }
            }
        }
    }
}

static void test_reducescatter(rank_ctx_t* c) {
    static const size_t chunks[] = { 512, 4096, 65536 };
    static const kccl_dtype_t dts[] = { KCCL_DTYPE_FLOAT32, KCCL_DTYPE_FLOAT16 };
    for (size_t k = 0; k < sizeof(chunks) / sizeof(chunks[0]); k++) {
        for (size_t d = 0; d < 2; d++) {
            const kccl_dtype_t dt = dts[d];
            const size_t cb = chunks[k], esz = kccl_dtype_size(dt), cnt = cb / esz;
            for (size_t i = 0; i < (size_t)g_n * cnt; i++)
                enc(c->h, i, dt, val(KCCL_REDUCE_SUM, c->rank, i));
            ilvtest_h2d(c->send, 0, c->h, (size_t)g_n * cb);
            sentinel(c->out, cb, c->h2);
            kccl_result_t r = kccl_reducescatter(c->send, c->out, cnt, dt,
                                                 KCCL_REDUCE_SUM, c->comm, NULL);
            if (r != KCCL_SUCCESS) {
                FAIL(c->rank, "reducescatter %s %zu B/rank: %s", dt_name(dt), cb,
                     kccl_result_str(r));
                continue;
            }
            ilvtest_d2h(c->h, c->out, 0, cb);
            for (size_t i = 0; i < cnt; i++) {
                const size_t g = (size_t)c->rank * cnt + i;
                if (dec(c->h, i, dt) != expect(KCCL_REDUCE_SUM, g_n, g)) {
                    FAIL(c->rank, "reducescatter %s %zu B/rank: element %zu wrong",
                         dt_name(dt), cb, i);
                    break;
                }
            }
        }
    }
}

static void test_broadcast(rank_ctx_t* c) {
    const size_t bytes = 4096, cnt = bytes / sizeof(float);
    for (int root = 0; root < g_n; root++) {
        /* Non-roots alternate between receiving into the registered buffer
         * itself and into a private one the framework copies into. */
        void* buf = c->rank == root ? c->send : (root % 2 ? c->out : c->recv);
        if (c->rank == root) {
            for (size_t i = 0; i < cnt; i++) enc(c->h, i, KCCL_DTYPE_FLOAT32, root * 1000 + (int)i);
            ilvtest_h2d(buf, 0, c->h, bytes);
        } else {
            sentinel(buf, bytes, c->h2);
        }
        kccl_result_t r = kccl_broadcast(buf, cnt, KCCL_DTYPE_FLOAT32, root, c->comm, NULL);
        if (r != KCCL_SUCCESS) {
            FAIL(c->rank, "broadcast root %d: %s", root, kccl_result_str(r));
            continue;
        }
        if (c->rank == root) continue;
        ilvtest_d2h(c->h, buf, 0, bytes);
        for (size_t i = 0; i < cnt; i++) {
            if (dec(c->h, i, KCCL_DTYPE_FLOAT32) != root * 1000 + (int)i) {
                FAIL(c->rank, "broadcast root %d: element %zu wrong", root, i);
                break;
            }
        }
    }
}

static void test_alltoall(rank_ctx_t* c) {
    static const size_t chunks[] = { 512, 4096 };
    for (size_t k = 0; k < sizeof(chunks) / sizeof(chunks[0]); k++) {
        const size_t cb = chunks[k], cnt = cb / sizeof(float);
        for (int p = 0; p < g_n; p++)
            for (size_t i = 0; i < cnt; i++)
                enc(c->h, (size_t)p * cnt + i, KCCL_DTYPE_FLOAT32,
                    c->rank * 100 + p * 10 + (int)(i % 7));
        ilvtest_h2d(c->send, 0, c->h, (size_t)g_n * cb);
        /* Peers write our recv only after every rank has entered
         * kccl_alltoall (its entry barrier), so it is ours to reset here. */
        sentinel(c->recv, (size_t)g_n * cb, c->h2);
        kccl_result_t r = kccl_alltoall(c->send, c->recv, cnt, KCCL_DTYPE_FLOAT32, c->comm, NULL);
        if (r != KCCL_SUCCESS) {
            FAIL(c->rank, "alltoall %zu B/rank: %s", cb, kccl_result_str(r));
            continue;
        }
        ilvtest_d2h(c->h, c->recv, 0, (size_t)g_n * cb);
        for (int p = 0; p < g_n; p++) {
            for (size_t i = 0; i < cnt; i++) {
                if (dec(c->h, (size_t)p * cnt + i, KCCL_DTYPE_FLOAT32) !=
                    p * 100 + c->rank * 10 + (int)(i % 7)) {
                    FAIL(c->rank, "alltoall %zu B/rank: slot %d element %zu wrong", cb, p, i);
                    p = g_n;
                    break;
                }
            }
        }
    }
}

/* Plugin calls seen between two barriers, sampled by rank 0. */
static ilvtest_counts_t g_before, g_after;

/* Every rank must refuse together, without signalling anyone: a refusal that
 * came only from the plugin's own reduce() would happen mid-ring, after the
 * entry barrier, and a rank whose first chunk is empty would hang. */
static void test_refusals(rank_ctx_t* c) {
    kccl_comm_t comm = c->comm;
    const int rk = c->rank;
    kccl_result_t r;

    pthread_barrier_wait(&g_bar);
    if (rk == 0) ilvtest_get_counts(&g_before);
    pthread_barrier_wait(&g_bar);

    r = kccl_allreduce(c->send, c->recv, 100, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "allreduce of 400 B: %s", kccl_result_str(r));
    r = kccl_allreduce(c->send, c->recv, 1024, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_AVG, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "allreduce AVG: %s", kccl_result_str(r));
    r = kccl_allreduce(c->send, c->recv, 512, KCCL_DTYPE_FLOAT64, KCCL_REDUCE_PROD, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "allreduce of a rejected pair: %s", kccl_result_str(r));
    r = kccl_reduce(c->send, c->recv, 1024, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, 0, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "reduce: %s", kccl_result_str(r));
    r = kccl_allreduce_hier(c->send, c->recv, NULL, 1024, KCCL_DTYPE_FLOAT32,
                            KCCL_REDUCE_SUM, &comm, NULL, 1, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "hierarchical allreduce: %s", kccl_result_str(r));
    r = kccl_allgather(c->send, c->recv, 100, KCCL_DTYPE_FLOAT16, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "allgather of 200 B/rank: %s", kccl_result_str(r));
    r = kccl_reducescatter(c->send, c->out, 100, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "reducescatter of 400 B/rank: %s", kccl_result_str(r));
    r = kccl_broadcast(c->recv, 100, KCCL_DTYPE_FLOAT32, 0, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "broadcast of 400 B: %s", kccl_result_str(r));
    r = kccl_alltoall(c->send, c->recv, 100, KCCL_DTYPE_FLOAT32, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "alltoall of 400 B/rank: %s", kccl_result_str(r));
    /* 2560 B splits into chunks off the granule for every N tested. */
    r = kccl_allreduce_ring_rs(c->send, c->recv, 640, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                               comm, NULL, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "ring_rs with unaligned chunks: %s",
           kccl_result_str(r));
    r = kccl_allreduce_ring_ag(c->recv, 640, KCCL_DTYPE_FLOAT32, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "ring_ag with unaligned chunks: %s",
           kccl_result_str(r));
    /* Device memory: recvbuf inside the registered buffer is refused. */
    r = kccl_reducescatter(c->send, ilvtest_ptr(c->recv, (size_t)rk * 512), 128,
                           KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL);
    EXPECT(rk, r == KCCL_ERR_NOT_SUPPORTED, "reducescatter into the registered buffer: %s",
           kccl_result_str(r));

    pthread_barrier_wait(&g_bar);
    if (rk == 0) {
        ilvtest_get_counts(&g_after);
        EXPECT(rk, g_after.signal == g_before.signal && g_after.put == g_before.put &&
                   g_after.reduce == g_before.reduce,
               "refusals reached the plugin: %ld signals, %ld puts, %ld reduces",
               g_after.signal - g_before.signal, g_after.put - g_before.put,
               g_after.reduce - g_before.reduce);
    }
    pthread_barrier_wait(&g_bar);

    /* None of that may have left a counter out of step. */
    check_allreduce(c, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, 4096, 0);
}

static void* rank_main(void* arg) {
    rank_ctx_t c = { .rank = (int)(long)arg };
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_KNPU, .device_id = c.rank,
                          .max_buffer_size = SCRATCH_BYTES };
    kccl_memory_t mr = NULL, ms = NULL, mo = NULL;
    c.h  = malloc(SEND_BYTES);
    c.h2 = malloc(SEND_BYTES);
    g_bits[c.rank] = malloc(SEND_BYTES);
    /* The plugin's own ops table: the framework finds its extensions through it. */
    if (!c.h || !c.h2 || !g_bits[c.rank] ||
        kccl_comm_create(&c.comm, g_n, c.rank, kccl_plugin_register(), &cfg) != KCCL_SUCCESS ||
        kccl_mem_alloc(&mr, &c.recv, RECV_BYTES, KCCL_MEM_DEVICE, c.comm) != KCCL_SUCCESS ||
        kccl_mem_alloc(&ms, &c.send, SEND_BYTES, KCCL_MEM_DEVICE, c.comm) != KCCL_SUCCESS ||
        kccl_mem_alloc(&mo, &c.out, OUT_BYTES, KCCL_MEM_DEVICE, c.comm) != KCCL_SUCCESS ||
        kccl_comm_exchange_peer_info(c.comm, c.recv, RECV_BYTES,
                                     thread_allgather, NULL) != KCCL_SUCCESS ||
        (g_n > 1 && kccl_comm_setup_p2p_channels(c.comm) != KCCL_SUCCESS)) {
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

int main(void) {
    kccl_config_t cfg = { .device_type = KCCL_DEVICE_KNPU };
    kccl_init(&cfg);
    ilvtest_reject(KCCL_DTYPE_FLOAT64, KCCL_REDUCE_PROD);
    ilvtest_reset_counts();

    static const int ns[] = { 1, 2, 3, 4 };
    for (size_t k = 0; k < sizeof(ns) / sizeof(ns[0]); k++) {
        g_n = ns[k];
        pthread_t t[MAX_RANKS];
        pthread_barrier_init(&g_bar, NULL, (unsigned)g_n);
        for (long r = 0; r < g_n; r++) pthread_create(&t[r], NULL, rank_main, (void*)r);
        for (int r = 0; r < g_n; r++) pthread_join(t[r], NULL);
        pthread_barrier_destroy(&g_bar);
        printf("  nranks=%d done\n", g_n);
    }

    ilvtest_counts_t n;
    ilvtest_get_counts(&n);
    printf("  plugin calls: put=%ld mem_copy=%ld reduce=%ld signal=%ld wait=%ld "
           "alloc device=%ld host=%ld, refused accesses=%d\n",
           n.put, n.mem_copy, n.reduce, n.signal, n.wait,
           n.alloc_device, n.alloc_host, ilvtest_errors());
    /* The framework reached the device only through the plugin, asked only
     * for device memory, and passed nothing the plugin had to refuse. */
    if (ilvtest_errors() || n.alloc_host || !n.reduce || !n.mem_copy || !n.put) {
        fprintf(stderr, "  [FAIL] plugin call profile\n");
        atomic_fetch_add(&g_failures, 1);
    }
    kccl_finalize();
    printf(g_failures ? "  SOME TESTS FAILED\n" : "  All device-layout tests PASSED\n");
    return g_failures != 0;
}
