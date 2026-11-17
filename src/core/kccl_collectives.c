/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_collectives.c - Hardware-agnostic collective algorithms (L3)
 *
 * All algorithms use only the 8 primitives (put/get/signal/wait/read/write/
 * reduce/broadcast), making them portable across the CPU, GPU, InfiniBand
 * and any other accelerator plugin.
 *
 * ── Algorithm selection ──────────────────────────────────────────────────
 *  AllReduce:
 *    Large msg (≥ RING_THRESHOLD) or N=2  → Ring (optimal bandwidth)
 *    Small msg (<  RING_THRESHOLD), N>2   → Recursive Halving-Doubling
 *                                           (optimal latency; fewer steps)
 *  AllGather, ReduceScatter  → Ring
 *  Broadcast, Reduce         → Binary-tree to/from root
 *  AllToAll                  → Pairwise exchange
 *  Barrier                   → Recursive doubling (XOR peer selection)
 *
 * ── Ring AllReduce design ────────────────────────────────────────────────
 *  Requires peer_bufs[peer] to be set via kccl_comm_register_peer_buf or
 *  kccl_comm_exchange_peer_info before the first collective call.
 *
 *  Ring direction: rank r → rank (r+1)%N  (send_to)
 *                  rank r ← rank (r-1+N)%N (recv_from)
 *
 *  Phase 1 – ReduceScatter (N-1 steps):
 *    At step s, rank r:
 *      PUT  work[send_chunk]  →  peer_next.recvbuf[send_chunk]
 *      signal peer_next, wait for peer_prev's signal
 *      reduce  work[recv_chunk] += recvbuf[recv_chunk]
 *        (recvbuf[recv_chunk] was overwritten by peer_prev's PUT)
 *
 *    After N-1 steps, rank r holds the fully reduced result for
 *    chunk  my_chunk = (rank + 1) % N  in work[my_chunk].
 *
 *  Phase 2 – AllGather (N-1 steps):
 *    Copy work[my_chunk] → recvbuf[my_chunk]  (initialise first slot)
 *    At step s, rank r:
 *      PUT  recvbuf[send_chunk]  →  peer_next.recvbuf[send_chunk]
 *      signal / wait
 *      (no reduce — peer PUT already placed correct data in our recvbuf)
 *
 *  semaphores[rank]  = this rank's own receive semaphore (wait target)
 *  semaphores[peer]  = peer's semaphore handle (signal target)
 *  recv_counter      = monotonically increasing expected value for wait
 */

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#include <stdatomic.h>
#include <math.h>
#include <unistd.h>

#include "kccl/kccl.h"
#include "kccl_comm_internal.h"
#include "kccl_host_pool.h"

/* ─────────────────────────────────────────────────────────────────────────
 * Constants
 * ───────────────────────────────────────────────────────────────────────── */

/* Messages smaller than this use Recursive Halving-Doubling for AllReduce
 * (fewer steps → lower latency).  Larger messages use Ring (higher bandwidth). */
#define KCCL_RING_THRESHOLD   (128 * 1024)   /* 128 KB */
#define KCCL_WAIT_TIMEOUT_US  30000000ULL    /* 30 seconds */

/* ─────────────────────────────────────────────────────────────────────────
 * Helpers
 * ───────────────────────────────────────────────────────────────────────── */

static inline kccl_comm_impl_t* C(kccl_comm_t h) { return (kccl_comm_impl_t*)h; }

/* Address of logical byte `off` of the buffer at `base`.  Linear unless the
 * plugin lays its buffers out otherwise (kccl_plugin_ext_t::ptr_add), which
 * is why every offset into a buffer a primitive will see goes through here
 * rather than through pointer arithmetic. */
static inline void* kptr(const kccl_comm_impl_t* comm, const void* base, size_t off) {
    void* b = (void*)(uintptr_t)base;
    return comm->ptr_add ? comm->ptr_add((kccl_comm_t)(uintptr_t)comm, b, off)
                         : (void*)((char*)b + off);
}

/* Smallest multiple of the plugin's copy/reduce granule that holds `bytes`. */
static inline size_t align_up(const kccl_comm_impl_t* comm, size_t bytes) {
    return (bytes + comm->align - 1) / comm->align * comm->align;
}

/* Is `bytes` not a whole number of granules?  Always 0 when there is none. */
static inline int misaligned(const kccl_comm_impl_t* comm, size_t bytes) {
    return bytes % comm->align != 0;
}

/* Device memory the framework may reach only through the plugin.  The GPU
 * plugin's communicators are device memory too, but keep their historical
 * host fallbacks where the plugin leaves a hook NULL; a plugin that declares
 * KCCL_PLUGIN_CAP_DEVICE_MEM gets an error there instead. */
static inline int no_host_touch(const kccl_comm_impl_t* comm) {
    return comm->device_mem && comm->device_type != KCCL_DEVICE_GPU;
}

static inline size_t _chunk_size(size_t total, size_t chunk_bytes, size_t offset) {
    if (offset >= total) return 0;
    return (offset + chunk_bytes <= total) ? chunk_bytes : total - offset;
}

/* CPU scalar reduce: dst[i] op= src[i] */
static void cpu_local_reduce(void* dst, const void* src,
                              size_t count, kccl_dtype_t dtype,
                              kccl_reduce_op_t op)
{
#define REDUCE_LOOP(T, OP_EXPR)                        \
    do {                                               \
        T* d = (T*)dst; const T* s = (const T*)src;   \
        for (size_t _i = 0; _i < count; _i++) OP_EXPR;\
    } while(0)

#define DISPATCH(T)                                                          \
    switch(op) {                                                             \
        case KCCL_REDUCE_SUM:  REDUCE_LOOP(T, d[_i] += s[_i]);    break;   \
        case KCCL_REDUCE_PROD: REDUCE_LOOP(T, d[_i] *= s[_i]);    break;   \
        case KCCL_REDUCE_MAX:  REDUCE_LOOP(T, if(s[_i]>d[_i]) d[_i]=s[_i]); break; \
        case KCCL_REDUCE_MIN:  REDUCE_LOOP(T, if(s[_i]<d[_i]) d[_i]=s[_i]); break; \
        case KCCL_REDUCE_AVG:  REDUCE_LOOP(T, d[_i] += s[_i]);    break;   \
        default: break;                                                      \
    }

    switch(dtype) {
        case KCCL_DTYPE_INT8:    DISPATCH(int8_t);   break;
        case KCCL_DTYPE_INT32:   DISPATCH(int32_t);  break;
        case KCCL_DTYPE_INT64:   DISPATCH(int64_t);  break;
        case KCCL_DTYPE_FLOAT32: DISPATCH(float);    break;
        case KCCL_DTYPE_FLOAT64: DISPATCH(double);   break;
        default: break;
    }
#undef DISPATCH
#undef REDUCE_LOOP
}

/* Can this communicator reduce `dtype` with `op`?  Checked before any signal,
 * so every rank rejects together.  GPU: every pair.  Device memory: the
 * plugin's reduce_supported; AVG is refused, its scaling runs on the host.
 * Host memory: cpu_local_reduce(), which has no FP16/BF16 path. */
static kccl_result_t check_reduce_args(const kccl_comm_impl_t* comm,
                                       kccl_dtype_t dtype, kccl_reduce_op_t op)
{
    if (comm->device_type == KCCL_DEVICE_GPU) return KCCL_SUCCESS;
    if (comm->device_mem) {
        if (op == KCCL_REDUCE_AVG) return KCCL_ERR_NOT_SUPPORTED;
        return comm->reduce_supported ? comm->reduce_supported(dtype, op)
                                      : KCCL_SUCCESS;
    }
    switch (dtype) {
        case KCCL_DTYPE_INT8:
        case KCCL_DTYPE_INT32:
        case KCCL_DTYPE_INT64:
        case KCCL_DTYPE_FLOAT32:
        case KCCL_DTYPE_FLOAT64:
            return KCCL_SUCCESS;
        default:
            return KCCL_ERR_NOT_SUPPORTED;
    }
}

/* AVG is scaled on the host after the exchange, so it needs host buffers. */
static kccl_result_t check_avg(const kccl_comm_impl_t* comm, kccl_reduce_op_t op)
{
    if (comm->device_type != KCCL_DEVICE_GPU || op != KCCL_REDUCE_AVG)
        return KCCL_SUCCESS;
    fprintf(stderr, "[KCCL] KCCL_REDUCE_AVG is not supported on GPU communicators\n");
    return KCCL_ERR_NOT_SUPPORTED;
}

/* Host reduces and copies smaller than this stay on the calling thread. */
#define KCCL_HOST_PAR_MIN (256u << 10)

/* A pool takes one job at a time, so a caller that finds it busy runs fn
 * itself. */
static void host_run(kccl_comm_impl_t* comm, kccl_host_pool_fn fn, void* arg,
                     size_t n, size_t align)
{
    if (pthread_mutex_trylock(&comm->host_pool_lock) != 0) {
        fn(arg, 0, n);
        return;
    }
    if (!comm->host_pool_tried) {
        comm->host_pool_tried = 1;
        comm->host_pool_pid = getpid();
        comm->host_pool = kccl_host_pool_create(
            kccl_host_pool_threads(comm->cfg.num_threads));
    }
    /* After fork() the workers exist only in the parent. */
    if (comm->host_pool_pid != getpid())
        fn(arg, 0, n);
    else
        kccl_host_pool_run(comm->host_pool, fn, arg, n, align);
    pthread_mutex_unlock(&comm->host_pool_lock);
}

kccl_result_t kccl_comm_host_run(kccl_comm_t comm_h, kccl_host_fn fn, void* arg,
                                 size_t n, size_t align)
{
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || !fn) return KCCL_ERR_INVALID_ARGUMENT;
    if (n) host_run(comm, fn, arg, n, align);
    return KCCL_SUCCESS;
}

typedef struct {
    char*            dst;
    const char*      src;
    size_t           elem_size;
    kccl_dtype_t     dtype;
    kccl_reduce_op_t op;
} host_job_t;

static void host_reduce_part(void* arg, size_t lo, size_t hi) {
    const host_job_t* j = arg;
    cpu_local_reduce(j->dst + lo * j->elem_size, j->src + lo * j->elem_size,
                     hi - lo, j->dtype, j->op);
}

static void host_copy_part(void* arg, size_t lo, size_t hi) {
    const host_job_t* j = arg;
    memcpy(j->dst + lo, j->src + lo, hi - lo);
}

/* cpu_local_reduce() spread over the communicator's host threads. */
static void host_reduce(kccl_comm_impl_t* comm, void* dst, const void* src,
                        size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op)
{
    const size_t elem_size = kccl_dtype_size(dtype);
    if (count * elem_size < KCCL_HOST_PAR_MIN) {
        cpu_local_reduce(dst, src, count, dtype, op);
        return;
    }
    host_job_t j = { dst, src, elem_size, dtype, op };
    host_run(comm, host_reduce_part, &j, count,
             elem_size < 64 ? 64 / elem_size : 1);
}

static void host_copy(kccl_comm_impl_t* comm, void* dst, const void* src,
                      size_t bytes)
{
    if (bytes < KCCL_HOST_PAR_MIN) {
        memcpy(dst, src, bytes);
        return;
    }
    host_job_t j = { dst, src, 1, KCCL_DTYPE_INT8, KCCL_REDUCE_SUM };
    host_run(comm, host_copy_part, &j, bytes, 64);
}

typedef struct {
    void*        buf;
    kccl_dtype_t dtype;
    int          n;
} avg_job_t;

static void avg_scale_part(void* arg, size_t lo, size_t hi) {
    const avg_job_t* j = arg;
    if (j->dtype == KCCL_DTYPE_FLOAT32) {
        const float inv = 1.0f / (float)j->n;
        float* f = j->buf;
        for (size_t i = lo; i < hi; i++) f[i] *= inv;
    } else {
        const double inv = 1.0 / j->n;
        double* d = j->buf;
        for (size_t i = lo; i < hi; i++) d[i] *= inv;
    }
}

/* KCCL_REDUCE_AVG: divide a summed float buffer by n; other dtypes keep the sum. */
static void avg_scale(kccl_comm_impl_t* comm, void* buf, size_t count,
                      kccl_dtype_t dtype, int n)
{
    if (dtype != KCCL_DTYPE_FLOAT32 && dtype != KCCL_DTYPE_FLOAT64) return;
    avg_job_t j = { buf, dtype, n };
    const size_t elem_size = kccl_dtype_size(dtype);
    if (count * elem_size < KCCL_HOST_PAR_MIN) {
        avg_scale_part(&j, 0, count);
        return;
    }
    host_run(comm, avg_scale_part, &j, count, 64 / elem_size);
}

/* Dissemination barrier: round k signals rank + 2^k and waits for rank - 2^k.
 * Pairing rank ^ 2^k instead skips the rounds whose partner does not exist,
 * which lets ranks through early when nranks is not a power of two. */
static kccl_result_t comm_barrier(kccl_comm_impl_t* comm, kccl_stream_t stream)
{
    const int rank = comm->rank, nranks = comm->nranks;
    for (int k = 1; k < nranks; k <<= 1) {
        const int to = (rank + k) % nranks, from = (rank - k + nranks) % nranks;
        if (!comm->semaphores[to] || !comm->semaphores[rank])
            return KCCL_ERR_NOT_INITIALIZED;
        kccl_result_t ret = comm->ops->signal(comm->channels[to], to,
                                              comm->semaphores[to], stream);
        if (ret != KCCL_SUCCESS) return ret;
        comm->recv_counters[from]++;
        ret = comm->ops->wait(comm->channels[from], from, comm->semaphores[rank],
                              comm->recv_counters[from], KCCL_WAIT_TIMEOUT_US, stream);
        if (ret != KCCL_SUCCESS) return ret;
    }
    return KCCL_SUCCESS;
}

/* Macro: PUT local[off..off+sz) → peer_next.recvbuf[off..off+sz)
 * Requires: comm->peer_bufs[send_to] != NULL */
#define RING_PUT(send_to, local_base, remote_base, off, sz, dtype_)          \
    do {                                                                       \
        kccl_buffer_t _lb = { .ptr=kptr(comm, (local_base), (off)),           \
                               .size=(sz),                                     \
                               .dtype=(dtype_), .count=(sz)/elem_size };       \
        kccl_buffer_t _rb = { .ptr=kptr(comm, (remote_base), (off)),          \
                               .size=(sz),                                     \
                               .dtype=(dtype_), .count=(sz)/elem_size };       \
        ret = comm->ops->put(comm->channels[send_to], (send_to),               \
                             &_lb, &_rb, (sz), stream);                        \
        if (ret != KCCL_SUCCESS) goto cleanup;                                 \
    } while(0)

/* As RING_PUT, but the chunk lands at a different offset in the peer's buffer
 * than it occupies in ours.  Used by the two-shot schedule to steer an incoming
 * chunk clear of the bytes the receiver still needs — see hier_use_2shot(). */
#define RING_PUT_AT(send_to, local_base, loff, remote_base, roff, sz, dtype_)  \
    do {                                                                       \
        kccl_buffer_t _lb = { .ptr=kptr(comm, (local_base), (loff)),          \
                               .size=(sz),                                     \
                               .dtype=(dtype_), .count=(sz)/elem_size };       \
        kccl_buffer_t _rb = { .ptr=kptr(comm, (remote_base), (roff)),         \
                               .size=(sz),                                     \
                               .dtype=(dtype_), .count=(sz)/elem_size };       \
        ret = comm->ops->put(comm->channels[send_to], (send_to),               \
                             &_lb, &_rb, (sz), stream);                        \
        if (ret != KCCL_SUCCESS) goto cleanup;                                 \
    } while(0)

/* Macro: SIGNAL peer_next, WAIT for peer_prev to signal us.
 * stream_sync before signal ensures async GPU ops (cudaMemcpy, CUDA kernels)
 * complete before we notify the peer that data is ready.
 *
 * Unless the plugin's signal/wait are stream-ordered, in which case the flush
 * is both unnecessary and actively harmful: signal already enqueues the credit
 * behind the transfer on the same stream, so flushing here would reintroduce
 * the per-step host round trip that ordering exists to avoid.  Such a plugin
 * is quiesced once instead, at the end of the collective. */
#define RING_SYNC(send_to, recv_from)                                          \
    do {                                                                       \
        if (comm->ops->stream_sync && !comm->ops->stream_ordered_sync)          \
            comm->ops->stream_sync(stream);                                    \
        ret = comm->ops->signal(comm->channels[send_to], (send_to),            \
                                comm->semaphores[send_to], stream);            \
        if (ret != KCCL_SUCCESS) goto cleanup;                                 \
        comm->recv_counters[recv_from]++;                                                  \
        ret = comm->ops->wait(comm->channels[recv_from], (recv_from),          \
                              comm->semaphores[rank],                          \
                              comm->recv_counters[recv_from], KCCL_WAIT_TIMEOUT_US,        \
                              stream);                                         \
        if (ret != KCCL_SUCCESS) goto cleanup;                                 \
    } while(0)

/* ── Flat-ring phase profiling ─────────────────────────────────────────────
 * KCCL_RING_PROFILE=1 accumulates per-phase time (init / put / sync / reduce /
 * tail) inside kccl_allreduce_ring and dumps it at process exit.  Useful for
 * locating where a CPU-path collective spends its time relative to what the
 * same ring step reaches in a standalone pthread microbenchmark.
 *
 * Timing is CPU-side wall clock, which is meaningful here because every phase
 * of the CPU path is synchronous.  On the GPU path put/reduce are enqueues, so
 * read those columns as issue time, not execution time. */
typedef struct {
    double init, put, sync, reduce, tail;
    long   calls;
    size_t bytes;
} ring_prof_t;

static __thread ring_prof_t tl_ring_prof;
static int g_ring_prof_on = -1;
static int g_ring_prof_hooked = 0;

static inline double ring_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void ring_prof_dump(void) {
    const ring_prof_t* p = &tl_ring_prof;
    if (!p->calls) return;
    double n = (double)p->calls;
    double tot = p->init + p->put + p->sync + p->reduce + p->tail;
    fprintf(stderr,
            "[ring-prof] pid=%d calls=%ld size=%zuKB | per call us: "
            "init %.1f  put %.1f  sync %.1f  reduce %.1f  tail %.1f  = %.1f\n",
            (int)getpid(), p->calls, p->bytes >> 10,
            p->init / n, p->put / n, p->sync / n,
            p->reduce / n, p->tail / n, tot / n);
}

static inline int ring_prof_on(void) {
    if (g_ring_prof_on < 0) {
        const char* e = getenv("KCCL_RING_PROFILE");
        g_ring_prof_on = (e && *e && *e != '0') ? 1 : 0;
        if (g_ring_prof_on && !g_ring_prof_hooked) {
            g_ring_prof_hooked = 1;
            atexit(ring_prof_dump);
        }
    }
    return g_ring_prof_on;
}

#define RP_T(v)          double v = ring_prof_on() ? ring_now_us() : 0.0
#define RP_ADD(slot, t0) do { if (ring_prof_on()) \
                                  tl_ring_prof.slot += ring_now_us() - (t0); } while (0)

/* Host reduce-scatter steps move a chunk in pieces of this many bytes, so
 * that reducing one piece overlaps the transfer of the next on a plugin
 * whose put() returns before the data lands.  KCCL_RING_PIECE_BYTES
 * overrides it; 0 sends each chunk whole. */
#define KCCL_RING_PIECE_DEFAULT (1u << 20)

static size_t ring_piece_bytes(void) {
    static _Atomic long long cached = -1;
    long long v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char* e = getenv("KCCL_RING_PIECE_BYTES");
        long long x = (e && *e) ? atoll(e) : -1;
        v = x >= 0 ? x : (long long)KCCL_RING_PIECE_DEFAULT;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return (size_t)v;
}

/* Pieces a host ring step keeps posted ahead of the one it reduces, on a
 * plugin with signal_post().  KCCL_RING_WINDOW overrides it. */
#define KCCL_RING_WINDOW_DEFAULT 8

static int ring_window(void) {
    static _Atomic int cached = -1;
    int w = atomic_load_explicit(&cached, memory_order_relaxed);
    if (w < 0) {
        const char* e = getenv("KCCL_RING_WINDOW");
        w = (e && *e && atoi(e) > 0) ? atoi(e) : KCCL_RING_WINDOW_DEFAULT;
        atomic_store_explicit(&cached, w, memory_order_relaxed);
    }
    return w;
}

/* Length of piece j of a size-byte chunk cut into pieces of piece bytes. */
static inline size_t piece_len(size_t size, size_t piece, int j) {
    const size_t off = (size_t)j * piece;
    if (off >= size) return 0;
    return size - off < piece ? size - off : piece;
}

/* Which halves of the ring to run.
 *
 * A ring AllReduce is a ReduceScatter followed by an AllGather over the same
 * buffer.  A *hierarchical* caller wants those halves separately, with its own
 * exchange in between: reduce-scatter over the node, exchange the owned chunk
 * across nodes, all-gather the results back.  Running a full AllReduce for the
 * first half instead moves 2(N-1)/N where (N-1)/N would do — at N=4 that is
 * 1.5 units against 0.75, i.e. twice the traffic, and the extra half is thrown
 * away because the caller keeps only its own chunk.
 *
 * Splitting here rather than writing a second ring keeps one implementation of
 * the step, the barrier and the accumulator handling. */
#define RING_PHASE_RS  0x1u
#define RING_PHASE_AG  0x2u
#define RING_PHASE_ALL (RING_PHASE_RS | RING_PHASE_AG)

/* ─────────────────────────────────────────────────────────────────────────
 * kccl_allreduce_ring_phases  (N-rank Ring algorithm, selectable halves)
 *
 * Bandwidth-optimal: 2*(N-1)/N of peak BW utilized.
 * Requires: comm->peer_bufs[peer] set for all peers.
 *
 * phases == RING_PHASE_ALL is the AllReduce.  See RING_PHASE_* above for the
 * halves, and kccl_allreduce_ring_rs/_ag for the public entry points.
 *
 * With RING_PHASE_RS alone, only recvbuf[my_chunk] is meaningful on return,
 * where my_chunk = (rank + 1) % nranks; *my_chunk_out receives it when non-NULL.
 * With RING_PHASE_AG alone, sendbuf is unused and recvbuf[my_chunk] is taken as
 * this rank's already-reduced contribution.
 * ───────────────────────────────────────────────────────────────────────── */
static kccl_result_t kccl_allreduce_ring_phases(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_impl_t* comm, kccl_stream_t stream,
    unsigned phases, int* my_chunk_out)
{
    const int do_rs = (phases & RING_PHASE_RS) != 0;
    const int do_ag = (phases & RING_PHASE_AG) != 0;
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t total     = count * elem_size;

    /* Chunk size: ceiling division so the last chunk may be smaller.  Rounded
     * up to the plugin's granule, which can leave trailing chunks short or
     * empty; total itself is a whole number of granules (the public entry
     * points check), so every chunk boundary stays on one. */
    const size_t chunk_count = (count + nranks - 1) / nranks;
    const size_t chunk_bytes = align_up(comm, chunk_count * elem_size);

    const int send_to   = (rank + 1) % nranks;
    const int recv_from = (rank - 1 + nranks) % nranks;

    kccl_result_t ret = KCCL_SUCCESS;
    int posted = 0;      /* set below; read at cleanup */

    /* Accumulator.  Both paths reuse comm->scratch_ptr, which the plugin
     * allocated once at comm_create, and fall back to a dynamic allocation only
     * when the message exceeds scratch capacity.
     *
     * A malloc(total)/free() on *every call* would be far more expensive on
     * the CPU path.  Past glibc's 128 KB mmap threshold that hands back fresh
     * anonymous pages each time, so a 64 MB AllReduce pays ~16 K first-touch
     * page faults on the way in and a munmap TLB shootdown on the way out —
     * per call.  It dominates the large-message path: a pthread
     * microbenchmark of the same ring step sustains 12.8 GB/s at 64 MB where
     * a per-call allocation delivers 3.95. */
    const int use_device_mem = comm->device_mem;
    kccl_memory_t work_mem   = NULL;  /* non-NULL only on fallback device alloc */
    int   work_malloced      = 0;     /* set only on fallback host alloc */
    void* work = NULL;

    /* Out-of-place needs no accumulator at all.
     *
     * Copying the whole sendbuf into `work` up front, reducing there, and
     * copying the owned chunk back out costs S bytes in and S/N bytes out, on
     * top of the ring's own traffic.  Phase profiling (KCCL_RING_PROFILE=1)
     * puts those two copies at ~33% of every call, at every size:
     *
     *     16 MB, per call:  init 850 us  put 1288  sync 7.5  reduce 735  tail 205
     *
     * They are avoidable whenever sendbuf and recvbuf are distinct.  A rank's
     * first ring send is its untouched sendbuf chunk, and every later send is a
     * chunk it accumulated in the step before — so the accumulation can happen
     * in recvbuf itself:
     *
     *     step 0 : send sendbuf[c0];  recvbuf[c1] += sendbuf[c1]
     *     step s : send recvbuf[cs];  recvbuf[cs+1] += sendbuf[cs+1]
     *
     * which leaves the owned chunk already reduced in recvbuf, so the tail copy
     * goes too.  In-place (sendbuf == recvbuf) on the host saves only the
     * operands peers will overwrite — every chunk but the one indexed by our
     * rank, which reduce-scatter never receives — and otherwise runs the same
     * schedule with `work` as the operand.  The device path keeps a full
     * accumulator: its tail copy is also what waits for the last reduce.
     *
     * The accumulator exists for the reduce-scatter half only; an AllGather-only
     * call reduces nothing and never needs it (and is called with sendbuf NULL). */
    const int inplace = do_rs && (sendbuf == recvbuf);
    const int accum_in_work = inplace && use_device_mem;

    if (inplace) {
        if (comm->scratch_ptr && total <= comm->scratch_size) {
            work = comm->scratch_ptr;
        } else if (use_device_mem) {
            ret = comm->ops->mem_alloc(&work_mem, total, KCCL_MEM_DEVICE);
            if (ret != KCCL_SUCCESS) return ret;
            work = *(void**)work_mem;
        } else {
            work = malloc(total);
            if (!work) return KCCL_ERR_OUT_OF_MEMORY;
            work_malloced = 1;
        }

        RP_T(t_init);
        if (use_device_mem) {
            if (!comm->ops->mem_copy) {
                if (work_mem) comm->ops->mem_free(work_mem);
                return KCCL_ERR_NOT_SUPPORTED;
            }
            ret = comm->ops->mem_copy(work, sendbuf, total);
            if (ret != KCCL_SUCCESS) {
                if (work_mem) comm->ops->mem_free(work_mem);
                return ret;
            }
        } else {
            size_t own_off = (size_t)rank * chunk_bytes;
            if (own_off > total) own_off = total;
            const size_t own_size = _chunk_size(total, chunk_bytes, own_off);
            host_copy(comm, work, sendbuf, own_off);
            host_copy(comm, (char*)work + own_off + own_size,
                      (const char*)sendbuf + own_off + own_size,
                      total - own_off - own_size);
        }
        RP_ADD(init, t_init);
    } else if (do_rs && use_device_mem && !comm->ops->mem_copy) {
        return KCCL_ERR_NOT_SUPPORTED;
    }
    if (ring_prof_on()) { tl_ring_prof.calls++; tl_ring_prof.bytes = total; }

    /* Pre-barrier: ensures every rank has finished
     * memcpy(work, sendbuf) before any RS PUT can overwrite a peer's recvbuf.
     * Uses release/acquire atomics in signal/wait, so each rank's work copy
     * is visible to its peers once the barrier completes.
     * Without this, a fast rank's RS PUT can race with a slow rank's work init
     * when sendbuf == recvbuf (in-place allreduce). */
    ret = comm_barrier(comm, stream);
    if (ret != KCCL_SUCCESS) goto cleanup;

    /* peer_next_recvbuf: remote target for our PUTs */
    void* peer_next_recv = comm->peer_bufs[send_to];
    if (!peer_next_recv) {
        fprintf(stderr,
            "[KCCL] allreduce_ring: peer_bufs[%d] not set. "
            "Call kccl_comm_register_peer_buf or kccl_comm_exchange_peer_info first.\n",
            send_to);
        ret = KCCL_ERR_INVALID_ARGUMENT;
        goto cleanup;
    }

    /* ── Phase 1: ReduceScatter ──────────────────────────────────────────
     * At step s, rank r:
     *   send_chunk = (rank - s + N) % N  ← chunk we currently own in work
     *   recv_chunk = (rank - s - 1 + N) % N  ← chunk we will receive and accumulate
     *
     * PUT work[send_chunk]  → peer_next.recvbuf[send_chunk]
     * wait for peer_prev to PUT peer_prev.work[recv_chunk] → our recvbuf[recv_chunk]
     * reduce: work[recv_chunk] += recvbuf[recv_chunk]
     * ──────────────────────────────────────────────────────────────────── */
    /* Every rank derives the same piece count, because each piece is
     * signalled, empty or not. */
    size_t piece = ring_piece_bytes() / elem_size * elem_size;
    if (piece == 0 || piece > chunk_bytes) piece = chunk_bytes;
    const int npieces = use_device_mem || piece == 0
                      ? 1 : (int)((chunk_bytes + piece - 1) / piece);
    /* Posted signals keep several pieces on the wire.  Puts posted so far
     * read their sources until the flush before returning. */
    posted = !use_device_mem && nranks > 1 && comm->has_posted;
    int ag_started = 0;

    for (int step = 0; do_rs && step < nranks - 1; step++) {
        int send_chunk = ((rank - step) % nranks + nranks) % nranks;
        int recv_chunk = ((rank - step - 1) % nranks + nranks) % nranks;

        size_t send_off  = (size_t)send_chunk * chunk_bytes;
        size_t recv_off  = (size_t)recv_chunk * chunk_bytes;
        size_t send_size = _chunk_size(total, chunk_bytes, send_off);
        size_t recv_size = _chunk_size(total, chunk_bytes, recv_off);
        /* An empty chunk still signals: the counters count every step. */

        /* What we send this step:
         *   device in-place — always the accumulator
         *   otherwise       — sendbuf on step 0, then the chunk we accumulated
         *                     into recvbuf on the step before. */
        void* send_base = accum_in_work ? work
                        : (step == 0 ? (void*)(uintptr_t)sendbuf : recvbuf);
        const char* operand = inplace ? (const char*)work : (const char*)sendbuf;

        if (posted) {
            /* Keep `window` pieces posted ahead of the one being reduced.  On
             * the last step a reduced piece of our own chunk is final, so it
             * goes out at once as all-gather data; the all-gather signal
             * follows every reduce-scatter one, keeping the counts in order. */
            const int fuse = do_ag && step == nranks - 2;
            int next = 0;
            for (int j = 0; j < npieces; j++) {
                for (; next < npieces && next < j + ring_window(); next++) {
                    const size_t plen = piece_len(send_size, piece, next);
                    RP_T(t_put);
                    if (plen)
                        RING_PUT(send_to, send_base, peer_next_recv,
                                 send_off + (size_t)next * piece, plen, dtype);
                    RP_ADD(put, t_put);
                    ret = comm->ext->signal_post(comm->channels[send_to], send_to,
                                                 comm->semaphores[send_to], stream);
                    if (ret != KCCL_SUCCESS) goto cleanup;
                }
                RP_T(t_sync);
                comm->recv_counters[recv_from]++;
                ret = comm->ops->wait(comm->channels[recv_from], recv_from,
                                      comm->semaphores[rank],
                                      comm->recv_counters[recv_from],
                                      KCCL_WAIT_TIMEOUT_US, stream);
                RP_ADD(sync, t_sync);
                if (ret != KCCL_SUCCESS) goto cleanup;
                const size_t poff = (size_t)j * piece;
                const size_t rlen = piece_len(recv_size, piece, j);
                RP_T(t_red);
                if (rlen)
                    host_reduce(comm, (char*)recvbuf + recv_off + poff,
                                operand + recv_off + poff, rlen / elem_size, dtype, op);
                RP_ADD(reduce, t_red);
                if (fuse && rlen)
                    RING_PUT(send_to, recvbuf, peer_next_recv, recv_off + poff, rlen, dtype);
            }
            ag_started = fuse;
            continue;
        }

        if (!use_device_mem) {
            /* recvbuf[recv_chunk] += operand[recv_chunk], piece by piece:
             * put piece j, reduce piece j - 1 while it is on the wire, then
             * signal piece j and wait for the peer's. */
            size_t prev_off = 0, prev_len = 0;
            for (int j = 0; j < npieces; j++) {
                const size_t poff = (size_t)j * piece;
                const size_t plen = piece_len(send_size, piece, j);
                RP_T(t_put);
                if (plen)
                    RING_PUT(send_to, send_base, peer_next_recv, send_off + poff,
                             plen, dtype);
                RP_ADD(put, t_put);
                RP_T(t_red);
                if (prev_len)
                    host_reduce(comm, (char*)recvbuf + recv_off + prev_off,
                                operand + recv_off + prev_off,
                                prev_len / elem_size, dtype, op);
                RP_ADD(reduce, t_red);
                RP_T(t_sync);
                RING_SYNC(send_to, recv_from);
                RP_ADD(sync, t_sync);
                prev_off = poff;
                prev_len = piece_len(recv_size, piece, j);
            }
            RP_T(t_red);
            if (prev_len)
                host_reduce(comm, (char*)recvbuf + recv_off + prev_off,
                            operand + recv_off + prev_off,
                            prev_len / elem_size, dtype, op);
            RP_ADD(reduce, t_red);
            continue;
        }

        RP_T(t_put);
        if (send_size)
            RING_PUT(send_to, send_base, peer_next_recv, send_off, send_size, dtype);
        RP_ADD(put, t_put);

        /* Signal send_to, wait for recv_from to signal us */
        RP_T(t_sync);
        RING_SYNC(send_to, recv_from);
        RP_ADD(sync, t_sync);

        /* peer_prev PUT its chunk into our recvbuf[recv_chunk].  Accumulate:
         *   device in-place — work[recv_chunk]    += recvbuf[recv_chunk]
         *   host in-place   — recvbuf[recv_chunk] += work[recv_chunk]
         *   out-of-place    — recvbuf[recv_chunk] += sendbuf[recv_chunk] */
        void*       red_dst = accum_in_work ? kptr(comm, work, recv_off)
                                            : kptr(comm, recvbuf, recv_off);
        const void* red_src = accum_in_work ? kptr(comm, recvbuf, recv_off)
                                            : kptr(comm, operand, recv_off);

        RP_T(t_red);
        if (recv_size && use_device_mem) {
            /* Use plugin reduce primitive (dispatches to CUDA kernel for GPU) */
            kccl_buffer_t dst_b = { .ptr = red_dst,
                                    .size = recv_size, .dtype = dtype,
                                    .count = recv_size / elem_size };
            kccl_buffer_t src_b = { .ptr = (void*)(uintptr_t)red_src,
                                    .size = recv_size, .dtype = dtype,
                                    .count = recv_size / elem_size };
            ret = comm->ops->reduce(NULL, rank, &dst_b, &src_b,
                                    recv_size / elem_size, dtype, op, stream);
            if (ret != KCCL_SUCCESS) goto cleanup;
        } else if (recv_size) {
            cpu_local_reduce(red_dst, red_src, recv_size / elem_size, dtype, op);
        }
        RP_ADD(reduce, t_red);
    }

    /* After ReduceScatter: work[my_chunk] is fully reduced.
     * my_chunk = recv_chunk of last step = (rank + 1) % nranks */
    if (my_chunk_out) *my_chunk_out = (rank + 1) % nranks;

    /* Only the device accumulator has a result to copy back. */
    if (accum_in_work) {
        int my_chunk = (rank + 1) % nranks;
        size_t my_off  = (size_t)my_chunk * chunk_bytes;
        size_t my_size = _chunk_size(total, chunk_bytes, my_off);
        if (my_size > 0) {
            RP_T(t_tail);
            if (use_device_mem) {
                kccl_result_t cr = comm->ops->mem_copy(kptr(comm, recvbuf, my_off),
                                                       kptr(comm, work, my_off), my_size);
                /* The GPU path has always carried on past a failed copy. */
                if (no_host_touch(comm)) ret = cr;
            } else {
                memcpy((char*)recvbuf + my_off, (char*)work + my_off, my_size);
            }
            RP_ADD(tail, t_tail);
            if (ret != KCCL_SUCCESS) goto cleanup;
        }
    }

    /* ── Phase 2: AllGather ──────────────────────────────────────────────
     * At step s, rank r:
     *   send_chunk = (rank + 1 - s + N) % N  ← chunk we send (reduced result)
     *   (recv_chunk = (rank - s + N) % N arrives via peer_prev's PUT)
     *
     * PUT recvbuf[send_chunk] → peer_next.recvbuf[send_chunk]
     * No reduce — the PUT directly places the correct data.
     * ──────────────────────────────────────────────────────────────────── */
    for (int step = 0; do_ag && step < nranks - 1; step++) {
        int send_chunk = ((rank + 1 - step) % nranks + nranks) % nranks;

        size_t send_off  = (size_t)send_chunk * chunk_bytes;
        size_t send_size = _chunk_size(total, chunk_bytes, send_off);

        /* PUT our reduced chunk to peer_next's recvbuf slot */
        RP_T(t_put2);
        if (send_size && !(step == 0 && ag_started))
            RING_PUT(send_to, recvbuf, peer_next_recv, send_off, send_size, dtype);
        RP_ADD(put, t_put2);

        RP_T(t_sync2);
        if (posted) {
            ret = comm->ext->signal_post(comm->channels[send_to], send_to,
                                         comm->semaphores[send_to], stream);
            if (ret != KCCL_SUCCESS) goto cleanup;
            comm->recv_counters[recv_from]++;
            ret = comm->ops->wait(comm->channels[recv_from], recv_from,
                                  comm->semaphores[rank], comm->recv_counters[recv_from],
                                  KCCL_WAIT_TIMEOUT_US, stream);
            if (ret != KCCL_SUCCESS) goto cleanup;
        } else {
            RING_SYNC(send_to, recv_from);
        }
        RP_ADD(sync, t_sync2);
    }

    /* Our puts may still be reading recvbuf, which AVG rescales below. */
    if (posted) {
        ret = comm->ext->flush(comm->channels[send_to], send_to);
        if (ret != KCCL_SUCCESS) goto cleanup;
    }

    /* A stream-ordered plugin has so far only *enqueued* the collective.
     * Quiesce once here, so the API boundary keeps its contract — callers get a
     * completed AllReduce on return — without the per-step host round trips
     * that contract would otherwise cost.
     *
     * Both hooks are needed: stream_sync covers the stream the caller named
     * (accumulator copies, reduce kernels), device_sync covers the streams the
     * framework never sees (the plugin's per-channel DMA streams). */
    if (comm->ops->stream_ordered_sync) {
        if (comm->ops->stream_sync) {
            ret = comm->ops->stream_sync(stream);
            if (ret != KCCL_SUCCESS) goto cleanup;
        }
        if (comm->ops->device_sync) {
            ret = comm->ops->device_sync(stream);
            if (ret != KCCL_SUCCESS) goto cleanup;
        }
    }

    /* ── AVG post-processing ──
     * Only a complete AllReduce has the whole buffer to scale.  A half-ring
     * caller divides once, after its own inter-node exchange. */
    if (op == KCCL_REDUCE_AVG && do_rs && do_ag)
        avg_scale(comm, recvbuf, count, dtype, nranks);

cleanup:
    /* On an error nothing may still read our buffers after we return. */
    if (ret != KCCL_SUCCESS && posted)
        comm->ext->flush(comm->channels[send_to], send_to);
    /* Free only what this call allocated.  work == comm->scratch_ptr in the
     * common case and must survive. */
    if (work_mem)          comm->ops->mem_free(work_mem);
    else if (work_malloced) free(work);
    return ret;
}

static kccl_result_t kccl_allreduce_ring(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_impl_t* comm, kccl_stream_t stream)
{
    return kccl_allreduce_ring_phases(sendbuf, recvbuf, count, dtype, op,
                                      comm, stream, RING_PHASE_ALL, NULL);
}

/* ─────────────────────────────────────────────────────────────────────────
 * kccl_allreduce_rh  (Recursive Halving-Doubling, N must be power-of-2)
 *
 * Latency-optimal for small messages: O(log N) steps vs O(N) for Ring.
 * Step k: rank r exchanges with peer = r XOR (1 << k).
 *
 * NOTE: Falls back to Ring if nranks is not a power of two.
 * ───────────────────────────────────────────────────────────────────────── */
static int is_power_of_two(int n) { return n > 0 && (n & (n - 1)) == 0; }

/* Recursive-Halving tracing, off unless KCCL_RH_DEBUG is set to a value other
 * than "0".
 *
 * These traces print once per step per rank on the *small message* path — the
 * one place where a few microseconds of stderr actually shows up — so they
 * must stay off for any measurement; enabled, they distort the CPU-plugin
 * small-message latency. */
static int rh_dbg(void) {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("KCCL_RH_DEBUG");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v;
}

static kccl_result_t kccl_allreduce_rh(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_impl_t* comm, kccl_stream_t stream)
{
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t total     = count * elem_size;
    kccl_result_t ret      = KCCL_SUCCESS;

    if (!is_power_of_two(nranks))
        return kccl_allreduce_ring(sendbuf, recvbuf, count, dtype, op, comm, stream);

    if (sendbuf != recvbuf)
        memcpy(recvbuf, sendbuf, total);

    /* tmp: saves our half before peer's PUT overwrites recvbuf[my_off].
     * Without this save, the reduce step has no access to our original data.
     *
     * Reuse the communicator's scratch rather than malloc()ing per call.  This
     * path serves every AllReduce below KCCL_RING_THRESHOLD, so a fresh
     * allocation (plus first-touch page faults on a buffer the allocator has
     * just handed back) lands squarely on the small-message latency path — it
     * showed up as a visible dip at 64 KB where the Ring path at 256 KB was
     * 2.7x faster despite moving 4x the data. */
    void* tmp        = NULL;
    int   tmp_malloced = 0;
    if (comm->scratch_ptr && total <= comm->scratch_size) {
        tmp = comm->scratch_ptr;
    } else {
        tmp = malloc(total);
        if (!tmp) return KCCL_ERR_OUT_OF_MEMORY;
        tmp_malloced = 1;
    }

    /* Track RS steps so AllGather can traverse them in reverse. */
    typedef struct { int peer; size_t my_off; size_t my_cnt; } rh_step_t;
    rh_step_t steps[30]; /* log2(2^30) = 30 covers all practical rank counts */
    int nsteps = 0;

    /* ── Phase 1: Recursive Halving (ReduceScatter) ─────────────────────── */
    size_t send_count  = count;
    size_t send_offset = 0;

    for (int mask = nranks >> 1; mask > 0; mask >>= 1) {
        int peer = rank ^ mask;
        if (peer >= nranks) continue;

        if (!comm->peer_bufs[peer]) {
            fprintf(stderr, "[KCCL] allreduce_rh: peer_bufs[%d] not set.\n", peer);
            ret = KCCL_ERR_INVALID_ARGUMENT;
            goto cleanup;
        }

        size_t half = send_count / 2;
        size_t my_off, peer_off, my_cnt, peer_cnt;

        if (rank < peer) {
            my_off   = send_offset + half * elem_size;
            my_cnt   = send_count - half;
            peer_off = send_offset;
            peer_cnt = half;
        } else {
            my_off   = send_offset;
            my_cnt   = half;
            peer_off = send_offset + half * elem_size;
            peer_cnt = send_count - half;
        }

        /* Save our half BEFORE peer's PUT overwrites recvbuf[my_off].
         *
         * Race hazard: peer concurrently PUTs its half into our recvbuf[my_off].
         * We must complete this save BEFORE any peer PUT can land.  Fix: emit a
         * mini-barrier (signal + wait) after the save so that every rank has
         * finished saving before any rank starts its PUT.  This uses one extra
         * recv_counter slot per RS step but is race-free for all N. */
        memcpy((char*)tmp + my_off, (char*)recvbuf + my_off, my_cnt * elem_size);

        if (dtype == KCCL_DTYPE_FLOAT32) {
            float v0 = *(float*)((char*)recvbuf + my_off);
            float t0 = *(float*)((char*)tmp     + my_off);
            if (rh_dbg()) fprintf(stderr, "[RHRS] rank=%d peer=%d my_off=%zu peer_off=%zu "
                    "recvbuf[my_off[0]]=%.1f  tmp[my_off[0]]=%.1f  "
                    "lb_ptr[0]=%.1f\n",
                    rank, peer, my_off, peer_off, v0, t0,
                    *(float*)((char*)recvbuf + peer_off));
        }

        /* ── Mini-barrier: all saves done before any PUT ── */
        ret = comm->ops->signal(comm->channels[peer], peer,
                                comm->semaphores[peer], stream);
        if (ret != KCCL_SUCCESS) goto cleanup;
        comm->recv_counters[peer]++;
        ret = comm->ops->wait(comm->channels[peer], peer,
                              comm->semaphores[rank],
                              comm->recv_counters[peer], KCCL_WAIT_TIMEOUT_US, stream);
        if (ret != KCCL_SUCCESS) goto cleanup;

        kccl_buffer_t lb = {
            .ptr   = (char*)recvbuf + peer_off,
            .size  = peer_cnt * elem_size, .dtype = dtype, .count = peer_cnt };
        kccl_buffer_t rb = {
            .ptr   = (char*)comm->peer_bufs[peer] + peer_off,
            .size  = peer_cnt * elem_size, .dtype = dtype, .count = peer_cnt };

        if (dtype == KCCL_DTYPE_FLOAT32) {
            if (rh_dbg()) fprintf(stderr, "[RHRS] rank=%d  before PUT: lb[0]=%.1f  "
                    "rb_addr=%p lb_addr=%p same=%d\n",
                    rank, *(float*)lb.ptr, rb.ptr, lb.ptr,
                    (rb.ptr == lb.ptr));
        }

        ret = comm->ops->put(comm->channels[peer], peer, &lb, &rb,
                             peer_cnt * elem_size, stream);
        if (ret != KCCL_SUCCESS) goto cleanup;

        ret = comm->ops->signal(comm->channels[peer], peer,
                                comm->semaphores[peer], stream);
        if (ret != KCCL_SUCCESS) goto cleanup;
        comm->recv_counters[peer]++;
        ret = comm->ops->wait(comm->channels[peer], peer,
                              comm->semaphores[rank],
                              comm->recv_counters[peer], KCCL_WAIT_TIMEOUT_US, stream);
        if (ret != KCCL_SUCCESS) goto cleanup;

        if (dtype == KCCL_DTYPE_FLOAT32) {
            if (rh_dbg()) fprintf(stderr, "[RHRS] rank=%d  after PUT+wait: "
                    "recvbuf[my_off[0]]=%.1f  tmp[my_off[0]]=%.1f\n",
                    rank,
                    *(float*)((char*)recvbuf + my_off),
                    *(float*)((char*)tmp     + my_off));
        }

        /* recvbuf[my_off] = peer's data; tmp[my_off] = our original data.
         * Reduce: recvbuf[my_off] op= tmp[my_off]  (commutative ops: order irrelevant) */
        cpu_local_reduce((char*)recvbuf + my_off,
                         (char*)tmp     + my_off,
                         my_cnt, dtype, op);

        if (dtype == KCCL_DTYPE_FLOAT32) {
            if (rh_dbg()) fprintf(stderr, "[RHRS] rank=%d  after reduce: "
                    "recvbuf[my_off[0]]=%.1f\n",
                    rank, *(float*)((char*)recvbuf + my_off));
        }

        steps[nsteps++] = (rh_step_t){ peer, my_off, my_cnt };
        send_offset = my_off;
        send_count  = my_cnt;
    }

    /* ── Phase 2: Recursive Doubling (AllGather) ─────────────────────────── *
     * Reverse the RS steps.  At step s, rank owns recvbuf[steps[s].my_off..].
     * Exchange with peer: PUT our chunk to peer's recvbuf at the same offset;
     * peer PUTs their chunk to our recvbuf at their offset.  No reduce needed.
     * ──────────────────────────────────────────────────────────────────────── */
    for (int s = nsteps - 1; s >= 0; s--) {
        int    peer     = steps[s].peer;
        size_t my_off   = steps[s].my_off;
        size_t my_cnt   = steps[s].my_cnt;
        size_t my_bytes = my_cnt * elem_size;

        if (!comm->peer_bufs[peer]) {
            ret = KCCL_ERR_INVALID_ARGUMENT;
            goto cleanup;
        }

        kccl_buffer_t lb = {
            .ptr = (char*)recvbuf + my_off,
            .size = my_bytes, .dtype = dtype, .count = my_cnt };
        kccl_buffer_t rb = {
            .ptr = (char*)comm->peer_bufs[peer] + my_off,
            .size = my_bytes, .dtype = dtype, .count = my_cnt };

        if (dtype == KCCL_DTYPE_FLOAT32) {
            if (rh_dbg()) fprintf(stderr, "[RHAG] rank=%d  PUT: lb[0]=%.1f → rb_addr=%p  "
                    "my_off=%zu\n",
                    rank, *(float*)lb.ptr, rb.ptr, my_off);
        }

        ret = comm->ops->put(comm->channels[peer], peer, &lb, &rb,
                             my_bytes, stream);
        if (ret != KCCL_SUCCESS) goto cleanup;

        ret = comm->ops->signal(comm->channels[peer], peer,
                                comm->semaphores[peer], stream);
        if (ret != KCCL_SUCCESS) goto cleanup;
        comm->recv_counters[peer]++;
        ret = comm->ops->wait(comm->channels[peer], peer,
                              comm->semaphores[rank],
                              comm->recv_counters[peer], KCCL_WAIT_TIMEOUT_US, stream);
        if (ret != KCCL_SUCCESS) goto cleanup;

        if (dtype == KCCL_DTYPE_FLOAT32) {
            if (rh_dbg()) fprintf(stderr, "[RHAG] rank=%d  after wait: recvbuf[0]=%.1f  "
                    "recvbuf[my_off/4]=%.1f\n",
                    rank,
                    *(float*)recvbuf,
                    *(float*)((char*)recvbuf + my_off));
        }
        /* peer PUT their reduced chunk directly into our recvbuf — no reduce. */
    }

    /* ── AVG post-processing ── */
    if (op == KCCL_REDUCE_AVG) avg_scale(comm, recvbuf, count, dtype, nranks);

cleanup:
    if (tmp_malloced) free(tmp);
    return ret;
}

/* ═════════════════════════════════════════════════════════════════════════
 * kccl_allreduce_oneshot  (direct all-to-all exchange, small messages)
 *
 * Why this exists.  Below ~1 MB an AllReduce costs what its *synchronisation*
 * costs, not what its transfer costs.  Measured on the evaluation testbed
 * (A5000 x4, one channel, 50 iterations) the flat ring is flat in exactly the
 * wrong way — 62.0 us at 8 KiB and 69.6 us at 256 KiB, a 32x growth in payload
 * for 12% growth in time.  The payload is not what is being paid for.
 *
 * What is being paid for is round count.  Every ring step ends in a
 * signal/wait pair, and on the GPU plugin each pair is a host round trip
 * (gpu_signal blocks on the channel's DMA event, gpu_wait spins on the
 * counter).  For N ranks the flat ring runs
 *
 *     log2(N) pre-barrier rounds  +  2(N-1) data rounds
 *
 * = 8 rounds at N=4.  Recursive halving-doubling does not help here: its
 * per-step mini-barrier puts it at 8 rounds too (see kccl_allreduce_rh), and
 * the hierarchy's level barriers likewise.  The only way to cut the count
 * materially at small N is to stop routing data through intermediaries.
 *
 * One-shot does that.  Each rank PUTs its whole operand straight into a
 * private inbox in every peer, everyone publishes once, and the reduction is
 * then a purely local read of N-1 buffers:
 *
 *     round 1 : flat entry barrier   (N-1 signals, N-1 waits)
 *     round 2 : N-1 PUTs, N-1 signals, N-1 waits
 *     local   : recvbuf = sendbuf + sum(inbox[q])
 *
 * 2 rounds instead of 8.  The trade is bandwidth: each rank ships (N-1)xS
 * bytes where the ring ships 2(N-1)/N x S, so one-shot is 2x the wire traffic
 * at N=4.  That is why it is capped by KCCL_ONESHOT_MAX — above the crossover
 * the ring's bandwidth optimality wins and this path must not be taken.
 *
 * L1 plugin contract unchanged.  Only put / signal / wait / reduce are used, exactly
 * as the ring uses them, so this adds nothing to what a plugin must implement
 * and stays portable across every backend.
 *
 * ── Buffer layout ────────────────────────────────────────────────────────
 * Inside each rank's *registered* receive buffer, with A the fixed anchor of
 * oneshot_anchor() — the largest message this path will carry:
 *
 *     [0, S)                      the result (recvbuf, what the caller sees)
 *     [A*(1+q), A*(1+q)+S)        inbox for rank q's operand
 *
 * so the span needed is A*(1+N), which kccl_allreduce_direct_reserve()
 * reports and oneshot_usable() enforces against what every peer registered.
 * Rank q's own slot is left unused; indexing inboxes by absolute rank keeps
 * the offset arithmetic identical on every rank, which matters because the
 * sender computes it, not the receiver.
 *
 * ── Why the entry barrier is not optional ────────────────────────────────
 * It is tempting to drop it: no rank writes another rank's *result* region,
 * so within one call the inboxes cannot collide.  The hazard is between
 * calls.  Nothing stops a fast rank from returning, being called again, and
 * PUTting into a peer that is still reducing the previous call's inboxes —
 * and because the layout is derived from S, a later call at a different size
 * lands its inboxes on top of an earlier call's result region.  The barrier
 * is what makes "everyone has left the previous call" true before any PUT of
 * this one, and it is the same invariant the ring's pre-barrier maintains.
 *
 * It is *flat*, though, not recursive-doubling.  Recursive doubling is
 * log2(N) dependent rounds; flat is N-1 signals that all fly at once followed
 * by N-1 waits that are all satisfiable at once — one round, not two, at
 * N=4.  Recursive doubling only pays off at ranks counts this path never
 * sees.
 * ═════════════════════════════════════════════════════════════════════════ */

/* ── Where each schedule stops paying ─────────────────────────────────────
 *
 * The ceilings are rank-count dependent because the traffic penalty is.  Each
 * rank ships (N-1)S under one-shot against the ring's 2(N-1)S/N, a factor of
 * N/2 — which is *1* at N=2 and 2 at N=4.  So at N=2 one-shot is strictly
 * better than the ring (same bytes, fewer rounds) and its ceiling is set only
 * by when transfer starts to dominate; at N=4 it is set by the doubled bytes,
 * and much lower.  Two-shot always ships exactly the ring's bytes, so it has
 * no penalty to bound — but at N=2 it degenerates into the ring plus a
 * barrier, which is why it is off there.
 *
 * Measured on the evaluation testbed (A5000 x4, one channel, 50 iterations,
 * per-call us; ring / one-shot / two-shot):
 *
 *   N=2    32 KiB  18.7 / 12.9 / 21.0      N=4    32 KiB  60.6 / 30.2 / 47.0
 *         256 KiB  23.5 / 17.2 / 24.9            128 KiB  64.7 / 43.3 / 49.4
 *           1 MiB  38.5 / 33.1 / 39.5            192 KiB  67.4 / 53.6 / 50.2
 *           2 MiB  60.2 / 54.0 / 60.3            256 KiB  71.0 / 63.9 / 54.0
 *           4 MiB 108.3 /111.8 /111.0              1 MiB 115.1 /183.3 /115.4
 *
 * giving one-shot <= 2 MiB and no two-shot at N=2; one-shot <= 128 KiB and
 * two-shot <= 1 MiB at N=4.  Above 4 ranks is not reachable on this testbed
 * (4 GPUs per node), so those ceilings are extrapolated in the safe
 * direction — toward the ring, which is the schedule every large-message
 * result is measured with.
 *
 * KCCL_ONESHOT_MAX / KCCL_TWOSHOT_MAX override the ceilings in bytes; 0
 * disables that schedule, and setting both to 0 keeps every message on the
 * ring. */
/* Read the override once and keep it.
 *
 * These are consulted once per peer per round, deep inside the path whose
 * whole point is that it costs tens of microseconds — and getenv() is a linear
 * scan of an environment that, in a framework worker process, is not small.  -2 means not
 * yet read, -1 means read and unset.  Two threads racing to fill the cache
 * write the same value, which is why no lock is needed. */
static long long env_override(const char* name, long long* cache)
{
    if (*cache == -2) {
        const char* e = getenv(name);
        *cache = (e && *e) ? atoll(e) : -1;
    }
    return *cache;
}

static size_t oneshot_max(int nranks)
{
    static long long cached = -2;
    long long v = env_override("KCCL_ONESHOT_MAX", &cached);
    if (v >= 0) return (size_t)v;
    return (nranks <= 2) ? (size_t)(2u << 20)     /* 2 MiB   */
         : (nranks <= 4) ? (size_t)(128u << 10)   /* 128 KiB */
                         : (size_t)(32u << 10);   /* 32 KiB, extrapolated */
}

static size_t twoshot_max(int nranks)
{
    static long long cached = -2;
    long long v = env_override("KCCL_TWOSHOT_MAX", &cached);
    if (v >= 0) return (size_t)v;
    return (nranks <= 2) ? (size_t)0              /* == ring + a barrier */
                         : (size_t)(1u << 20);    /* 1 MiB */
}

/* Where the inbox area starts — a *fixed* offset, not one derived from the
 * message size, and that is the whole point.
 *
 * With inboxes at S*(1+q) the layout moves when S moves, and a communicator
 * does not see one size.  A later, smaller call would then place its inboxes
 * inside the region an earlier, larger call is still handing back: the peer
 * DMA that fills an inbox is issued by another rank against our memory and is
 * ordered against nothing on our stream, so it can land while the caller's own
 * read of its result — a framework's copy out of the scratch buffer, for instance —
 * is still queued.  Anchoring every inbox above the largest message this path
 * will ever carry makes the result region and the inbox area disjoint for
 * every pair of sizes, which is a property of the layout rather than of the
 * timing.  The cost is a fixed reservation instead of a proportional one. */
static inline size_t oneshot_anchor(int nranks)
{
    const size_t os = oneshot_max(nranks), ts = twoshot_max(nranks);
    return os > ts ? os : ts;
}

static inline size_t oneshot_inbox_off(int nranks, int src)
{
    return oneshot_anchor(nranks) * (size_t)(1 + src);
}

/* Registered receive-buffer span the direct-exchange layout needs. */
size_t kccl_allreduce_direct_reserve(int nranks)
{
    if (nranks < 2) return 0;
    return oneshot_anchor(nranks) * (size_t)(1 + nranks);
}

/* Can this communicator serve a direct-exchange AllReduce?
 *
 * Every peer must have registered a receive buffer with room for the inbox
 * area, and must have a semaphore we can credit.  Our own side is checked
 * too: kccl_comm_exchange_peer_info registers self, but a bootstrap that
 * registers only peers (as a framework backend may) leaves that slot empty, so
 * fall back to the configured buffer ceiling — every rank allocates the same
 * size, which is the same symmetry the ring already relies on. */
static int oneshot_usable(const kccl_comm_impl_t* comm)
{
    const int    nranks = comm->nranks;
    const size_t need   = kccl_allreduce_direct_reserve(nranks);

    if (!comm->peer_bufs || !comm->peer_buf_sizes || !comm->semaphores)
        return 0;
    if (!comm->semaphores[comm->rank])
        return 0;

    size_t mine = comm->peer_buf_sizes[comm->rank];
    if (!mine) mine = comm->cfg.max_buffer_size;
    if (mine < need) return 0;

    for (int q = 0; q < nranks; q++) {
        if (q == comm->rank) continue;
        if (!comm->peer_bufs[q] || comm->peer_buf_sizes[q] < need) return 0;
        if (!comm->semaphores[q]) return 0;
    }
    return 1;
}

/* One synchronisation round against every peer at once.
 *
 * Signals first, waits second — deliberately.  Interleaving them would
 * serialise the round into N-1 dependent hops; issuing every credit before
 * blocking on any lets them overlap, which is the whole point of preferring a
 * flat round over recursive doubling at these rank counts.
 *
 * Used both as the entry barrier and as the publish/collect step of the data
 * rounds: they are the same operation, differing only in what was enqueued
 * before the signal. */
static kccl_result_t oneshot_round(kccl_comm_impl_t* comm, kccl_stream_t stream)
{
    const int rank   = comm->rank;
    const int nranks = comm->nranks;
    kccl_result_t ret;

    for (int q = 0; q < nranks; q++) {
        if (q == rank) continue;
        ret = comm->ops->signal(comm->channels[q], q,
                                comm->semaphores[q], stream);
        if (ret != KCCL_SUCCESS) return ret;
    }
    for (int q = 0; q < nranks; q++) {
        if (q == rank) continue;
        comm->recv_counters[q]++;
        ret = comm->ops->wait(comm->channels[q], q, comm->semaphores[rank],
                              comm->recv_counters[q], KCCL_WAIT_TIMEOUT_US,
                              stream);
        if (ret != KCCL_SUCCESS) return ret;
    }
    return KCCL_SUCCESS;
}

/* Stream-ordered local copy.
 *
 * A channel-less put is self-loopback in the plugin contract.  mem_copy would
 * be wrong here: on the GPU plugin it synchronises the host, which is
 * precisely the cost these schedules exist to remove. */
static kccl_result_t oneshot_local_copy(kccl_comm_impl_t* comm,
                                        void* dst, const void* src,
                                        size_t nbytes, kccl_dtype_t dtype,
                                        kccl_stream_t stream)
{
    const size_t esz = kccl_dtype_size(dtype);
    kccl_buffer_t lb = { .ptr = (void*)(uintptr_t)src, .size = nbytes,
                         .dtype = dtype, .count = nbytes / esz };
    kccl_buffer_t rb = { .ptr = dst, .size = nbytes,
                         .dtype = dtype, .count = nbytes / esz };
    return comm->ops->put(NULL, comm->rank, &lb, &rb, nbytes, stream);
}

/* dst += src, on the caller's stream (or on the CPU for a host communicator). */
static kccl_result_t oneshot_accumulate(kccl_comm_impl_t* comm,
                                        void* dst, const void* src,
                                        size_t nelem, kccl_dtype_t dtype,
                                        kccl_reduce_op_t op,
                                        kccl_stream_t stream)
{
    const size_t nbytes = nelem * kccl_dtype_size(dtype);
    if (!comm->device_mem) {
        cpu_local_reduce(dst, src, nelem, dtype, op);
        return KCCL_SUCCESS;
    }
    kccl_buffer_t db = { .ptr = dst, .size = nbytes,
                         .dtype = dtype, .count = nelem };
    kccl_buffer_t sb = { .ptr = (void*)(uintptr_t)src, .size = nbytes,
                         .dtype = dtype, .count = nelem };
    return comm->ops->reduce(NULL, comm->rank, &db, &sb, nelem, dtype, op,
                             stream);
}

/* Meet the API contract: a completed AllReduce on return.
 *
 * These schedules end on an enqueued reduction with no trailing signal/wait to
 * flush it, unlike the ring, so the flush has to be explicit — one host
 * synchronise per call, against the ring's one per step.
 *
 * device_sync, not stream_sync.  stream_sync is legitimately NULL on the GPU
 * plugin: exposing it there wires it into RING_SYNC and costs the large-message
 * path 30% (see the note on the ops table).  device_sync is the hook that
 * exists precisely to flush the stream the plugin ran on, including the
 * internal one it picks when the caller named none.
 *
 * This flush is also what makes the *next* call's entry barrier mean what it
 * has to mean.  The barrier establishes that every peer has left the previous
 * call on the host; only because leaving it implies the reduction has actually
 * executed does that also establish that no peer is still reading its inboxes.
 * Without the flush the barrier would order two hosts and leave two devices
 * racing. */
static kccl_result_t oneshot_quiesce(kccl_comm_impl_t* comm,
                                     kccl_stream_t stream)
{
    if (comm->ops->device_sync) return comm->ops->device_sync(stream);
    if (comm->ops->stream_sync) return comm->ops->stream_sync(stream);
    return KCCL_SUCCESS;
}

static kccl_result_t kccl_allreduce_oneshot(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_impl_t* comm, kccl_stream_t stream)
{
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t total     = count * elem_size;
    const int    inplace   = (sendbuf == recvbuf);

    kccl_result_t ret = KCCL_SUCCESS;

    /* ── Round 1: flat entry barrier ───────────────────────────────────── */
    ret = oneshot_round(comm, stream);
    if (ret != KCCL_SUCCESS) return ret;

    /* ── Round 2a: our operand into every peer's inbox ───────────────────
     * All N-1 PUTs are issued before any of them is waited on, so the DMAs
     * run concurrently on their own channel streams. */
    for (int q = 0; q < nranks; q++) {
        if (q == rank) continue;
        kccl_buffer_t lb = { .ptr   = (void*)(uintptr_t)sendbuf,
                             .size  = total, .dtype = dtype, .count = count };
        kccl_buffer_t rb = { .ptr   = kptr(comm, comm->peer_bufs[q],
                                           oneshot_inbox_off(nranks, rank)),
                             .size  = total, .dtype = dtype, .count = count };
        ret = comm->ops->put(comm->channels[q], q, &lb, &rb, total, stream);
        if (ret != KCCL_SUCCESS) return ret;
    }

    /* Device memory: every rank sums in rank order, so per-op rounding
     * (fp16/bf16) gives all ranks the same bits.  The accumulator starts as
     * operand 0, so rank != 0 first parks its own operand in its inbox slot,
     * which no peer writes.  The GPU path keeps its own-operand-first order. */
    const int ordered = no_host_touch(comm) && rank != 0;

    /* Seed the accumulator with our own operand while the peer DMAs fly.
     * In-place needs no seed — recvbuf already holds our operand. */
    if (ordered) {
        ret = oneshot_local_copy(comm, kptr(comm, recvbuf, oneshot_inbox_off(nranks, rank)),
                                 sendbuf, total, dtype, stream);
        if (ret != KCCL_SUCCESS) return ret;
    } else if (!inplace) {
        ret = oneshot_local_copy(comm, recvbuf, sendbuf, total, dtype, stream);
        if (ret != KCCL_SUCCESS) return ret;
    }

    /* ── Round 2b: publish and collect ───────────────────────────────────── */
    ret = oneshot_round(comm, stream);
    if (ret != KCCL_SUCCESS) return ret;

    if (ordered) {
        ret = oneshot_local_copy(comm, recvbuf, kptr(comm, recvbuf, oneshot_inbox_off(nranks, 0)),
                                 total, dtype, stream);
        if (ret != KCCL_SUCCESS) return ret;
    }

    /* ── Local reduction ─────────────────────────────────────────────────
     * N-1 accumulations into recvbuf, all on the caller's stream so they are
     * ordered behind the seed copy.  Kept as N-1 calls to the existing reduce
     * primitive rather than a fused multi-source kernel: a fused kernel would
     * be a new L1 plugin obligation for every backend, and at these sizes the
     * launches, not the arithmetic, are the cost either way. */
    for (int q = ordered ? 1 : 0; q < nranks; q++) {
        if (q == rank && !ordered) continue;
        ret = oneshot_accumulate(comm, recvbuf,
                                 kptr(comm, recvbuf, oneshot_inbox_off(nranks, q)),
                                 count, dtype, op, stream);
        if (ret != KCCL_SUCCESS) return ret;
    }

    return oneshot_quiesce(comm, stream);
}

/* ═════════════════════════════════════════════════════════════════════════
 * kccl_allreduce_twoshot  (direct reduce-scatter + direct all-gather)
 *
 * One-shot buys its 2 rounds with (N-1)x the ring's wire traffic, which is
 * free while the payload is small and stops being free around 64 KiB at N=4.
 * Two-shot is the schedule for what comes after: it moves *exactly* what the
 * ring moves — 2(N-1)/N x S per rank — in 3 rounds instead of 2(N-1)+log2(N).
 *
 *     round 1 : flat entry barrier
 *     round 2 : rank r sends slice q to rank q      (reduce-scatter, direct)
 *               each rank reduces the N-1 copies of the slice it owns
 *     round 3 : rank r broadcasts its reduced slice (all-gather, direct)
 *
 * The ring reaches the same distribution by relaying each slice through N-1
 * intermediaries; going direct is the same bytes with the hops removed.  What
 * the ring gets in exchange — and why two-shot is capped too — is pipelining:
 * its chunks are in flight simultaneously across all links, while two-shot
 * issues one rank's whole share at once and waits for it.  That stops paying
 * once the payload is large enough for transfer to dominate the round count.
 *
 * Buffer layout is one-shot's, reused unchanged: inbox q at S*(1+q), of which
 * round 2 fills only the leading slice_bytes.  Round 3 writes straight into
 * the peer's result region at the slice's own offset, exactly as the ring's
 * all-gather does.
 * ═════════════════════════════════════════════════════════════════════════ */
static kccl_result_t kccl_allreduce_twoshot(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_impl_t* comm, kccl_stream_t stream)
{
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t total     = count * elem_size;
    const int    inplace   = (sendbuf == recvbuf);

    /* Slice q is [q*slice_bytes, ...), ceiling-divided so the last one may be
     * short — and may be empty, which the loops below skip.  Rounded up to the
     * plugin's granule, like the ring's chunks. */
    const size_t slice_count = (count + (size_t)nranks - 1) / (size_t)nranks;
    const size_t slice_bytes = align_up(comm, slice_count * elem_size);
    const size_t my_off      = (size_t)rank * slice_bytes;
    const size_t my_bytes    = _chunk_size(total, slice_bytes, my_off);

    kccl_result_t ret = KCCL_SUCCESS;

    /* ── Round 1: flat entry barrier ───────────────────────────────────── */
    ret = oneshot_round(comm, stream);
    if (ret != KCCL_SUCCESS) return ret;

    /* ── Round 2: direct reduce-scatter ──────────────────────────────────
     * Send rank q the part of our operand that q owns, into q's inbox for us.
     * All N-1 PUTs are issued before any is waited on, so they overlap. */
    for (int q = 0; q < nranks; q++) {
        if (q == rank) continue;
        size_t off = (size_t)q * slice_bytes;
        size_t sz  = _chunk_size(total, slice_bytes, off);
        if (!sz) continue;
        kccl_buffer_t lb = { .ptr   = kptr(comm, sendbuf, off),
                             .size  = sz, .dtype = dtype,
                             .count = sz / elem_size };
        kccl_buffer_t rb = { .ptr   = kptr(comm, comm->peer_bufs[q],
                                           oneshot_inbox_off(nranks, rank)),
                             .size  = sz, .dtype = dtype,
                             .count = sz / elem_size };
        ret = comm->ops->put(comm->channels[q], q, &lb, &rb, sz, stream);
        if (ret != KCCL_SUCCESS) return ret;
    }

    /* Seed our own slice while the peer DMAs fly. */
    if (!inplace && my_bytes) {
        ret = oneshot_local_copy(comm, kptr(comm, recvbuf, my_off),
                                 kptr(comm, sendbuf, my_off),
                                 my_bytes, dtype, stream);
        if (ret != KCCL_SUCCESS) return ret;
    }

    ret = oneshot_round(comm, stream);
    if (ret != KCCL_SUCCESS) return ret;

    /* Reduce the N-1 copies of our slice that just landed. */
    if (my_bytes) {
        for (int q = 0; q < nranks; q++) {
            if (q == rank) continue;
            ret = oneshot_accumulate(comm, kptr(comm, recvbuf, my_off),
                                     kptr(comm, recvbuf,
                                          oneshot_inbox_off(nranks, q)),
                                     my_bytes / elem_size, dtype, op, stream);
            if (ret != KCCL_SUCCESS) return ret;
        }
    }

    /* ── Round 3: direct all-gather ──────────────────────────────────────
     * Our slice is final; place it in every peer at the offset it already
     * occupies here.  put() records the op stream before the DMA reads from
     * it, so the reduction above is ordered ahead of this without a host
     * synchronise. */
    if (my_bytes) {
        for (int q = 0; q < nranks; q++) {
            if (q == rank) continue;
            kccl_buffer_t lb = { .ptr   = kptr(comm, recvbuf, my_off),
                                 .size  = my_bytes, .dtype = dtype,
                                 .count = my_bytes / elem_size };
            kccl_buffer_t rb = { .ptr   = kptr(comm, comm->peer_bufs[q], my_off),
                                 .size  = my_bytes, .dtype = dtype,
                                 .count = my_bytes / elem_size };
            ret = comm->ops->put(comm->channels[q], q, &lb, &rb, my_bytes,
                                 stream);
            if (ret != KCCL_SUCCESS) return ret;
        }
    }

    ret = oneshot_round(comm, stream);
    if (ret != KCCL_SUCCESS) return ret;

    return oneshot_quiesce(comm, stream);
}

/* ─────────────────────────────────────────────────────────────────────────
 * kccl_allreduce  (public entry point — selects algorithm)
 * ───────────────────────────────────────────────────────────────────────── */
kccl_result_t kccl_allreduce(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_t comm_h, kccl_stream_t stream)
{
    kccl_comm_impl_t* comm = C(comm_h);
    if (!comm) return KCCL_ERR_INVALID_ARGUMENT;
    kccl_result_t avg_ret = check_avg(comm, op);
    if (avg_ret != KCCL_SUCCESS) return avg_ret;

    const int    nranks = comm->nranks;
    const size_t total  = count * kccl_dtype_size(dtype);

    /* A plugin with a copy/reduce granule is handed whole granules only. */
    if (misaligned(comm, total)) return KCCL_ERR_NOT_SUPPORTED;

    /* N=1: trivial copy */
    if (nranks == 1) {
        if (sendbuf == recvbuf) return KCCL_SUCCESS;
        if (no_host_touch(comm)) return comm->ops->mem_copy(recvbuf, sendbuf, total);
        memcpy(recvbuf, sendbuf, total);
        return KCCL_SUCCESS;
    }

    kccl_result_t dt_ret = check_reduce_args(comm, dtype, op);
    if (dt_ret != KCCL_SUCCESS) return dt_ret;

    /* Algorithm selection:
     *   CPU + small msg + power-of-2 ranks → Recursive Halving-Doubling (latency-optimal)
     *   All other cases                    → Ring (bandwidth-optimal)
     *
     *   RH uses a tmp-save approach: each rank saves its half to a scratch buffer
     *   before the peer's PUT overwrites it, then reduces after the wait.
     *   GPU RH would require device-memory scratch; Ring is used for GPU for now. */
    /* Recursive Halving-Doubling talks to a different XOR peer each round, so
     * it is only safe now that semaphores count per source rank — before that
     * a later round's peer could satisfy an earlier round's wait and the rank
     * would reduce a buffer nobody had written. */
    if (comm->device_type == KCCL_DEVICE_CPU && !comm->device_mem &&
        total < KCCL_RING_THRESHOLD &&
        is_power_of_two(nranks)) {
        return kccl_allreduce_rh(sendbuf, recvbuf, count, dtype, op, comm, stream);
    }

    /* Direct-exchange schedules for small and medium accelerator messages.
     *
     * This is the decode-latency path: an LLM's tensor-parallel AllReduce is
     * 2 x H x T bytes, so a decode step lands at 8-256 KiB and calls it 65
     * times per forward pass.  There the ring's 8 synchronisation rounds *are*
     * the cost — 62-70 us at N=4, flat across that whole range — and cutting
     * rounds is the only thing that moves it.
     *
     *   <= KCCL_ONESHOT_MAX   one-shot, 2 rounds, (N-1)x the ring's traffic
     *   <= KCCL_TWOSHOT_MAX   two-shot, 3 rounds, the ring's exact traffic
     *   above                 ring, unchanged
     *
     * Deliberately capped.  Every large-message size is above both caps and
     * runs the ring unchanged.  AVG is excluded because its host-side rescale
     * would have to read device memory.  If the knobs put the inboxes off the
     * plugin's granule (align_bytes), the ring runs instead. */
    if (comm->device_mem && op != KCCL_REDUCE_AVG && total > 0 &&
        !misaligned(comm, oneshot_anchor(nranks))) {
        const size_t os = oneshot_max(nranks);
        const size_t ts = twoshot_max(nranks);
        if (total <= (os > ts ? os : ts) && oneshot_usable(comm)) {
            if (total <= os)
                return kccl_allreduce_oneshot(sendbuf, recvbuf, count, dtype,
                                              op, comm, stream);
            if (total <= ts)
                return kccl_allreduce_twoshot(sendbuf, recvbuf, count, dtype,
                                              op, comm, stream);
        }
    }

    return kccl_allreduce_ring(sendbuf, recvbuf, count, dtype, op, comm, stream);
}

/* ═════════════════════════════════════════════════════════════════════════
 * Topology-aware hierarchical AllReduce
 *
 * A flat ring is bounded by its slowest hop.  On a node whose accelerators are
 * NVLink-paired but cross-pair only PCIe (measured on the evaluation testbed:
 * NVLink 52.8 GB/s, cross-clique 26.4 GB/s), every ring order contains a PCIe
 * hop, so the whole collective runs at PCIe speed.
 *
 * The fix is to move less data over the slow links: reduce-scatter inside the
 * fast group first, exchange only the 1/n-sized residue across the slow one,
 * then all-gather back.  Generalised to an arbitrary number of levels:
 *
 *     for l in 0..L-1 :  ReduceScatter over level l   (range shrinks by n_l)
 *     (innermost range is now reduced across every rank)
 *     for l in L-1..0 :  AllGather     over level l   (range grows back)
 *
 * Each level is an independent communicator, so each has its own semaphores —
 * without that, a level-1 peer's signal could satisfy a level-0 wait and the
 * receiver would reduce data that has not arrived.
 *
 * Everything below is expressed purely in put / signal / wait / reduce, so it
 * runs unmodified on any plugin.
 * ═════════════════════════════════════════════════════════════════════════ */

/* ── Per-level profiling ───────────────────────────────────────────────────
 * Enabled with KCCL_HIER_PROFILE=1.  No extra device syncs are inserted: the
 * phases are already CPU-blocking (gpu_signal waits on its channel event,
 * gpu_wait spins on the semaphore), so the boundaries are meaningful as-is.
 * Only the trailing reduce kernel can bleed into the next phase's slot. */
static __thread kccl_hier_prof_t tl_prof;
static int g_hier_prof_on = -1;

static inline int prof_on(void) {
    if (g_hier_prof_on < 0) {
        const char* e = getenv("KCCL_HIER_PROFILE");
        g_hier_prof_on = (e && *e && *e != '0') ? 1 : 0;
    }
    return g_hier_prof_on;
}

static inline double prof_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

#define PROF_TICK(var) double var = prof_on() ? prof_now_us() : 0.0
#define PROF_ADD(slot, t0) do { if (prof_on()) (slot) += prof_now_us() - (t0); } while (0)

void kccl_hier_profile_get(kccl_hier_prof_t* out) { if (out) *out = tl_prof; }
void kccl_hier_profile_reset(void) { memset(&tl_prof, 0, sizeof(tl_prof)); }

/* Flush at a plugin hand-off.
 *
 * Two adjacent levels of a hierarchy can be served by different plugins (GPU
 * intra-node, IB inter-node).  The outgoing plugin may still have asynchronous
 * work in flight — the reduce kernel that wrote the accumulator the next
 * plugin's transport is about to DMA-read, or that is still *reading* the
 * landing buffer the next level's peers will overwrite.  Nothing else orders
 * the two: each level has its own semaphores, and the incoming plugin has no
 * handle on the outgoing one's streams.
 *
 * This is why the boundary needs an explicit flush and why it cannot be
 * stream_sync(): that hook is also wired into the ring's per-step signal path,
 * so a plugin whose signal already carries ordering leaves it NULL and would
 * lose the hand-off flush with it.  Without the flush the result is silent
 * corruption on the inter-node path: a rank posts its IB level-entry barrier
 * signal while its own cross-clique reduce kernel is still reading recvbuf,
 * the peer node takes that as permission to RDMA-write into recvbuf, and the
 * reduce sums the peer's inter-node data instead of its cross-clique
 * partner's — then adds it a second time at the IB level.  Measured on
 * 2 nodes x 4 GPU, proxy off: at 16 MB it produces 59 where 36 is expected on
 * 5 of 12 runs — under both --bind-to none and --bind-to core, so this is not
 * a placement artefact — and at 64 MB and 128 MB it fails on every run.
 *
 * KCCL_HIER_HANDOFF_FLUSH=0 disables the flush (default: enabled). */
static kccl_result_t level_handoff_flush(kccl_comm_impl_t* prev,
                                         kccl_comm_impl_t* next,
                                         kccl_stream_t stream)
{
    /* KCCL_HIER_HANDOFF_FLUSH=0 removes the flush again.  Kept as a switch
     * because the hazard is a race — the only way to demonstrate the fix is
     * to be able to put the race back and watch it fail. */
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("KCCL_HIER_HANDOFF_FLUSH");
        on = (e && *e && *e == '0') ? 0 : 1;
    }
    if (!on) return KCCL_SUCCESS;

    if (!prev || !next || prev->ops == next->ops) return KCCL_SUCCESS;
    if (prev->ops->device_sync) return prev->ops->device_sync(stream);
    if (prev->ops->stream_sync) return prev->ops->stream_sync(stream);
    return KCCL_SUCCESS;
}

/* Quiesce before a level-entry barrier — needed at *every* boundary, not only
 * where the plugin changes.
 *
 * What the barrier is for: level l's peers PUT into recvbuf over the range
 * level l-1 was still *reading* to accumulate, and the two levels share no
 * semaphore, so only the barrier holds them off.  What the barrier actually
 * publishes is weaker: our signal says the *host* reached the barrier.  On the
 * GPU plugin level l-1's reduce is a kernel enqueued on the thread's op stream,
 * and gpu_signal() only waits on that channel's put_event (its own DMA), so a
 * peer can be released while our reduce is still reading recvbuf.
 *
 * level_handoff_flush() covered this for a plugin change and returned early
 * when both levels ran on the same plugin, on the reasoning that gpu_put()'s
 * src_ready event already orders things.  It does — for our data being ready to
 * *send*.  It says nothing about our reads of recvbuf being finished before a
 * peer overwrites them, which is the opposite direction.
 *
 * Measured on the evaluation node (4 × RTX A5000, NVLink pairs {0,1},{2,3},
 * PCIe across), one process per GPU (tensor-parallel group of 4, so both
 * levels are the GPU plugin), fp16 4 MiB out-of-place, sequential schedule:
 * rank 3's level-1 reduce-scatter PUT overtakes rank 1's level-0 reduce, which
 * then sums rank 3's cross-clique partial (7) instead of rank 0's intra-clique
 * contribution (1) and adds it again at level 1 — 16 where 10 is expected,
 * over the first ~10 KB of rank 1's quarter [T/4, T/2).  Every rank reports
 * the identical range, because the bad quarter is then all-gathered to all of
 * them.  Intermittent: 1 run in 6 at 4 MiB, and only once a smaller shape has
 * gone down the hierarchy first — the reduce has to still be running when the
 * peer's PUT lands.
 *
 * Cost is one op-stream sync per level boundary on a schedule that already
 * blocks the host in every signal and wait; measured at 4 GPU it is inside the
 * run-to-run noise.  KCCL_HIER_LEVEL_FLUSH=0 disables this quiesce (default:
 * enabled), leaving only the plugin hand-off flush. */
static kccl_result_t level_entry_flush(kccl_comm_impl_t* prev,
                                       kccl_comm_impl_t* next,
                                       kccl_stream_t stream)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("KCCL_HIER_LEVEL_FLUSH");
        on = (e && *e && *e == '0') ? 0 : 1;
    }
    if (!on) return level_handoff_flush(prev, next, stream);

    if (!prev) return KCCL_SUCCESS;
    if (prev->ops->device_sync) return prev->ops->device_sync(stream);
    if (prev->ops->stream_sync) return prev->ops->stream_sync(stream);
    return KCCL_SUCCESS;
}

/* Ring ReduceScatter restricted to the byte range [base, base+len) of `work`.
 * Peers PUT into `recvbuf` at the same absolute offsets.
 * On exit work[*my_off, *my_off + *my_len) is reduced across this level. */
static kccl_result_t ring_rs_range(kccl_comm_impl_t* comm,
                                   void* work, void* recvbuf,
                                   size_t base, size_t len,
                                   kccl_dtype_t dtype, kccl_reduce_op_t op,
                                   kccl_stream_t stream,
                                   size_t* my_off, size_t* my_len)
{
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t end       = base + len;
    kccl_result_t ret      = KCCL_SUCCESS;

    if (nranks == 1) { *my_off = base; *my_len = len; return KCCL_SUCCESS; }

    const size_t nelem       = len / elem_size;
    const size_t chunk_count = (nelem + nranks - 1) / nranks;
    const size_t chunk_bytes = chunk_count * elem_size;

    const int send_to   = (rank + 1) % nranks;
    const int recv_from = (rank - 1 + nranks) % nranks;

    void* peer_recv = comm->peer_bufs[send_to];
    if (!peer_recv) {
        fprintf(stderr, "[KCCL] hier RS: peer_bufs[%d] not set.\n", send_to);
        return KCCL_ERR_INVALID_ARGUMENT;
    }

    /* With posted signals, run the flat ring's piece schedule instead.  Puts
     * posted so far read `work` until the flush at cleanup. */
    const int posted = !comm->device_mem && comm->has_posted;
    if (posted) {
        size_t pc = ring_piece_bytes() / elem_size * elem_size;
        if (pc == 0 || pc > chunk_bytes) pc = chunk_bytes;
        const int npc = pc ? (int)((chunk_bytes + pc - 1) / pc) : 1;
        for (int step = 0; step < nranks - 1; step++) {
            int sc = ((rank - step)     % nranks + nranks) % nranks;
            int rc = ((rank - step - 1) % nranks + nranks) % nranks;
            size_t so = base + (size_t)sc * chunk_bytes;
            size_t ro = base + (size_t)rc * chunk_bytes;
            size_t ss = _chunk_size(end, chunk_bytes, so);
            size_t rr = _chunk_size(end, chunk_bytes, ro);
            int next = 0;
            for (int j = 0; j < npc; j++) {
                for (; next < npc && next < j + ring_window(); next++) {
                    const size_t plen = piece_len(ss, pc, next);
                    if (plen)
                        RING_PUT(send_to, work, peer_recv, so + (size_t)next * pc,
                                 plen, dtype);
                    ret = comm->ext->signal_post(comm->channels[send_to], send_to,
                                                 comm->semaphores[send_to], stream);
                    if (ret != KCCL_SUCCESS) goto cleanup;
                }
                comm->recv_counters[recv_from]++;
                ret = comm->ops->wait(comm->channels[recv_from], recv_from,
                                      comm->semaphores[rank],
                                      comm->recv_counters[recv_from],
                                      KCCL_WAIT_TIMEOUT_US, stream);
                if (ret != KCCL_SUCCESS) goto cleanup;
                const size_t poff = ro + (size_t)j * pc;
                const size_t rlen = piece_len(rr, pc, j);
                if (rlen)
                    host_reduce(comm, (char*)work + poff, (char*)recvbuf + poff,
                                rlen / elem_size, dtype, op);
            }
        }
        int mc  = (rank + 1) % nranks;
        *my_off = base + (size_t)mc * chunk_bytes;
        *my_len = _chunk_size(end, chunk_bytes, *my_off);
        goto cleanup;
    }

    /* Pipeline depth.
     *
     * Un-pipelined, a ring step is: send the whole chunk, wait for the whole
     * peer chunk, reduce it.  The link idles during the reduce and the reduce
     * idles during the transfer.  Splitting the step into pieces lets the
     * receiver reduce piece j while piece j+1 is still crossing.
     *
     * Only worthwhile once a piece is large enough to amortise its own
     * signal/wait (~12 us on this hardware), hence the 4 MB target and the
     * depth cap. */
    size_t piece = chunk_bytes;
    int    np    = 1;
    {
        /* Off by default.  Measured on the GPU path it bought nothing: a 4 MB
         * reduce is ~20 us against ~330 us to move the same 4 MB, so there is
         * no reduce time to hide — while every extra piece pays another
         * signal/wait round trip.  Kept behind an env knob because a plugin
         * whose reduce is expensive (CPU) can still benefit.
         * KCCL_PIPELINE_MB=<n> sets the target piece size; 0/unset disables. */
        static int    s_mb = -1;
        if (s_mb < 0) {
            const char* e = getenv("KCCL_PIPELINE_MB");
            s_mb = (e && *e) ? atoi(e) : 0;
            if (s_mb < 0) s_mb = 0;
        }
        const size_t TARGET_PIECE = (size_t)s_mb << 20;
        const int    MAX_PIECES   = 8;
        if (TARGET_PIECE > 0 && chunk_bytes > TARGET_PIECE) {
            int n = (int)((chunk_bytes + TARGET_PIECE - 1) / TARGET_PIECE);
            if (n > MAX_PIECES) n = MAX_PIECES;
            size_t pc = ((chunk_bytes / (size_t)n) / elem_size) * elem_size;
            if (pc > 0) { np = n; piece = pc; }
        }
    }

    for (int step = 0; step < nranks - 1; step++) {
        int sc = ((rank - step)     % nranks + nranks) % nranks;
        int rc = ((rank - step - 1) % nranks + nranks) % nranks;
        size_t so = base + (size_t)sc * chunk_bytes;
        size_t ro = base + (size_t)rc * chunk_bytes;
        size_t ss = _chunk_size(end, chunk_bytes, so);
        size_t rr = _chunk_size(end, chunk_bytes, ro);

        /* Issue every piece first, then consume them.  Signals are counters,
         * so the peer's pieces can pile up while we are still sending; by the
         * time we start reducing, later pieces are already in flight.
         *
         * A piece that is empty still signals: skipping it would desynchronise
         * the signal/wait counters and deadlock the ring. */
        for (int j = 0; j < np; j++) {
            size_t poff = so + (size_t)j * piece;
            size_t psz  = (j == np - 1) ? ((so + ss > poff) ? so + ss - poff : 0)
                                        : ((poff < so + ss) ? piece : 0);
            if (psz) RING_PUT(send_to, work, peer_recv, poff, psz, dtype);
            if (comm->ops->stream_sync) comm->ops->stream_sync(stream);
            ret = comm->ops->signal(comm->channels[send_to], send_to,
                                    comm->semaphores[send_to], stream);
            if (ret != KCCL_SUCCESS) goto cleanup;
        }

        for (int j = 0; j < np; j++) {
            comm->recv_counters[recv_from]++;
            ret = comm->ops->wait(comm->channels[recv_from], recv_from,
                                  comm->semaphores[rank], comm->recv_counters[recv_from],
                                  KCCL_WAIT_TIMEOUT_US, stream);
            if (ret != KCCL_SUCCESS) goto cleanup;

            size_t poff = ro + (size_t)j * piece;
            size_t psz  = (j == np - 1) ? ((ro + rr > poff) ? ro + rr - poff : 0)
                                        : ((poff < ro + rr) ? piece : 0);
            if (!psz) continue;

            if (comm->device_type == KCCL_DEVICE_GPU) {
                kccl_buffer_t d = { .ptr=(char*)work    + poff, .size=psz,
                                    .dtype=dtype, .count=psz/elem_size };
                kccl_buffer_t s = { .ptr=(char*)recvbuf + poff, .size=psz,
                                    .dtype=dtype, .count=psz/elem_size };
                ret = comm->ops->reduce(NULL, rank, &d, &s,
                                        psz/elem_size, dtype, op, stream);
                if (ret != KCCL_SUCCESS) goto cleanup;
            } else {
                cpu_local_reduce((char*)work + poff, (char*)recvbuf + poff,
                                 psz / elem_size, dtype, op);
            }
        }
    }

    {
        int mc  = (rank + 1) % nranks;
        *my_off = base + (size_t)mc * chunk_bytes;
        *my_len = _chunk_size(end, chunk_bytes, *my_off);
    }

cleanup:
    if (posted) {
        kccl_result_t fr = comm->ext->flush(comm->channels[send_to], send_to);
        if (ret == KCCL_SUCCESS) ret = fr;
    }
    return ret;
}

/* Ring AllGather over [base, base+len) of recvbuf.  Every rank enters holding
 * its own chunk and leaves holding all of them. */
static kccl_result_t ring_ag_range(kccl_comm_impl_t* comm, void* recvbuf,
                                   size_t base, size_t len,
                                   kccl_dtype_t dtype, kccl_stream_t stream)
{
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t end       = base + len;
    kccl_result_t ret      = KCCL_SUCCESS;

    if (nranks == 1) return KCCL_SUCCESS;

    const size_t nelem       = len / elem_size;
    const size_t chunk_count = (nelem + nranks - 1) / nranks;
    const size_t chunk_bytes = chunk_count * elem_size;

    const int send_to   = (rank + 1) % nranks;
    const int recv_from = (rank - 1 + nranks) % nranks;

    void* peer_recv = comm->peer_bufs[send_to];
    if (!peer_recv) {
        fprintf(stderr, "[KCCL] hier AG: peer_bufs[%d] not set.\n", send_to);
        return KCCL_ERR_INVALID_ARGUMENT;
    }

    const int posted = !comm->device_mem && comm->has_posted;
    for (int step = 0; step < nranks - 1; step++) {
        int sc = ((rank + 1 - step) % nranks + nranks) % nranks;
        size_t so = base + (size_t)sc * chunk_bytes;
        size_t ss = _chunk_size(end, chunk_bytes, so);

        if (ss) RING_PUT(send_to, recvbuf, peer_recv, so, ss, dtype);
        if (posted) {
            ret = comm->ext->signal_post(comm->channels[send_to], send_to,
                                         comm->semaphores[send_to], stream);
            if (ret != KCCL_SUCCESS) goto cleanup;
            comm->recv_counters[recv_from]++;
            ret = comm->ops->wait(comm->channels[recv_from], recv_from,
                                  comm->semaphores[rank], comm->recv_counters[recv_from],
                                  KCCL_WAIT_TIMEOUT_US, stream);
            if (ret != KCCL_SUCCESS) goto cleanup;
        } else {
            RING_SYNC(send_to, recv_from);
        }
    }

cleanup:
    if (posted) {
        kccl_result_t fr = comm->ext->flush(comm->channels[send_to], send_to);
        if (ret == KCCL_SUCCESS) ret = fr;
    }
    return ret;
}

/* Byte window that a given level operates on — the range left after every
 * faster level has reduce-scattered.  Mirrors the chunking in ring_rs_range().
 *
 * Callers need this to register memory with a transport that cannot map the
 * whole buffer.  GPUDirect RDMA on an RTX A5000 has only 256 MiB of BAR1, so
 * registering a full 128 MB sendbuf *and* recvbuf fails; the inter-node level
 * only ever touches count/(n0·n1) elements, which fits comfortably. */
kccl_result_t kccl_allreduce_hier_level_range(
    kccl_comm_t* level_comms, const unsigned* level_flags,
    int nlevels, int level,
    size_t count, kccl_dtype_t dtype,
    size_t* off_bytes, size_t* len_bytes)
{
    if (!level_comms || !off_bytes || !len_bytes) return KCCL_ERR_INVALID_ARGUMENT;
    if (level < 0 || level >= nlevels || nlevels > KCCL_MAX_TOPO_LEVELS)
        return KCCL_ERR_INVALID_ARGUMENT;

    const size_t elem_size = kccl_dtype_size(dtype);
    size_t off = 0, len = count * elem_size;

    for (int l = 0; l < level; l++) {
        kccl_comm_impl_t* c = C(level_comms[l]);
        if (!c) return KCCL_ERR_INVALID_ARGUMENT;
        const int n = c->nranks;
        if (n == 1) continue;
        /* A proxy level concentrates rather than scatters — the window that
         * the deeper levels see is unchanged. */
        if (level_flags && level_flags[l] == KCCL_HIER_LEVEL_PROXY) continue;
        size_t nelem       = len / elem_size;
        size_t chunk_count = (nelem + n - 1) / n;
        size_t chunk_bytes = chunk_count * elem_size;
        size_t end         = off + len;
        int    mc          = (c->rank + 1) % n;
        size_t new_off     = off + (size_t)mc * chunk_bytes;
        len = _chunk_size(end, chunk_bytes, new_off);
        off = new_off;
    }

    *off_bytes = off;
    *len_bytes = len;
    return KCCL_SUCCESS;
}

/* ── Proxy level ───────────────────────────────────────────────────────────
 * Instead of scattering, one member of the group (index 0) absorbs the others'
 * partial sums, runs the remaining levels alone, and hands the result back.
 *
 * This exists because link bandwidth is not the only thing that matters —
 * *concurrency* on a shared link does too.  The evaluation node has a single
 * HCA: two GPUs driving it together reach 24 GB/s (line rate), but four
 * collapse to 7.7 GB/s.  A plain hierarchy leaves all four GPUs holding a
 * quarter each, so all four must cross the fabric.  Making the cross-clique
 * level a proxy level halves the number of GPUs that reach the inter-node
 * level, at the cost of moving twice as much over the (fast) intra-node link.
 *
 * Restricted to groups of two: with more members they would all land in the
 * same recvbuf window and overwrite each other. */
static kccl_result_t level_reduce_to_proxy(
    kccl_comm_impl_t* comm, void* work, void* recvbuf,
    size_t off, size_t len, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_stream_t stream)
{
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    kccl_result_t ret      = KCCL_SUCCESS;

    if (nranks == 1 || len == 0) return KCCL_SUCCESS;
    if (nranks != 2) return KCCL_ERR_NOT_SUPPORTED;

    if (rank == 0) {                       /* proxy: receive and accumulate */
        comm->recv_counters[1]++;
        ret = comm->ops->wait(comm->channels[1], 1, comm->semaphores[rank],
                              comm->recv_counters[1], KCCL_WAIT_TIMEOUT_US, stream);
        if (ret != KCCL_SUCCESS) return ret;

        if (comm->device_type == KCCL_DEVICE_GPU) {
            kccl_buffer_t d = { .ptr=(char*)work    + off, .size=len,
                                .dtype=dtype, .count=len/elem_size };
            kccl_buffer_t s = { .ptr=(char*)recvbuf + off, .size=len,
                                .dtype=dtype, .count=len/elem_size };
            ret = comm->ops->reduce(NULL, rank, &d, &s,
                                    len/elem_size, dtype, op, stream);
        } else {
            cpu_local_reduce((char*)work + off, (char*)recvbuf + off,
                             len / elem_size, dtype, op);
        }
        return ret;
    }

    {                                      /* member: hand our partial over */
        void* proxy_buf = comm->peer_bufs[0];
        if (!proxy_buf) {
            fprintf(stderr, "[KCCL] proxy level: peer_bufs[0] not set.\n");
            return KCCL_ERR_INVALID_ARGUMENT;
        }
        RING_PUT(0, work, proxy_buf, off, len, dtype);
        ret = comm->ops->signal(comm->channels[0], 0, comm->semaphores[0], stream);
    }

cleanup:
    return ret;
}

/* Proxy hands the finished range back to the group's other member. */
static kccl_result_t level_broadcast_from_proxy(
    kccl_comm_impl_t* comm, void* recvbuf,
    size_t off, size_t len, kccl_dtype_t dtype, kccl_stream_t stream)
{
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    kccl_result_t ret      = KCCL_SUCCESS;

    if (nranks == 1 || len == 0) return KCCL_SUCCESS;
    if (nranks != 2) return KCCL_ERR_NOT_SUPPORTED;

    if (rank == 0) {
        void* peer_buf = comm->peer_bufs[1];
        if (!peer_buf) return KCCL_ERR_INVALID_ARGUMENT;
        RING_PUT(1, recvbuf, peer_buf, off, len, dtype);
        ret = comm->ops->signal(comm->channels[1], 1, comm->semaphores[1], stream);
    } else {
        comm->recv_counters[0]++;
        ret = comm->ops->wait(comm->channels[0], 0, comm->semaphores[rank],
                              comm->recv_counters[0], KCCL_WAIT_TIMEOUT_US, stream);
    }

cleanup:
    return ret;
}

/* ═════════════════════════════════════════════════════════════════════════
 * Inter-level pipelining  (KCCL_HIER_PIPELINE=K, off by default)
 *
 * The sequential hierarchy runs its levels back to back: level 0 moves S over
 * the fast link, then level 1 moves S/2 over the slow one.  On a box with two
 * NVLink cliques bridged by PCIe those two take almost exactly the same time —
 * S/52.8 vs (S/2)/26.4 — and the links are physically independent, so running
 * them at the same time is free.  Measured with tests/bench_link_overlap.cu at
 * 128 MB:
 *
 *     NVLink phase alone   2.548 ms
 *     PCIe   phase alone   2.552 ms
 *     both overlapped      2.555 ms      <- 2.00x, perfect
 *
 * Sequentially that costs 5.099 ms, which is why the non-pipelined hierarchy
 * tops out at 1.5 x 26.4 = 39.6 GB/s of bus bandwidth.  Overlapping moves the
 * ceiling to about 79.
 *
 * The schedule slices the buffer into K disjoint pieces and staggers them, so at
 * any moment level l is working on slice t-l:
 *
 *     slot 0 :  L0(s0)
 *     slot 1 :  L0(s1)  ||  L1(s0)
 *     slot 2 :  L0(s2)  ||  L1(s1)
 *      ...
 *
 * Two properties make this safe without threads or extra communicators:
 *
 *  - Concurrency is always *across* levels, and each level already has its own
 *    communicator, hence its own semaphores and counters.  Two slices are never
 *    inside the same level at the same time.
 *  - signal/wait are counters, so they line up as long as every rank issues the
 *    same sequence of operations on a given communicator.  The schedule is
 *    computed identically on every rank, so it does.
 *
 * What it needs from the plugin is a put() that returns before the transfer
 * finishes.  The GPU plugin's does (cudaMemcpyPeerAsync on the channel's own
 * stream, with gpu_signal blocking on that one channel's event), so the two
 * issues in a slot are genuinely in flight together.  A plugin whose put()
 * blocks — the CPU plugin's memcpy, or ib_put() with its cudaDeviceSynchronize()
 * — gets correct results and no speedup, which is why eligibility is checked
 * below rather than assumed.
 * ═════════════════════════════════════════════════════════════════════════ */

#define KCCL_HIER_MAX_SLICES 16

/* Slice count.
 *
 * Every slice pays its own level-entry barrier and signal/wait round trip at
 * each level, so more slices is not simply better — the deeper pipeline has to
 * earn back that fixed cost.  Measured on 4 GPUs (busBW GB/s), the crossover is
 * where a slice falls under a few MB:
 *
 *     size    off    K=2    K=4    K=8   K=16
 *     1 MB   16.74  12.97   8.44   4.96   2.58
 *     4 MB   26.36  27.85  23.06  15.54   9.29
 *    16 MB   30.82  36.37  37.29  33.82  24.94
 *    64 MB   32.16  39.87  44.51  45.22  42.64
 *   128 MB   32.47  40.72  45.99  48.19  47.23
 *
 * Aiming for a 4 MB slice and capping at 8 picks the best or near-best column at
 * every size, and leaves small messages on the sequential path where they
 * belong.  KCCL_HIER_PIPELINE overrides: 0 disables, N forces N slices. */
#define KCCL_HIER_SLICE_TARGET (4u << 20)
/* Three-level hierarchies want smaller slices than the table above chose.  That
 * table is two-level and intra-node, where both pipelined levels are links with
 * bandwidth to spare for each other.  The three-level inter-node hierarchy ends
 * in an InfiniBand level that reaches the HCA over the same PCIe fabric the
 * cross-clique level uses, so it does not overlap with the levels above it at
 * all, and what the slicing buys is only the overlap inside the intra-node
 * prefix -- which finer slices reach sooner.  Measured inter-node, N=8, busBW
 * GB/s, medians over three or four sweeps:
 *
 *              auto     K=2    K=4    K=8   K=16
 *     4 MB    14.23    14.81  15.07  11.88   8.00   auto runs this sequentially
 *    16 MB    17.33    15.30  17.35  18.18  16.63   auto picks 4
 *    64 MB    20.07    16.67  18.05  20.13  20.14   auto picks 8
 *   128 MB    20.40    17.31  17.99  20.45  20.77   auto picks 8
 *
 * A 1 MB target with the same cap picks the best column at all four sizes and
 * still leaves 1 MB and below sequential, which is where they measure best
 * (K=2 costs 1 MB 11.6 -> 10.7).  Discriminating on the level count rather
 * than on which levels actually share a link is coarse, but every three-level
 * configuration measured here is inter-node and every two-level one is not. */
#define KCCL_HIER_SLICE_TARGET_3L (1u << 20)
#define KCCL_HIER_SLICE_CAP    8

static int hier_pipeline_slices(size_t total, int nlevels) {
    static int forced = -2;                 /* -2 = env not read yet, -1 = auto */
    if (forced == -2) {
        const char* e = getenv("KCCL_HIER_PIPELINE");
        if (e && *e) {
            forced = atoi(e);
            if (forced < 0) forced = 0;
            if (forced > KCCL_HIER_MAX_SLICES) forced = KCCL_HIER_MAX_SLICES;
        } else {
            forced = -1;
        }
    }
    if (forced >= 0) return forced;

    const size_t target = (nlevels >= 3) ? (size_t)KCCL_HIER_SLICE_TARGET_3L
                                         : (size_t)KCCL_HIER_SLICE_TARGET;
    size_t k = total / target;
    if (k > KCCL_HIER_SLICE_CAP) k = KCCL_HIER_SLICE_CAP;
    return (k < 2) ? 0 : (int)k;
}

/* ═════════════════════════════════════════════════════════════════════════
 * Algorithm selection: ring accumulation vs. two-shot direct accumulation
 *
 * Both schedules move exactly the same bytes over exactly the same links.  What
 * separates them is how many times the *host GPU's own memory* is walked, and
 * at 128 MB that is what decides the panel.
 *
 * The ring schedule keeps a private accumulator.  recvbuf is where peers land
 * their data, so it cannot also hold our contribution, and the collective opens
 * by copying the whole sendbuf into `work` and closes by seeding recvbuf from
 * the reduced range of `work`.  Both copies are pure device-memory traffic that
 * no link is waiting on.  Measured at 128 MB on 4 GPUs (KCCL_HIER_PROFILE=1,
 * us/call): copy 399.6 and seed 165.8 out of a 4198.2 us call — 13.5 % spent
 * moving bytes that are already on the right device.
 *
 * The two-shot schedule removes both by reversing the direction of the reduce:
 *
 *   level 0   put from sendbuf,  then  recvbuf[mine] += sendbuf[mine]
 *   level l>0 put from recvbuf into the peer's *vacated* half,
 *             then  recvbuf[mine] += recvbuf[vacated half]
 *
 * so the globally reduced range ends up in recvbuf where the all-gather unwind
 * already expects it, and nothing is staged anywhere.
 *
 * The collision this dodges is real: from level 1 on, our contribution and the
 * peer's arriving chunk both want recvbuf[mine].  Rather than copy ours out of
 * the way, the schedule lands theirs somewhere else — in the half of the parent
 * range this rank gave up one level ago.  Those bytes were PUT to the peer and
 * read for the last time by that level's RING_SYNC; the next thing to touch
 * them is the same level's all-gather on the way out, which waits on a barrier
 * until both ranks of the level have finished their descent.  They are
 * free, they are exactly the size needed, and both members of a two-rank group
 * derive the same offset because they agree on every index above the level.
 * A ragged split can leave the vacated half short, and that slice falls back
 * to staging (zc_stash).
 *
 * Why "two-shot": with two ranks per level each level degenerates to one send
 * and one gather, so the whole collective is a scatter shot followed by a
 * gather shot with nothing staged in between.  Giving level 0 a tree schedule
 * would not reach the same place: the profile shows the level-0 *schedule* is
 * not the cost, the buffer management is.
 *
 * Selection.  KCCL_HIER_ALGO picks explicitly:
 *   auto (default)  two-shot at or above KCCL_HIER_2SHOT_MIN, ring below
 *   ring            always the ring accumulator (private-accumulator schedule)
 *   2shot           always two-shot, where eligible
 *
 * KCCL_HIER_2SHOT_MIN overrides the threshold in bytes (default 8 MiB).
 *
 * The threshold exists because what two-shot saves is proportional to the
 * message (1.25 x S of device copies) while the sequential path it cannot use
 * is cheaper for small messages anyway.  Below the pipelining threshold the two
 * schedules are the same code, so 8 MB — the smallest size that pipelines at
 * the default 4 MB slice target — is where the choice first has any effect.
 * Eligibility is the same as the pipelined schedule's
 * (two-rank RS/AG levels, one plugin) plus out-of-place: in-place needs the
 * private accumulator because sendbuf and recvbuf are the same bytes. */
#define KCCL_HIER_2SHOT_MIN_DEFAULT (8u << 20)

static size_t hier_2shot_min(void) {
    static size_t m = (size_t)-1;
    if (m == (size_t)-1) {
        const char* e = getenv("KCCL_HIER_2SHOT_MIN");
        long long v = (e && *e) ? atoll(e) : -1;
        m = (v >= 0) ? (size_t)v : (size_t)KCCL_HIER_2SHOT_MIN_DEFAULT;
    }
    return m;
}

/* -1 auto, 0 ring, 1 two-shot */
static int hier_algo_mode(void) {
    static int mode = -2;
    if (mode == -2) {
        const char* e = getenv("KCCL_HIER_ALGO");
        if (!e || !*e)                       mode = -1;
        else if (!strcmp(e, "ring"))         mode =  0;
        else if (!strcmp(e, "2shot"))        mode =  1;
        else if (!strcmp(e, "auto"))         mode = -1;
        else {
            fprintf(stderr, "[KCCL] KCCL_HIER_ALGO=%s not understood "
                            "(auto|ring|2shot) — using auto\n", e);
            mode = -1;
        }
    }
    return mode;
}

static int hier_use_2shot(size_t total, const void* sendbuf, const void* recvbuf,
                          kccl_comm_t* level_comms, int nlevels) {
    /* In-place has no separate contribution to accumulate from. */
    if (sendbuf == recvbuf) return 0;
    /* Every level must actually exchange.  A degenerate one-rank level would
     * leave recvbuf untouched, and the level below it sends from recvbuf. */
    for (int l = 0; l < nlevels; l++) {
        kccl_comm_impl_t* cl = C(level_comms[l]);
        if (!cl || cl->nranks != 2) return 0;
    }
    const int mode = hier_algo_mode();
    if (mode >= 0) return mode;
    return total >= hier_2shot_min();
}

/* Two-shot stash: move the half of `recvbuf` that this level is about to have
 * overwritten into `work`, so it can be reduced back in afterwards.
 *
 * Must run before the level barrier — the barrier's signal is what tells the
 * peer it may start writing.  mem_copy is synchronous on both plugins, so
 * ordering against the peer needs nothing beyond that placement. */
static kccl_result_t zc_stash(kccl_comm_impl_t* comm, void* work, void* recvbuf,
                              size_t base, size_t len, kccl_dtype_t dtype,
                              int use_dev)
{
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);

    if (nranks < 2 || len == 0) return KCCL_SUCCESS;

    const size_t nelem       = len / elem_size;
    const size_t chunk_count = (nelem + nranks - 1) / nranks;
    const size_t chunk_bytes = chunk_count * elem_size;
    const int    recv_from   = (comm->rank - 1 + nranks) % nranks;

    const size_t ro = base + (size_t)recv_from * chunk_bytes;
    const size_t rr = _chunk_size(base + len, chunk_bytes, ro);
    if (!rr) return KCCL_SUCCESS;

    if (use_dev)
        return comm->ops->mem_copy((char*)work + ro, (char*)recvbuf + ro, rr);
    memcpy((char*)work + ro, (char*)recvbuf + ro, rr);
    return KCCL_SUCCESS;
}

/* ── Two-rank ReduceScatter, split into issue / complete ─────────────────── */

/* `land` is where the chunk goes in the *peer's* buffer.  Pass base for the
 * in-place ring behaviour; the two-shot schedule passes the vacated half. */
static kccl_result_t rs2_issue(kccl_comm_impl_t* comm, void* work,
                               size_t base, size_t len, size_t land,
                               kccl_dtype_t dtype, kccl_stream_t stream)
{
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t end       = base + len;
    kccl_result_t ret      = KCCL_SUCCESS;

    if (nranks < 2 || len == 0) return KCCL_SUCCESS;

    const size_t nelem       = len / elem_size;
    const size_t chunk_count = (nelem + nranks - 1) / nranks;
    const size_t chunk_bytes = chunk_count * elem_size;
    const int    send_to     = (rank + 1) % nranks;

    void* peer_recv = comm->peer_bufs[send_to];
    if (!peer_recv) {
        fprintf(stderr, "[KCCL] rs2: peer_bufs[%d] not set.\n", send_to);
        return KCCL_ERR_INVALID_ARGUMENT;
    }

    /* step 0 of the ring sends the chunk indexed by our own rank */
    size_t so = base + (size_t)rank * chunk_bytes;
    size_t ss = _chunk_size(end, chunk_bytes, so);
    /* Both peers of a two-rank level share every index above it, so they see
     * the same base/len and derive the same landing offset — the receiver's
     * rs2_complete recomputes this from `land` on its own. */
    size_t lo = land + (size_t)rank * chunk_bytes;
    if (ss) RING_PUT_AT(send_to, work, so, peer_recv, lo, ss, dtype);

cleanup:
    return ret;
}

/* acc_dst[range] op= acc_src[range] once the peer's half has landed.
 *
 * The ring schedule passes (work, recvbuf) — accumulate the arriving half into
 * the private accumulator.  The two-shot schedule passes (recvbuf, <our own
 * contribution>) — accumulate the other way round, so the reduced range is left
 * in recvbuf and no staging copy is needed.  See hier_use_2shot(). */
static kccl_result_t rs2_complete(kccl_comm_impl_t* comm, void* acc_dst, void* acc_src,
                                  size_t base, size_t len, size_t land,
                                  kccl_dtype_t dtype, kccl_reduce_op_t op,
                                  kccl_stream_t stream,
                                  size_t* my_off, size_t* my_len)
{
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t end       = base + len;
    kccl_result_t ret      = KCCL_SUCCESS;

    if (nranks < 2 || len == 0) { *my_off = base; *my_len = len; return KCCL_SUCCESS; }

    const size_t nelem       = len / elem_size;
    const size_t chunk_count = (nelem + nranks - 1) / nranks;
    const size_t chunk_bytes = chunk_count * elem_size;
    const int    send_to     = (rank + 1) % nranks;
    const int    recv_from   = (rank - 1 + nranks) % nranks;

    size_t ro = base + (size_t)recv_from * chunk_bytes;   /* our slot in the range  */
    size_t rr = _chunk_size(end, chunk_bytes, ro);
    size_t lo = land + (size_t)recv_from * chunk_bytes;   /* where the peer put it  */

    RING_SYNC(send_to, recv_from);

    if (rr) {
        if (comm->device_type == KCCL_DEVICE_GPU) {
            kccl_buffer_t d = { .ptr=(char*)acc_dst + ro, .size=rr,
                                .dtype=dtype, .count=rr/elem_size };
            kccl_buffer_t s = { .ptr=(char*)acc_src + lo, .size=rr,
                                .dtype=dtype, .count=rr/elem_size };
            ret = comm->ops->reduce(NULL, rank, &d, &s, rr/elem_size,
                                    dtype, op, stream);
            if (ret != KCCL_SUCCESS) goto cleanup;
        } else {
            cpu_local_reduce((char*)acc_dst + ro, (char*)acc_src + lo,
                             rr / elem_size, dtype, op);
        }
    }
    *my_off = ro; *my_len = rr;

cleanup:
    return ret;
}

/* ── Two-rank AllGather, split into issue / complete ─────────────────────── */

static kccl_result_t ag2_issue(kccl_comm_impl_t* comm, void* recvbuf,
                               size_t base, size_t len,
                               kccl_dtype_t dtype, kccl_stream_t stream)
{
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t end       = base + len;
    kccl_result_t ret      = KCCL_SUCCESS;

    if (nranks < 2 || len == 0) return KCCL_SUCCESS;

    const size_t nelem       = len / elem_size;
    const size_t chunk_count = (nelem + nranks - 1) / nranks;
    const size_t chunk_bytes = chunk_count * elem_size;
    const int    send_to     = (rank + 1) % nranks;

    void* peer_recv = comm->peer_bufs[send_to];
    if (!peer_recv) {
        fprintf(stderr, "[KCCL] ag2: peer_bufs[%d] not set.\n", send_to);
        return KCCL_ERR_INVALID_ARGUMENT;
    }

    /* step 0 of the gather sends the chunk we own, index (rank+1) % nranks */
    size_t so = base + (size_t)((rank + 1) % nranks) * chunk_bytes;
    size_t ss = _chunk_size(end, chunk_bytes, so);
    if (ss) RING_PUT(send_to, recvbuf, peer_recv, so, ss, dtype);

cleanup:
    return ret;
}

static kccl_result_t ag2_complete(kccl_comm_impl_t* comm, size_t len,
                                  kccl_stream_t stream)
{
    const int rank   = comm->rank;
    const int nranks = comm->nranks;
    kccl_result_t ret = KCCL_SUCCESS;

    if (nranks < 2 || len == 0) return KCCL_SUCCESS;

    const int send_to   = (rank + 1) % nranks;
    const int recv_from = (rank - 1 + nranks) % nranks;
    RING_SYNC(send_to, recv_from);

cleanup:
    return ret;
}

static int hier_pipeline_mixed(void) {
    static int m = -1;
    if (m < 0) {
        const char* e = getenv("KCCL_HIER_PIPELINE_MIXED");
        m = (e && *e && *e != '0') ? 1 : 0;
    }
    return m;
}

/* Is the pipelined schedule usable for this configuration?
 *
 * Every level must be a plain 2-rank RS/AG — a proxy level concentrates instead
 * of scattering and has no split form, and a wider ring has more than one step
 * per level, which the split helpers above do not model.
 *
 * Mixed plugins stay behind KCCL_HIER_PIPELINE_MIXED.  Nothing in the flush
 * logic forbids them — the hand-off flush is narrow enough to leave other
 * levels' DMAs running — but the inter-node level shares the PCIe root complex
 * with the cross-clique path, so overlapping it against the intra-node levels
 * is not expected to pay off; see hier_pipeline_levels() for the schedule that
 * does.  Note: the all-levels mixed-plugin schedule is provided for
 * measurement rather than as a tuned configuration. */
static int hier_pipeline_ok(kccl_comm_t* level_comms, const unsigned* level_flags,
                            int nlevels)
{
    kccl_comm_impl_t* c0 = C(level_comms[0]);
    if (!c0) return 0;
    int active = 0;                     /* levels that actually move data */
    for (int l = 0; l < nlevels; l++) {
        kccl_comm_impl_t* cl = C(level_comms[l]);
        if (!cl) return 0;
        if (cl->nranks > 2) return 0;
        /* Mixed plugins are off by default (see above).
         * KCCL_HIER_PIPELINE_MIXED=1 lifts the restriction so the inter-node
         * path can be measured. */
        if (cl->ops != c0->ops && !hier_pipeline_mixed()) return 0;
        if (level_flags && level_flags[l] == KCCL_HIER_LEVEL_PROXY) return 0;
        if (cl->nranks == 2) active++;
    }
    /* Nothing to overlap with fewer than two active levels — a single sliced ring
     * just pays the per-slice barrier and round trip for no gain.  Measured on
     * N=2 (level 1 degenerate): 37.85 sequential vs 35.92 with 8 slices. */
    return active >= 2;
}

/* How many *leading* levels to pipeline against each other, leaving the rest to
 * run once over the whole range.
 *
 * All-or-nothing pipelining is the wrong shape for the inter-node hierarchy.
 * Measured at 64 MB on 2 nodes x 4 GPU (KCCL_HIER_PROFILE=1, us/call): the
 * sequential schedule spends 1359 on L0 (NVLink), 1574 on L1 (cross-clique
 * PCIe) and 4042 on L2 (IB).  Slicing *every* level does hide the intra-node
 * levels (2933 -> 651) but inflates L2 from 4042 to 8074, because the IB HCA
 * and the cross-clique P2P path share a PCIe root complex — a net loss at
 * every slice count (13.4/13.1/12.7 GB/s at K=2/4/8 against 16.3 sequential).
 *
 * L0 is the one level on a genuinely separate fabric.  Overlapping L0 with L1
 * and leaving L2 alone should therefore collect the part of the pipelining win
 * that does not cost PCIe contention, and nothing else.
 *
 * KCCL_HIER_PIPELINE_LEVELS:
 *   unset      auto (the default)
 *   0          off, the whole-or-nothing schedule
 *   auto       the leading run of levels served by level 0's plugin
 *   N          pipeline levels 0..N-1, run N..L-1 once over the whole range
 *
 * -1 means auto, 0 means off.
 *
 * Auto is the default because the schedule wins wherever it engages (16 MB
 * 14.8 -> 17.2, 64 MB 15.7 -> 20.1 GB/s).  Note that slicing scatters the
 * inter-node level's window into K pieces: a transport that pre-registers
 * memory must register every window (kccl_allreduce_hier_level_windows), since
 * registering the whole buffer instead costs 2x the message, which does not fit
 * an RTX A5000's 256 MiB BAR1 at 128 MB.
 *
 * Scope: hier_prefix_levels() returns 0 unless a tail level remains, so this
 * affects the three-level inter-node hierarchy only.  The two-level intra-node
 * hierarchy (including any tensor-parallel group that stays inside a node) has
 * npl == nlevels and uses the all-levels schedule. */
static int hier_pipeline_levels(void) {
    static int p = -2;
    if (p == -2) {
        const char* e = getenv("KCCL_HIER_PIPELINE_LEVELS");
        if (!e || !*e)                 p = -1;   /* auto */
        else if (!strcmp(e, "auto"))   p = -1;
        else {
            p = atoi(e);
            if (p < 0) p = 0;
            if (p == 1) p = 0;         /* one level has nothing to overlap with */
            if (p > KCCL_MAX_TOPO_LEVELS) p = KCCL_MAX_TOPO_LEVELS;
        }
    }
    return p;
}

/* Resolve hier_pipeline_levels() against this configuration, or 0 if the
 * level-selective schedule does not apply.
 *
 * The pipelined prefix must be plain 2-rank RS/AG on one plugin, same as the
 * all-levels schedule: the split rs2/ag2 helpers model exactly one send and one
 * gather per level.  The tail is unconstrained — it runs the ordinary
 * ring_rs_range()/ring_ag_range() once per slice — except that a proxy level
 * has no per-slice form, so proxies are excluded everywhere. */
static int hier_prefix_levels(kccl_comm_t* level_comms, const unsigned* level_flags,
                              int nlevels, int nslices)
{
    int want = hier_pipeline_levels();
    if (!want || nslices < 2 || nlevels < 2) return 0;

    kccl_comm_impl_t* c0 = C(level_comms[0]);
    if (!c0) return 0;

    for (int l = 0; l < nlevels; l++) {
        if (!C(level_comms[l])) return 0;
        if (level_flags && level_flags[l] == KCCL_HIER_LEVEL_PROXY) return 0;
    }

    int lead = 0;                       /* leading run on level 0's plugin */
    while (lead < nlevels) {
        kccl_comm_impl_t* cl = C(level_comms[lead]);
        if (cl->ops != c0->ops || cl->nranks != 2) break;
        lead++;
    }
    int npl = (want < 0) ? lead : (want < lead ? want : lead);

    /* Two pipelined levels is the minimum that overlaps anything, and leaving
     * no tail is just the all-levels schedule under another name. */
    if (npl < 2 || npl >= nlevels) return 0;
    return npl;
}

/* Every byte window a given level touches — the per-slice generalization of
 * kccl_allreduce_hier_level_range().
 *
 * The sequential schedule leaves a tail level one contiguous window, which is
 * what that function returns.  Level-selective pipelining slices the buffer
 * into K pieces and runs the tail once per piece, so the same level now touches
 * K windows spread at a stride.  A transport that must pre-register memory
 * needs all of them: registering only the first makes a sliced 128 MB abort
 * rather than run (the second slice's put finds no lkey), and registering the
 * whole buffer instead costs 2x the message, which is what does not fit the
 * 256 MiB BAR1 of an RTX A5000 at 128 MB.  Summed over the windows, the total
 * registered is the same count/(n0*n1) the sequential path registers.
 *
 * Both members of a tail level's group derive identical windows: the group
 * differs only in that level's coordinate, so its two ranks made the same
 * choice at every level above.  Callers therefore exchange window i with
 * window i and need no further agreement protocol. */
kccl_result_t kccl_allreduce_hier_level_windows(
    kccl_comm_t* level_comms, const unsigned* level_flags,
    int nlevels, int level,
    size_t count, kccl_dtype_t dtype,
    size_t* off_bytes, size_t* len_bytes, int max_win, int* nwin_out)
{
    if (!level_comms || !off_bytes || !len_bytes || !nwin_out || max_win < 1)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (level < 0 || level >= nlevels || nlevels > KCCL_MAX_TOPO_LEVELS)
        return KCCL_ERR_INVALID_ARGUMENT;

    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t total     = count * elem_size;

    const int nsl = hier_pipeline_slices(total, nlevels);
    const int npl = hier_prefix_levels(level_comms, level_flags, nlevels, nsl);

    /* Not sliced, or the level is inside the pipelined prefix and so still sees
     * one window per call: the sequential answer stands. */
    if (npl == 0 || level < npl) {
        *nwin_out = 1;
        return kccl_allreduce_hier_level_range(level_comms, level_flags,
                                               nlevels, level, count, dtype,
                                               &off_bytes[0], &len_bytes[0]);
    }

    /* Slice boundaries — must match hier_pipelined() exactly. */
    const size_t gran = ((size_t)1 << nlevels) * elem_size;
    size_t sl = ((total / (size_t)nsl + gran - 1) / gran) * gran;
    if (sl == 0) sl = gran;

    size_t off[KCCL_HIER_MAX_SLICES], len[KCCL_HIER_MAX_SLICES];
    int K = 0;
    for (size_t b = 0; b < total && K < nsl; b += sl) {
        off[K] = b;
        len[K] = (b + sl <= total) ? sl : total - b;
        K++;
    }
    if (K == 0) return KCCL_ERR_INVALID_ARGUMENT;
    if (off[K - 1] + len[K - 1] < total) len[K - 1] = total - off[K - 1];
    if (K > max_win) return KCCL_ERR_OUT_OF_MEMORY;

    /* Narrow each slice through the levels above `level`.  For a two-rank level
     * this is the same arithmetic rs2_complete() applies at run time:
     * (rank-1+n)%n == (rank+1)%n when n==2, and hier_prefix_levels() admits a
     * pipelined prefix only when every one of its levels has exactly two
     * ranks. */
    for (int s = 0; s < K; s++) {
        for (int l = 0; l < level; l++) {
            kccl_comm_impl_t* c = C(level_comms[l]);
            if (!c) return KCCL_ERR_INVALID_ARGUMENT;
            const int n = c->nranks;
            if (n == 1) continue;
            if (level_flags && level_flags[l] == KCCL_HIER_LEVEL_PROXY) continue;
            const size_t nel_l       = len[s] / elem_size;
            const size_t chunk_count = (nel_l + n - 1) / n;
            const size_t chunk_bytes = chunk_count * elem_size;
            const size_t end         = off[s] + len[s];
            const int    mc          = (c->rank + 1) % n;
            const size_t new_off     = off[s] + (size_t)mc * chunk_bytes;
            len[s] = _chunk_size(end, chunk_bytes, new_off);
            off[s] = new_off;
        }
        off_bytes[s] = off[s];
        len_bytes[s] = len[s];
    }
    *nwin_out = K;
    return KCCL_SUCCESS;
}

static kccl_result_t hier_pipelined(const void* sendbuf, void* recvbuf, void* work,
                                    size_t total,
                                    kccl_dtype_t dtype, kccl_reduce_op_t op,
                                    kccl_comm_t* level_comms, int nlevels, int npl,
                                    int nslices, int use_dev, int zc,
                                    kccl_stream_t stream)
{
    kccl_comm_impl_t* c0  = C(level_comms[0]);
    const size_t elem_size = kccl_dtype_size(dtype);
    kccl_result_t ret      = KCCL_SUCCESS;

    /* Slice boundaries.  Each level halves the range, so a slice length that is
     * a multiple of 2^nlevels elements keeps every level's split even; the last
     * slice absorbs the remainder and _chunk_size() handles the ragged edge. */
    const size_t gran = ((size_t)1 << nlevels) * elem_size;
    size_t sl = ((total / (size_t)nslices + gran - 1) / gran) * gran;
    if (sl == 0) sl = gran;

    size_t off[KCCL_HIER_MAX_SLICES], len[KCCL_HIER_MAX_SLICES];
    size_t offs [KCCL_HIER_MAX_SLICES][KCCL_MAX_TOPO_LEVELS];
    size_t lens [KCCL_HIER_MAX_SLICES][KCCL_MAX_TOPO_LEVELS];
    size_t lands[KCCL_HIER_MAX_SLICES][KCCL_MAX_TOPO_LEVELS];

    int K = 0;
    for (size_t b = 0; b < total && K < nslices; b += sl) {
        off[K] = b;
        len[K] = (b + sl <= total) ? sl : total - b;
        K++;
    }
    if (K == 0) return KCCL_ERR_INVALID_ARGUMENT;
    /* Rounding up the slice size can leave a tail uncovered — give it to the
     * last slice rather than dropping it. */
    if (off[K-1] + len[K-1] < total) len[K-1] = total - off[K-1];

    /* ── Descent, pipelined prefix: level l works on slice t-l ──
     *
     * npl == nlevels is the whole-hierarchy schedule and leaves the tail loops
     * below empty; npl < nlevels stops the wavefront after the prefix and hands
     * a per-slice range to each tail level.  Both members of a tail level's
     * group agree on those ranges: the group differs only in that level's
     * coordinate, so its two ranks made identical choices at every level above
     * and each of their slice ranges came out the same. */
    for (int t = 0; t < K + npl - 1; t++) {
        for (int l = 0; l < npl; l++) {
            int s = t - l;
            if (s < 0 || s >= K) continue;
            kccl_comm_impl_t* cl = C(level_comms[l]);
            offs[s][l] = off[s]; lens[s][l] = len[s];

            /* Plugin hand-off, per slice.  Same hazard as the sequential path
             * and the same fix — before the barrier, because the barrier's
             * signal is what lets the peer start writing.  Both plugins' flushes
             * are deliberately narrower than a device barrier so the other
             * levels' in-flight DMAs keep running; see gpu_device_sync(). */
            if (l > 0) {
                /* Two-shot lands the peer's chunk in a *vacated* range that
                 * nothing is reading, so the plugin hand-off is all it needs.
                 * The ring accumulator lands it in recvbuf on top of what the
                 * level above is still reducing from, and needs the full
                 * level-entry quiesce — see level_entry_flush().  That waits on
                 * the whole op stream, so it also drains the other slices; the
                 * pipelining is given up to keep the answer right, on a path
                 * only in-place or KCCL_HIER_ALGO=ring reaches. */
                ret = zc ? level_handoff_flush(C(level_comms[l - 1]), cl, stream)
                         : level_entry_flush  (C(level_comms[l - 1]), cl, stream);
                if (ret != KCCL_SUCCESS) return ret;
            }

            /* Two-shot, level 1 and deeper: our contribution and the peer's
             * arriving chunk both want recvbuf[mine].
             *
             * The cheap way out is not to stage ours away but to steer theirs
             * elsewhere — into the half of the parent range that *this* rank
             * gave up one level ago.  Those bytes were PUT to the peer and read
             * for the last time by that level's RING_SYNC, and nothing touches
             * them again until the same level's all-gather on the way out, which
             * waits on a barrier until both ranks have finished their descent.
             * So they are
             * free, they are exactly the size we need, and both members of the
             * group compute the same offset because they agree on every index
             * above this level.
             *
             * When the split is ragged the vacated half can be short; fall back
             * to staging our own half into `work` for that slice. */
            size_t land = off[s];
            if (zc && l > 0) {
                const size_t pbase = offs[s][l - 1], plen = lens[s][l - 1];
                const size_t dead_off = (off[s] == pbase) ? off[s] + len[s] : pbase;
                const size_t dead_len = plen - len[s];
                if (dead_len >= len[s]) {
                    land = dead_off;
                } else {
                    PROF_TICK(t_st);
                    ret = zc_stash(cl, work, recvbuf, off[s], len[s], dtype, use_dev);
                    PROF_ADD(tl_prof.copy_us, t_st);
                    if (ret != KCCL_SUCCESS) return ret;
                }
            }
            lands[s][l] = land;

            PROF_TICK(t_bar);
            ret = comm_barrier(cl, stream);
            PROF_ADD(tl_prof.bar_us[l], t_bar);
            if (ret != KCCL_SUCCESS) return ret;

            /* Ring sends from the accumulator; two-shot sends our own
             * contribution, which lives in sendbuf at level 0 and in recvbuf
             * (reduced by the level above) from level 1 on. */
            void* put_src = !zc ? work
                          : (l == 0 ? (void*)(uintptr_t)sendbuf : recvbuf);
            ret = rs2_issue(cl, put_src, off[s], len[s], land, dtype, stream);
            if (ret != KCCL_SUCCESS) return ret;
        }
        for (int l = 0; l < npl; l++) {
            int s = t - l;
            if (s < 0 || s >= K) continue;
            size_t no = off[s], nl = len[s];
            const int staged = zc && l > 0 && lands[s][l] == off[s];
            void* acc_dst = zc ? recvbuf : work;
            void* acc_src = !zc      ? recvbuf
                          : (l == 0) ? (void*)(uintptr_t)sendbuf
                          : staged   ? work        /* our half was staged away */
                                     : recvbuf;    /* theirs landed in the gap */
            PROF_TICK(t_rs);
            ret = rs2_complete(C(level_comms[l]), acc_dst, acc_src,
                               off[s], len[s], lands[s][l],
                               dtype, op, stream, &no, &nl);
            PROF_ADD(tl_prof.rs_us[l], t_rs);
            if (ret != KCCL_SUCCESS) return ret;
            off[s] = no; len[s] = nl;
        }
    }

    /* ── Descent, whole-range tail: levels npl..L-1 ──
     *
     * One barrier per level, not per slice.  The barrier exists to stop this
     * level's peers landing in recvbuf while the level above is still reducing
     * out of it; the level-entry flush before it drains every slice's reduce at
     * once, and the peer's signal says the same about theirs, so the single
     * barrier covers all K ranges.  Then the ordinary ring, once per slice —
     * this level is not being overlapped with anything, it is only being asked
     * to move the same bytes it always did in K pieces instead of one.
     *
     * Deliberately *not* pipelined: on the inter-node hierarchy this tail is
     * the IB level, and slicing it against the intra-node levels is what made
     * the all-levels schedule lose — see hier_pipeline_levels(). */
    for (int l = npl; l < nlevels; l++) {
        kccl_comm_impl_t* cl = C(level_comms[l]);

        ret = level_entry_flush(C(level_comms[l - 1]), cl, stream);
        if (ret != KCCL_SUCCESS) return ret;

        PROF_TICK(t_bar);
        ret = comm_barrier(cl, stream);
        PROF_ADD(tl_prof.bar_us[l], t_bar);
        if (ret != KCCL_SUCCESS) return ret;

        for (int s = 0; s < K; s++) {
            offs[s][l] = off[s]; lens[s][l] = len[s];
            size_t no = off[s], nl = len[s];
            PROF_TICK(t_rs);
            ret = ring_rs_range(cl, work, recvbuf, off[s], len[s],
                                dtype, op, stream, &no, &nl);
            PROF_ADD(tl_prof.rs_us[l], t_rs);
            if (ret != KCCL_SUCCESS) return ret;
            off[s] = no; len[s] = nl;
        }
    }

    /* Seed the unwind with each slice's globally reduced range.  Two-shot
     * reduced straight into recvbuf, so there is nothing to seed. */
    for (int s = 0; !zc && s < K; s++) {
        if (!len[s]) continue;
        PROF_TICK(t_seed);
        if (use_dev)
            ret = c0->ops->mem_copy((char*)recvbuf + off[s], (char*)work + off[s], len[s]);
        else
            host_copy(c0, (char*)recvbuf + off[s], (char*)work + off[s], len[s]);
        PROF_ADD(tl_prof.seed_us, t_seed);
        if (ret != KCCL_SUCCESS) return ret;
    }

    /* ── Unwind, whole-range tail: levels L-1..npl, slowest first ── */
    for (int l = nlevels - 1; l >= npl; l--) {
        if (l + 1 < nlevels) {
            ret = level_handoff_flush(C(level_comms[l + 1]),
                                      C(level_comms[l]), stream);
            if (ret != KCCL_SUCCESS) return ret;
        }
        for (int s = 0; s < K; s++) {
            PROF_TICK(t_ag);
            ret = ring_ag_range(C(level_comms[l]), recvbuf,
                                offs[s][l], lens[s][l], dtype, stream);
            PROF_ADD(tl_prof.ag_us[l], t_ag);
            if (ret != KCCL_SUCCESS) return ret;
        }
    }

    /* ── Unwind, pipelined prefix: level npl-1-j works on slice u-j ── */
    for (int u = 0; u < K + npl - 1; u++) {
        for (int j = 0; j < npl; j++) {
            int l = npl - 1 - j, s = u - j;
            if (s < 0 || s >= K) continue;
            if (l + 1 < nlevels) {
                ret = level_handoff_flush(C(level_comms[l + 1]),
                                          C(level_comms[l]), stream);
                if (ret != KCCL_SUCCESS) return ret;
            }
            /* Two-shot: level l+1 landed its peer's chunks in the half this
             * rank vacated at level l, which is where this level's all-gather
             * writes.  Wait until the peer is done reading its own. */
            if (zc && l + 1 < nlevels && s == 0) {
                PROF_TICK(t_ubar);
                ret = comm_barrier(C(level_comms[l]), stream);
                PROF_ADD(tl_prof.bar_us[l], t_ubar);
                if (ret != KCCL_SUCCESS) return ret;
            }
            ret = ag2_issue(C(level_comms[l]), recvbuf,
                            offs[s][l], lens[s][l], dtype, stream);
            if (ret != KCCL_SUCCESS) return ret;
        }
        for (int j = 0; j < npl; j++) {
            int l = npl - 1 - j, s = u - j;
            if (s < 0 || s >= K) continue;
            PROF_TICK(t_ag);
            ret = ag2_complete(C(level_comms[l]), lens[s][l], stream);
            PROF_ADD(tl_prof.ag_us[l], t_ag);
            if (ret != KCCL_SUCCESS) return ret;
        }
    }
    return ret;
}

/* Ranks in the whole hierarchy, as seen by a rank that enters every level. */
static int hier_nranks(const kccl_comm_t* level_comms, int nlevels)
{
    int n = 1;
    for (int l = 0; l < nlevels; l++) n *= C(level_comms[l])->nranks;
    return n;
}

kccl_result_t kccl_allreduce_hier(
    const void* sendbuf, void* recvbuf, void* workbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_t* level_comms, const unsigned* level_flags,
    int nlevels, kccl_stream_t stream)
{
    if (!level_comms || nlevels < 1 || nlevels > KCCL_MAX_TOPO_LEVELS)
        return KCCL_ERR_INVALID_ARGUMENT;

    kccl_comm_impl_t* c0 = C(level_comms[0]);
    if (!c0) return KCCL_ERR_INVALID_ARGUMENT;

    for (int l = 0; l < nlevels; l++) {
        kccl_comm_impl_t* c = C(level_comms[l]);
        if (!c) return KCCL_ERR_INVALID_ARGUMENT;
        /* The level schedules below copy and scale on the host wherever the
         * plugin is not the GPU one. */
        if (no_host_touch(c)) return KCCL_ERR_NOT_SUPPORTED;
        kccl_result_t dt_ret = check_avg(c, op);
        if (dt_ret != KCCL_SUCCESS) return dt_ret;
        if (c->nranks == 1) continue;
        dt_ret = check_reduce_args(c, dtype, op);
        if (dt_ret != KCCL_SUCCESS) return dt_ret;
    }

    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t total     = count * elem_size;
    const int    use_dev   = (c0->device_type == KCCL_DEVICE_GPU);

    kccl_result_t ret      = KCCL_SUCCESS;
    kccl_memory_t work_mem = NULL;   /* non-NULL → we allocated via the plugin  */
    int           work_malloced = 0; /* true    → we allocated via malloc()     */
    void*         work     = workbuf;

    /* Which schedule?  Two-shot needs the pipelined schedule's eligibility as
     * well as its own, and it changes what `work` is for: the ring accumulator
     * opens as a full copy of sendbuf, the two-shot scratch only ever holds one
     * level's stashed half. */
    const int nsl = hier_pipeline_slices(total, nlevels);

    /* Level-selective pipelining, when asked for: overlap a leading prefix of
     * levels and run the rest once over the whole range.  It takes precedence
     * over the all-levels schedule because the configuration it exists for —
     * a mixed-plugin hierarchy — is one the all-levels schedule declines anyway,
     * and it always uses the ring accumulator: two-shot's trick is to land the
     * peer's chunk in a range vacated one level up, which the tail levels, whose
     * ranges come from a different schedule, cannot supply. */
    const int npl = hier_prefix_levels(level_comms, level_flags, nlevels, nsl);
    const int pipelined = npl ? 1
                        : (nsl >= 2 && hier_pipeline_ok(level_comms, level_flags, nlevels));
    const int zc = pipelined && !npl &&
                   hier_use_2shot(total, sendbuf, recvbuf, level_comms, nlevels);

    /* Accumulator: a private copy of our contribution.  recvbuf is the landing
     * zone for peers, so it cannot double as the accumulator. */
    if (use_dev) {
        if (!c0->ops->mem_copy) return KCCL_ERR_NOT_SUPPORTED;
        if (!work) {
            if (c0->scratch_ptr && total <= c0->scratch_size) {
                work = c0->scratch_ptr;
            } else {
                ret = c0->ops->mem_alloc(&work_mem, total, KCCL_MEM_DEVICE);
                if (ret != KCCL_SUCCESS) return ret;
                work = *(void**)work_mem;
            }
        }
        /* Two-shot never reads `work` before writing it — skip the copy that
         * is 9.5 % of a 128 MB call. */
        if (!zc) {
            PROF_TICK(t_cp);
            ret = c0->ops->mem_copy(work, sendbuf, total);
            PROF_ADD(tl_prof.copy_us, t_cp);
            if (ret != KCCL_SUCCESS) goto done;
        }
    } else {
        /* The last level's scratch is registered with the transport that
         * puts from `work` across the slowest link. */
        for (int l = nlevels - 1; !work && l >= 0; l--) {
            kccl_comm_impl_t* c = C(level_comms[l]);
            if (c->device_type != KCCL_DEVICE_GPU && c->scratch_ptr &&
                total <= c->scratch_size)
                work = c->scratch_ptr;
        }
        if (!work) {
            work = malloc(total);
            if (!work) return KCCL_ERR_OUT_OF_MEMORY;
            work_malloced = 1;
        }
        if (!zc) {
            PROF_TICK(t_cp);
            host_copy(c0, work, sendbuf, total);
            PROF_ADD(tl_prof.copy_us, t_cp);
        }
    }
    tl_prof.calls++;

    /* Pipelined schedule, when asked for and applicable.  Falls through to the
     * sequential path otherwise. */
    if (pipelined) {
        ret = hier_pipelined(sendbuf, recvbuf, work, total, dtype, op,
                             level_comms, nlevels, npl ? npl : nlevels,
                             nsl, use_dev, zc, stream);
        /* Scales the whole buffer on every rank; the sequential path scales
         * only the range each rank owns. */
        if (ret == KCCL_SUCCESS && op == KCCL_REDUCE_AVG)
            avg_scale(c0, recvbuf, count, dtype, hier_nranks(level_comms, nlevels));
        goto done;
    }

    size_t   offs[KCCL_MAX_TOPO_LEVELS], lens[KCCL_MAX_TOPO_LEVELS];
    unsigned kind[KCCL_MAX_TOPO_LEVELS];
    size_t   off = 0, len = total;
    int      descended  = 0;   /* levels actually entered */
    int      handed_off = 0;   /* true: we gave our data to a proxy and stopped */

    /* ── Descent: ReduceScatter (or hand-off to a proxy), fastest level first ── */
    for (int l = 0; l < nlevels; l++) {
        kccl_comm_impl_t* cl = C(level_comms[l]);

        /* Plugin hand-off flush — see level_handoff_flush().  Once per
         * boundary, which is what lets the incoming plugin drop the
         * cudaDeviceSynchronize() it would otherwise need on every transfer.
         *
         * It has to come *before* the barrier below, not after: the barrier's
         * signal is what tells our peers they may start writing. */
        if (l > 0) {
            ret = level_entry_flush(C(level_comms[l - 1]), cl, stream);
            if (ret != KCCL_SUCCESS) goto done;
        }

        /* Barrier before entering a level.
         *
         * Level l's peers PUT into our recvbuf, and at level l-1 we were still
         * *reading* that same region to accumulate.  A peer that finished its
         * level l-1 earlier could otherwise overwrite bytes we have not consumed
         * yet — the two levels use different semaphores, so nothing else orders
         * them.  Level 0 gets the same barrier for in-place (sendbuf==recvbuf)
         * safety, matching kccl_allreduce_ring. */
        PROF_TICK(t_bar);
        ret = comm_barrier(cl, stream);
        PROF_ADD(tl_prof.bar_us[l], t_bar);
        if (ret != KCCL_SUCCESS) goto done;

        offs[l] = off; lens[l] = len;
        kind[l] = level_flags ? level_flags[l] : KCCL_HIER_LEVEL_RS_AG;
        descended = l + 1;

        PROF_TICK(t_rs);
        if (kind[l] == KCCL_HIER_LEVEL_PROXY) {
            /* Range is unchanged: both members hold the same window, the proxy
             * simply ends up owning the sum of them. */
            ret = level_reduce_to_proxy(cl, work, recvbuf, off, len,
                                        dtype, op, stream);
            if (ret == KCCL_SUCCESS && cl->rank != 0) handed_off = 1;
        } else {
            ret = ring_rs_range(cl, work, recvbuf, off, len,
                                dtype, op, stream, &off, &len);
        }
        PROF_ADD(tl_prof.rs_us[l], t_rs);
        if (ret != KCCL_SUCCESS) goto done;

        /* Non-proxy members take no part in any deeper level. */
        if (handed_off) break;
    }

    /* work[off, off+len) is now reduced across every rank — seed the unwind. */
    /* Only a rank that reached the innermost level holds a globally reduced
     * range to seed the unwind with; a rank that handed off to a proxy will
     * receive its data in the proxy broadcast instead. */
    if (!handed_off && len) {
        PROF_TICK(t_seed);
        if (use_dev)
            ret = c0->ops->mem_copy((char*)recvbuf + off, (char*)work + off, len);
        else
            host_copy(c0, (char*)recvbuf + off, (char*)work + off, len);
        PROF_ADD(tl_prof.seed_us, t_seed);
        if (ret != KCCL_SUCCESS) goto done;
        /* Scale here, once: a rank that handed off has only placeholders for
         * the deeper levels, and receives this range already scaled. */
        if (op == KCCL_REDUCE_AVG)
            avg_scale(c0, (char*)recvbuf + off, len / elem_size, dtype,
                      hier_nranks(level_comms, nlevels));
    }

    /* ── Unwind: AllGather (or proxy broadcast), slowest level first ── */
    for (int l = descended - 1; l >= 0; l--) {
        /* Same hand-off hazard, mirrored: level l+1 was served by another
         * plugin and may still be writing the range level l is about to
         * broadcast.  (The descent's seed copy is synchronous, so the first
         * iteration has nothing to wait for; the boundary crossings do.) */
        if (l + 1 < descended) {
            ret = level_handoff_flush(C(level_comms[l + 1]), C(level_comms[l]),
                                      stream);
            if (ret != KCCL_SUCCESS) goto done;
        }

        PROF_TICK(t_ag);
        if (kind[l] == KCCL_HIER_LEVEL_PROXY)
            ret = level_broadcast_from_proxy(C(level_comms[l]), recvbuf,
                                             offs[l], lens[l], dtype, stream);
        else
            ret = ring_ag_range(C(level_comms[l]), recvbuf, offs[l], lens[l],
                                dtype, stream);
        PROF_ADD(tl_prof.ag_us[l], t_ag);
        if (ret != KCCL_SUCCESS) goto done;
    }

done:
    if (work_mem)           c0->ops->mem_free(work_mem);
    else if (work_malloced) free(work);
    /* a caller-supplied workbuf is never freed here */
    return ret;
}

/* ─────────────────────────────────────────────────────────────────────────
 * kccl_allgather  (Ring algorithm)
 *
 * Each rank contributes `count` elements; output has nranks*count elements.
 * recvbuf[rank * count .. (rank+1)*count) starts with this rank's sendbuf.
 * ───────────────────────────────────────────────────────────────────────── */
kccl_result_t kccl_allgather(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype,
    kccl_comm_t comm_h, kccl_stream_t stream)
{
    kccl_comm_impl_t* comm = C(comm_h);
    const int    rank      = comm->rank;
    const int    nranks    = comm->nranks;
    const size_t elem_size = kccl_dtype_size(dtype);
    const size_t chunk     = count * elem_size;
    kccl_result_t ret      = KCCL_SUCCESS;

    /* Every slot of recvbuf starts on a granule, or the plugin cannot take it. */
    if (misaligned(comm, chunk)) return KCCL_ERR_NOT_SUPPORTED;

    /* Place our own data.  On the host, a sendbuf outside recvbuf is copied
     * after the barrier, piece by piece, so that each piece's put overlaps
     * the next copy; one inside recvbuf may be overwritten by peers once
     * the barrier is passed, so it is copied first. */
    char* own = kptr(comm, recvbuf, (size_t)rank * chunk);
    const char* src = sendbuf;
    const uintptr_t s0 = (uintptr_t)sendbuf, r0 = (uintptr_t)recvbuf;
    const int outside = (uintptr_t)kptr(comm, sendbuf, chunk) <= r0 ||
                        s0 >= (uintptr_t)kptr(comm, recvbuf, (size_t)nranks * chunk);
    const int host_copy_own = !comm->device_mem && nranks > 1 && outside;
    if (comm->device_type == KCCL_DEVICE_GPU && comm->ops->mem_copy)
        comm->ops->mem_copy(own, sendbuf, chunk);
    else if (comm->device_type == KCCL_DEVICE_GPU)
        memcpy(own, sendbuf, chunk);
    else if (no_host_touch(comm)) {
        if (own != src) {
            ret = comm->ops->mem_copy(own, sendbuf, chunk);
            if (ret != KCCL_SUCCESS) return ret;
        }
    } else if (!host_copy_own && own != src)
        host_copy(comm, own, sendbuf, chunk);

    if (nranks == 1) return KCCL_SUCCESS;

    /* Entry barrier — the same one kccl_allreduce_ring takes, and for the same
     * reason: our first ring PUT lands in a peer's recvbuf, so no rank may start
     * one until every rank has left whatever collective ran before this.
     *
     * Without it, chaining collectives on one communicator deadlocks.  In the
     * CPU-plugin hierarchy the sequence is AllReduce → (inter-node exchange) →
     * AllGather, and the exchange in between synchronises across nodes but not
     * across the local ranks that share this communicator.  A local rank that
     * reaches the AllGather early PUTs and signals into a peer still inside the
     * AllReduce; that peer's counter for us advances a step ahead, and from
     * there every wait on this pairing is off by one.  It surfaced as
     * KCCL_ERR_TIMEOUT at >= 4 MB, where the skew between ranks is large enough
     * to lose the race reliably. */
    ret = comm_barrier(comm, stream);
    if (ret != KCCL_SUCCESS) return ret;

    const int send_to   = (rank + 1) % nranks;
    const int recv_from = (rank - 1 + nranks) % nranks;

    if (!comm->peer_bufs[send_to]) {
        fprintf(stderr, "[KCCL] allgather: peer_bufs[%d] not set.\n", send_to);
        return KCCL_ERR_INVALID_ARGUMENT;
    }
    void* peer_next_recv = comm->peer_bufs[send_to];

    for (int step = 0; step < nranks - 1; step++) {
        int send_chunk = ((rank - step) % nranks + nranks) % nranks;
        size_t send_off = (size_t)send_chunk * chunk;

        if (step == 0 && host_copy_own) {
            size_t piece = ring_piece_bytes() / elem_size * elem_size;
            if (piece == 0 || piece > chunk) piece = chunk;
            for (size_t off = 0; off < chunk; off += piece) {
                const size_t len = chunk - off < piece ? chunk - off : piece;
                host_copy(comm, own + off, (const char*)sendbuf + off, len);
                RING_PUT(send_to, recvbuf, peer_next_recv, send_off + off, len, dtype);
            }
        } else {
            RING_PUT(send_to, recvbuf, peer_next_recv, send_off, chunk, dtype);
        }
        RING_SYNC(send_to, recv_from);
    }

cleanup:
    return ret;
}

/* ─────────────────────────────────────────────────────────────────────────
 * kccl_allreduce_ring_rs / _ag  — the two halves of the ring AllReduce
 *
 * For a hierarchical caller that has its own exchange to run between them.
 * Both take the SAME buffer convention as kccl_allreduce: `recvbuf` is the
 * full `count`-element buffer and is the one registered with
 * kccl_comm_register_peer_buf, because that is where peers PUT.
 *
 * This is deliberately not kccl_reducescatter() below: that entry point takes a
 * chunk-sized recvbuf, which cannot double as the landing area the ring needs
 * (and see the note there — it does not work for nranks > 2).
 * ───────────────────────────────────────────────────────────────────────── */
/* Callers of the half-ring entry points turn the chunk index back into an
 * offset with the unrounded chunk size, ceil(count / nranks) elements, so a
 * plugin with a copy/reduce granule takes only counts whose chunks already
 * fall on granules — the rounding in kccl_allreduce_ring_phases() is then a
 * no-op. */
static int ring_half_misaligned(const kccl_comm_impl_t* comm, size_t count,
                                kccl_dtype_t dtype)
{
    const size_t esz   = kccl_dtype_size(dtype);
    const size_t chunk = (count + (size_t)comm->nranks - 1) / (size_t)comm->nranks * esz;
    return misaligned(comm, count * esz) || misaligned(comm, chunk);
}

kccl_result_t kccl_allreduce_ring_rs(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_t comm_h, kccl_stream_t stream, int* my_chunk_out)
{
    kccl_comm_impl_t* comm = C(comm_h);
    if (comm && ring_half_misaligned(comm, count, dtype))
        return KCCL_ERR_NOT_SUPPORTED;
    if (comm && comm->nranks > 1) {
        kccl_result_t dt_ret = check_reduce_args(comm, dtype, op);
        if (dt_ret != KCCL_SUCCESS) return dt_ret;
    }
    return kccl_allreduce_ring_phases(sendbuf, recvbuf, count, dtype, op,
                                      C(comm_h), stream,
                                      RING_PHASE_RS, my_chunk_out);
}

kccl_result_t kccl_allreduce_ring_ag(
    void* recvbuf, size_t count, kccl_dtype_t dtype,
    kccl_comm_t comm_h, kccl_stream_t stream)
{
    kccl_comm_impl_t* comm = C(comm_h);
    if (comm && ring_half_misaligned(comm, count, dtype))
        return KCCL_ERR_NOT_SUPPORTED;
    /* sendbuf NULL: the AllGather half reduces nothing and reads only recvbuf.
     * KCCL_REDUCE_SUM is passed for the signature's sake and never applied. */
    return kccl_allreduce_ring_phases(NULL, recvbuf, count, dtype,
                                      KCCL_REDUCE_SUM, C(comm_h), stream,
                                      RING_PHASE_AG, NULL);
}

/* ─────────────────────────────────────────────────────────────────────────
 * kccl_reducescatter  (Ring algorithm)
 *
 * Each rank contributes `count * nranks` elements; receives `count` elements
 * (its own reduced chunk).
 *
 * Rank r receives chunk r of the reduced vector.
 *
 * When this rank's own receive buffer is registered (see the general path
 * below) the collective is a ring reduce-scatter and works for any N and
 * for device memory.  Without it, the legacy host-memory fallback at the
 * end of the function runs; that fallback is correct only for nranks == 2,
 * because `recv_area` is a private allocation that no peer writes into.
 * ───────────────────────────────────────────────────────────────────────── */
kccl_result_t kccl_reducescatter(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_t comm_h, kccl_stream_t stream)
{
    kccl_comm_impl_t* comm  = C(comm_h);
    const int    rank       = comm->rank;
    const int    nranks     = comm->nranks;
    const size_t elem_size  = kccl_dtype_size(dtype);
    const size_t chunk      = count * elem_size;           /* per-rank chunk */
    const size_t total      = (size_t)nranks * chunk;
    kccl_result_t ret       = check_avg(comm, op);
    if (ret != KCCL_SUCCESS) return ret;

    /* Each rank's chunk starts on a granule, or the plugin cannot take it. */
    if (misaligned(comm, chunk)) return KCCL_ERR_NOT_SUPPORTED;

    if (nranks == 1) {
        if (comm->device_type == KCCL_DEVICE_GPU && comm->ops->mem_copy)
            comm->ops->mem_copy(recvbuf, sendbuf, chunk);
        else if (no_host_touch(comm))
            return recvbuf == sendbuf ? KCCL_SUCCESS
                                      : comm->ops->mem_copy(recvbuf, sendbuf, chunk);
        else
            memcpy(recvbuf, sendbuf, chunk);
        return KCCL_SUCCESS;
    }

    ret = check_reduce_args(comm, dtype, op);
    if (ret != KCCL_SUCCESS) return ret;

    const int send_to   = (rank + 1) % nranks;
    const int recv_from = (rank - 1 + nranks) % nranks;

    if (!comm->peer_bufs[send_to]) {
        fprintf(stderr, "[KCCL] reducescatter: peer_bufs[%d] not set.\n", send_to);
        return KCCL_ERR_INVALID_ARGUMENT;
    }

    /* Ring reduce-scatter into this rank's registered receive buffer (the
     * only area peers can PUT into), then deliver chunk `rank`.
     *
     * The ring leaves chunk (rank+1) % N fully reduced on rank `rank`, i.e.
     * chunk r ends up on rank r-1.  One extra chunk-sized PUT from each rank
     * to its successor moves every chunk to its owner; the barrier in between
     * keeps that PUT from landing while the ring is still reading the
     * region.  recvbuf may be the registered buffer itself. */
    /* Every rank sees the same sizes, so all of them reject together. */
    for (int p = 0; p < nranks; p++) {
        const size_t have_sz = p == rank ? (comm->own_buf ? comm->own_buf_size : 0)
                                         : comm->peer_buf_sizes[p];
        if (have_sz < total) {
            fprintf(stderr, "[KCCL] reducescatter: rank %d registered %zu bytes; every "
                            "rank's receive buffer must hold nranks * count elements "
                            "(%zu bytes)\n", p, have_sz, total);
            return KCCL_ERR_INVALID_ARGUMENT;
        }
    }
    const uintptr_t rb0 = (uintptr_t)recvbuf, ob0 = (uintptr_t)comm->own_buf;
    if (comm->device_mem &&
        rb0 < (uintptr_t)kptr(comm, comm->own_buf, align_up(comm, comm->own_buf_size)) &&
        ob0 < (uintptr_t)kptr(comm, recvbuf, chunk)) {
        fprintf(stderr, "[KCCL] reducescatter: in device memory, recvbuf must not "
                        "overlap the registered receive buffer\n");
        return KCCL_ERR_NOT_SUPPORTED;
    }
    int have = -1;
    ret = kccl_allreduce_ring_rs(sendbuf, comm->own_buf,
                                 (size_t)nranks * count, dtype, op,
                                 comm_h, stream, &have);
    if (ret != KCCL_SUCCESS) return ret;
    if (have < 0) have = send_to;
    ret = kccl_barrier(comm_h, stream);
    if (ret != KCCL_SUCCESS) return ret;
    kccl_buffer_t lb = { .ptr=kptr(comm, comm->own_buf, (size_t)have * chunk),
                         .size=chunk, .dtype=dtype, .count=count };
    kccl_buffer_t rb = { .ptr=kptr(comm, comm->peer_bufs[send_to],
                                   (size_t)send_to * chunk),
                         .size=chunk, .dtype=dtype, .count=count };
    ret = comm->ops->put(comm->channels[send_to], send_to, &lb, &rb, chunk, stream);
    if (ret != KCCL_SUCCESS) return ret;
    if (comm->ops->stream_sync && !comm->ops->stream_ordered_sync)
        comm->ops->stream_sync(stream);
    ret = comm->ops->signal(comm->channels[send_to], send_to,
                            comm->semaphores[send_to], stream);
    if (ret != KCCL_SUCCESS) return ret;
    comm->recv_counters[recv_from]++;
    ret = comm->ops->wait(comm->channels[recv_from], recv_from,
                          comm->semaphores[rank],
                          comm->recv_counters[recv_from], KCCL_WAIT_TIMEOUT_US, stream);
    if (ret != KCCL_SUCCESS) return ret;
    const void* mine = kptr(comm, comm->own_buf, (size_t)rank * chunk);
    if (recvbuf != mine) {
        if ((comm->device_type == KCCL_DEVICE_GPU && comm->ops->mem_copy) ||
            no_host_touch(comm))
            return comm->ops->mem_copy(recvbuf, mine, chunk);
        memmove(recvbuf, mine, chunk);
    }
    if (op == KCCL_REDUCE_AVG) avg_scale(comm, recvbuf, count, dtype, nranks);
    return KCCL_SUCCESS;
}

/* ─────────────────────────────────────────────────────────────────────────
 * kccl_broadcast  (binary-tree from root, or plugin broadcast primitive)
 * ───────────────────────────────────────────────────────────────────────── */
kccl_result_t kccl_broadcast(
    void* buf, size_t count, kccl_dtype_t dtype,
    int root, kccl_comm_t comm_h, kccl_stream_t stream)
{
    kccl_comm_impl_t* comm = C(comm_h);
    if (!comm || !buf) return KCCL_ERR_INVALID_ARGUMENT;

    const int    rank   = comm->rank;
    const int    nranks = comm->nranks;
    const size_t sz     = count * kccl_dtype_size(dtype);
    kccl_result_t ret   = KCCL_SUCCESS;

    if (nranks == 1 || sz == 0) return KCCL_SUCCESS;
    if (root < 0 || root >= nranks) return KCCL_ERR_INVALID_ARGUMENT;
    if (misaligned(comm, sz)) return KCCL_ERR_NOT_SUPPORTED;

    /* Entry barrier: root's PUT lands in a peer's receive buffer, so it must
     * not start until every rank has finished preparing that buffer and has
     * left whatever collective ran before (same reason as kccl_allgather). */
    ret = comm_barrier(comm, stream);
    if (ret != KCCL_SUCCESS) return ret;

    /* The plugin's broadcast hook is a single-transfer primitive; the
     * fan-out is orchestrated here from put / signal / wait.
     *
     * Root PUTs into every peer's registered receive buffer and signals.
     * A non-root waits for the credit and, if `buf` is not that buffer,
     * copies the data out of it.  That copy requires this rank to have
     * registered its own buffer (kccl_comm_exchange_peer_info, or
     * kccl_comm_register_peer_buf with its own rank); a non-root that has
     * not must pass the registered buffer itself as `buf`. */
    if (rank == root) {
        for (int dst = 0; dst < nranks; dst++) {
            if (dst == rank) continue;
            if (!comm->peer_bufs[dst] || comm->peer_buf_sizes[dst] < sz) {
                fprintf(stderr, "[KCCL] broadcast: peer %d has no registered "
                                "receive buffer of %zu bytes\n", dst, sz);
                return KCCL_ERR_INVALID_ARGUMENT;
            }
            kccl_buffer_t lb = { .ptr=buf, .size=sz, .dtype=dtype, .count=count };
            kccl_buffer_t rb = { .ptr=comm->peer_bufs[dst], .size=sz,
                                 .dtype=dtype, .count=count };
            ret = comm->ops->put(comm->channels[dst], dst, &lb, &rb, sz, stream);
            if (ret != KCCL_SUCCESS) return ret;
            if (comm->ops->stream_sync && !comm->ops->stream_ordered_sync)
                comm->ops->stream_sync(stream);
            ret = comm->ops->signal(comm->channels[dst], dst,
                                    comm->semaphores[dst], stream);
            if (ret != KCCL_SUCCESS) return ret;
        }
    } else {
        comm->recv_counters[root]++;
        ret = comm->ops->wait(comm->channels[root], root,
                              comm->semaphores[rank],
                              comm->recv_counters[root], KCCL_WAIT_TIMEOUT_US, stream);
        if (ret != KCCL_SUCCESS) return ret;
        if (comm->own_buf && buf != comm->own_buf) {
            if ((comm->device_type == KCCL_DEVICE_GPU && comm->ops->mem_copy) ||
                no_host_touch(comm))
                ret = comm->ops->mem_copy(buf, comm->own_buf, sz);
            else
                memcpy(buf, comm->own_buf, sz);
        }
    }
    return ret;
}

/* ─────────────────────────────────────────────────────────────────────────
 * kccl_reduce  (collect to root)
 * ───────────────────────────────────────────────────────────────────────── */
kccl_result_t kccl_reduce(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    int root, kccl_comm_t comm_h, kccl_stream_t stream)
{
    kccl_comm_impl_t* comm = C(comm_h);
    const int    rank   = comm->rank;
    const int    nranks = comm->nranks;
    const size_t sz     = count * kccl_dtype_size(dtype);
    kccl_result_t ret   = check_avg(comm, op);
    if (ret != KCCL_SUCCESS) return ret;

    /* Root stages and accumulates on the host (host_copy, host_reduce). */
    if (no_host_touch(comm)) return KCCL_ERR_NOT_SUPPORTED;

    if (nranks == 1) {
        if (sendbuf != recvbuf) memcpy(recvbuf, sendbuf, sz);
        return KCCL_SUCCESS;
    }

    ret = check_reduce_args(comm, dtype, op);
    if (ret != KCCL_SUCCESS) return ret;

    if (rank == root) {
        /* Every non-root PUTs into root's recvbuf, so root grants one peer
         * at a time and accumulates into scratch_ptr before the next. */
        const uintptr_t s = (uintptr_t)sendbuf, r = (uintptr_t)recvbuf;
        const int first = root == 0 ? 1 : 0;
        const int last  = root == nranks - 1 ? nranks - 2 : nranks - 1;
        /* Without overlap, the first put can land while sendbuf is copied. */
        const int early = s < r ? r - s >= sz : s - r >= sz;
        /* MIN/MAX keep the left operand on NaN, so only these may swap. */
        const int swap = op == KCCL_REDUCE_SUM || op == KCCL_REDUCE_PROD ||
                         op == KCCL_REDUCE_AVG;

        if (early) {
            ret = comm->ops->signal(comm->channels[first], first,
                                    comm->semaphores[first], stream);
            if (ret != KCCL_SUCCESS) return ret;
        }
        host_copy(comm, comm->scratch_ptr, sendbuf, sz);

        for (int src = 0; src < nranks; src++) {
            if (src == root) continue;
            if (!(early && src == first)) {
                ret = comm->ops->signal(comm->channels[src], src,
                                        comm->semaphores[src], stream);
                if (ret != KCCL_SUCCESS) return ret;
            }
            comm->recv_counters[src]++;
            ret = comm->ops->wait(comm->channels[src], src,
                                  comm->semaphores[rank],
                                  comm->recv_counters[src], KCCL_WAIT_TIMEOUT_US, stream);
            if (ret != KCCL_SUCCESS) return ret;
            if (src == last && swap) {
                host_reduce(comm, recvbuf, comm->scratch_ptr, count, dtype, op);
            } else {
                host_reduce(comm, comm->scratch_ptr, recvbuf, count, dtype, op);
                if (src == last) host_copy(comm, recvbuf, comm->scratch_ptr, sz);
            }
        }
        if (op == KCCL_REDUCE_AVG) avg_scale(comm, recvbuf, count, dtype, nranks);
    } else {
        if (!comm->peer_bufs[root]) {
            fprintf(stderr, "[KCCL] reduce: peer_bufs[root=%d] not set.\n", root);
            return KCCL_ERR_INVALID_ARGUMENT;
        }
        comm->recv_counters[root]++;
        ret = comm->ops->wait(comm->channels[root], root,
                              comm->semaphores[rank],
                              comm->recv_counters[root], KCCL_WAIT_TIMEOUT_US, stream);
        if (ret != KCCL_SUCCESS) return ret;
        kccl_buffer_t lb = { .ptr=(void*)sendbuf, .size=sz,
                             .dtype=dtype, .count=count };
        kccl_buffer_t rb = { .ptr=comm->peer_bufs[root], .size=sz,
                             .dtype=dtype, .count=count };
        ret = comm->ops->put(comm->channels[root], root, &lb, &rb, sz, stream);
        if (ret != KCCL_SUCCESS) return ret;
        ret = comm->ops->signal(comm->channels[root], root,
                                comm->semaphores[root], stream);
    }
    return ret;
}

/* ─────────────────────────────────────────────────────────────────────────
 * kccl_alltoall  (pairwise exchange)
 * ───────────────────────────────────────────────────────────────────────── */
/* Chunks of at least this many bytes go to one peer per step on three or
 * more ranks, where signals are posted.  KCCL_ALLTOALL_PAIRWISE_MIN
 * overrides it; 0 never paces. */
#define KCCL_ALLTOALL_PAIRWISE_DEFAULT (1u << 20)

static size_t alltoall_pairwise_min(void)
{
    static long long cached = -2;
    long long v = env_override("KCCL_ALLTOALL_PAIRWISE_MIN", &cached);
    return v >= 0 ? (size_t)v : (size_t)KCCL_ALLTOALL_PAIRWISE_DEFAULT;
}

/* On the calling thread: host threads here slow the caller's next write of
 * sendbuf by more than they save. */
static kccl_result_t own_copy(kccl_comm_impl_t* comm, void* dst, const void* src,
                              size_t bytes)
{
    if ((comm->device_type == KCCL_DEVICE_GPU && comm->ops->mem_copy) ||
        no_host_touch(comm))
        return comm->ops->mem_copy(dst, src, bytes);
    memmove(dst, src, bytes);
    return KCCL_SUCCESS;
}

kccl_result_t kccl_alltoall(
    const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype,
    kccl_comm_t comm_h, kccl_stream_t stream)
{
    kccl_comm_impl_t* comm = C(comm_h);
    const int    rank   = comm->rank;
    const int    nranks = comm->nranks;
    const size_t esize  = kccl_dtype_size(dtype);
    kccl_result_t ret   = KCCL_SUCCESS;

    if (count == 0) return KCCL_SUCCESS;
    if (esize == 0 || count > SIZE_MAX / esize / (size_t)nranks)
        return KCCL_ERR_INVALID_ARGUMENT;
    const size_t chunk = count * esize;
    if (misaligned(comm, chunk)) return KCCL_ERR_NOT_SUPPORTED;

    char*       own_dst = (char*)kptr(comm, recvbuf, (size_t)rank * chunk);
    const char* own_src = (const char*)kptr(comm, sendbuf, (size_t)rank * chunk);
    if (nranks == 1) return own_copy(comm, own_dst, own_src, chunk);
    /* Moving peers' blocks out of the window is host-side only. */
    char* const win = comm->own_buf;
    if (comm->device_mem && win && (char*)recvbuf != win)
        return KCCL_ERR_NOT_SUPPORTED;

    /* Ranks that know every window size reject together, before any peer
     * is signalled.  A rank that did not register its own window cannot
     * check it and is left to time out if its peers reject. */
    const size_t need = (size_t)nranks * chunk;
    for (int p = 0; p < nranks; p++) {
        if (p == rank && !comm->own_buf) continue;
        const size_t have = p == rank ? comm->own_buf_size
                          : comm->peer_bufs[p] ? comm->peer_buf_sizes[p] : 0;
        if (have < need) {
            fprintf(stderr, "[KCCL] alltoall: rank %d registered %zu bytes; every "
                            "rank's receive buffer must hold nranks * count elements "
                            "(%zu bytes)\n", p, have, need);
            return KCCL_ERR_INVALID_ARGUMENT;
        }
    }

    /* Entry barrier: every PUT lands in a peer's receive buffer, which the
     * peer may still be reading from its previous collective. */
    ret = comm_barrier(comm, stream);
    if (ret != KCCL_SUCCESS) return ret;

    /* Post the puts and their signals, copy the own block while they are in
     * flight, then flush.  Without posted signals, signal() may wait for
     * the puts before the copy starts.  Pairwise steps keep a port from
     * receiving from several senders at once. */
    const int    posted = !comm->device_mem && comm->has_posted;
    const size_t pw_min = alltoall_pairwise_min();
    const int pairwise  = posted && nranks > 2 && pw_min > 0 && chunk >= pw_min;
    int issued = 0, waited = 0;
    for (int step = 1; step < nranks; step++) {
        int peer = (rank + step) % nranks;
        /* PUT sendbuf[peer] → peer.recvbuf[rank] */
        kccl_buffer_t lb = { .ptr=kptr(comm, sendbuf, (size_t)peer * chunk),
                             .size=chunk, .dtype=dtype, .count=count };
        kccl_buffer_t rb = { .ptr=kptr(comm, comm->peer_bufs[peer], (size_t)rank * chunk),
                             .size=chunk, .dtype=dtype, .count=count };
        issued = step;
        ret = comm->ops->put(comm->channels[peer], peer, &lb, &rb, chunk, stream);
        if (ret != KCCL_SUCCESS) goto flush;
        ret = posted ? comm->ext->signal_post(comm->channels[peer], peer,
                                              comm->semaphores[peer], stream)
                     : comm->ops->signal(comm->channels[peer], peer,
                                         comm->semaphores[peer], stream);
        if (ret != KCCL_SUCCESS) goto flush;
        if (step == 1) {
            ret = own_copy(comm, own_dst, own_src, chunk);
            if (ret != KCCL_SUCCESS) goto flush;
        }
        if (pairwise) {
            int src = (rank - step + nranks) % nranks;
            comm->recv_counters[src]++;
            waited = step;
            ret = comm->ops->wait(comm->channels[src], src, comm->semaphores[rank],
                                  comm->recv_counters[src], KCCL_WAIT_TIMEOUT_US, stream);
            if (ret != KCCL_SUCCESS) goto flush;
        }
    }

flush:
    /* Nothing may still read sendbuf after we return. */
    for (int step = 1; posted && step <= issued; step++) {
        int peer = (rank + step) % nranks;
        kccl_result_t fr = comm->ext->flush(comm->channels[peer], peer);
        if (ret == KCCL_SUCCESS) ret = fr;
    }
    if (ret != KCCL_SUCCESS) return ret;

    /* Wait for the peers not waited on above.  A pairwise pass waits on
     * every peer, so waited is then nranks - 1 and this loop is empty. */
    for (int step = waited + 1; step < nranks; step++) {
        int peer = (rank + step) % nranks;
        comm->recv_counters[peer]++;
        ret = comm->ops->wait(comm->channels[peer], peer,
                              comm->semaphores[rank],
                              comm->recv_counters[peer], KCCL_WAIT_TIMEOUT_US, stream);
        if (ret != KCCL_SUCCESS) return ret;
    }

    /* Peers' blocks land in our window; move them to a separate recvbuf. */
    if (win && (char*)recvbuf != win) {
        memcpy(recvbuf, win, (size_t)rank * chunk);
        memcpy(own_dst + chunk, win + (size_t)(rank + 1) * chunk,
               (size_t)(nranks - 1 - rank) * chunk);
    }
    return KCCL_SUCCESS;
}

/* ─────────────────────────────────────────────────────────────────────────
 * kccl_barrier  (recursive doubling)
 * ───────────────────────────────────────────────────────────────────────── */
kccl_result_t kccl_barrier(kccl_comm_t comm_h, kccl_stream_t stream)
{
    kccl_comm_impl_t* comm = C(comm_h);
    if (comm->nranks == 1) return KCCL_SUCCESS;

    /* Signal + wait only — no data PUT so that peer_bufs (user data
     * buffers) are never corrupted by barrier traffic. */
    return comm_barrier(comm, stream);
}
