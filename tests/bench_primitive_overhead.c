/**
 * KCCL - bench_primitive_overhead.c
 *
 * Measures the dispatch overhead of the kccl_plugin_ops_t function-pointer
 * table (CPU reference plugin) relative to the equivalent direct/inline
 * implementation, to quantify the plugin abstraction overhead
 * (direct call vs. KCCL function-pointer dispatch).
 *
 * Rows produced (all on the CPU plugin, single node):
 *   memcpy 1 KB / 1 MB / 128 MB   direct memcpy()      vs. ops->put()
 *   atomic_fetch_add               direct atomic op     vs. ops->signal()
 *   Spin-poll wait                 direct atomic_load    vs. ops->wait()
 *   PingPong RTT (CPU shm)         direct atomics, 2 threads vs. ops->signal()/ops->wait()
 *
 * Each row is measured NTRIALS times, ALTERNATING which side (Direct vs.
 * KCCL) runs first on each trial. On very short operations, whichever
 * side runs second in a trial tends to benefit from a warmer cache/branch
 * predictor and any CPU frequency ramp-up that happened during the first
 * side's loop -- always running Direct first would systematically bias
 * the comparison in KCCL's favor. Alternating the order cancels that out;
 * the median is then taken per side across trials.
 *
 * Usage:
 *   bench_primitive_overhead [iters_small] [iters_pingpong] [core_a] [core_b]
 *   core_a/core_b pin the two PingPong RTT threads (default 0,1) -- pick
 *   two IDs that are distinct physical cores per `lscpu -e` if 0/1 happen
 *   to be SMT siblings of the same core on a given machine.
 *
 * Output: human-readable table on stdout, plus "CSV: ..." lines that a
 * wrapper script can grep into a CSV file.
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <sched.h>
#include <pthread.h>
#include <stdatomic.h>

#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

/* ─────────────────────────────────────────────────────────────────────────
 * Timing helper
 * ───────────────────────────────────────────────────────────────────────── */
static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* Cores used to pin the two PingPong RTT threads. Override via CLI if 0/1
 * turn out to be SMT siblings of the same physical core on a given
 * machine (check `lscpu -e` -- CORE column should differ for these two). */
static int g_core_a = 0;
static int g_core_b = 1;

/* Forces the compiler to treat memory as having been touched, so a loop
 * whose buffer is never read back (e.g. memcpy into a buffer that is only
 * freed afterward) cannot be dead-code-eliminated. Without this, -O2
 * legally deletes the entire "Direct" memcpy loop (nothing observes its
 * result), while the "KCCL" loop survives only because it goes through
 * an opaque function pointer -- silently reporting Direct as ~0 ns. */
#define DO_NOT_OPTIMIZE() __asm__ __volatile__("" ::: "memory")

static void pin_to_core(int core) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    /* Best-effort: ignore failure (e.g., fewer cores, no permission). */
    sched_setaffinity(0, sizeof(set), &set);
}

typedef struct {
    const char* label;
    double      direct_ns;
    double      haccl_ns;
} result_row_t;

static void print_row(const result_row_t* r) {
    double overhead_pct = 100.0 * (r->haccl_ns - r->direct_ns) / r->direct_ns;
    printf("  %-24s  %10.1f  %10.1f   %+6.2f%%\n",
           r->label, r->direct_ns, r->haccl_ns, overhead_pct);
    printf("CSV: %s,%.2f,%.2f,%.4f\n", r->label, r->direct_ns, r->haccl_ns,
           overhead_pct);
}

/* Reading a value through a volatile round-trip forces the compiler to
 * treat it as a genuine runtime value, not a compile-time constant --
 * this matters because measure_memcpy_direct() below is always called
 * with a literal size (1024, 1024*1024, 128*1024*1024). Without this,
 * the compiler can inline+specialize the 1KB case into a handful of
 * vector move instructions (GCC's constant-size memcpy builtin), which
 * ops->put() can never receive since cpu_put() lives in a separate
 * shared library (kccl_plugin_cpu.so) and is only ever reached through
 * an opaque function pointer -- an apples-to-oranges comparison that
 * would make "KCCL" look impossibly faster than raw memcpy(). */
static inline size_t rt_size(size_t v) { volatile size_t x = v; return x; }

/* ─────────────────────────────────────────────────────────────────────────
 * memcpy 1KB / 1MB / 128MB  —  direct memcpy() vs. ops->put()
 * ───────────────────────────────────────────────────────────────────────── */
__attribute__((noinline))
static double measure_memcpy_direct(size_t nbytes, int iters, int warmup) {
    nbytes = rt_size(nbytes);
    char* src = malloc(nbytes);
    char* dst = malloc(nbytes);
    memset(src, 0xAB, nbytes);
    memset(dst, 0x00, nbytes);

    for (int i = 0; i < warmup; i++) { memcpy(dst, src, nbytes); DO_NOT_OPTIMIZE(); }
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++) { memcpy(dst, src, nbytes); DO_NOT_OPTIMIZE(); }
    double ns = (double)(now_ns() - t0) / iters;

    free(src); free(dst);
    return ns;
}

__attribute__((noinline))
static double measure_memcpy_haccl(kccl_plugin_ops_t* ops, kccl_channel_t ch,
                                    kccl_stream_t st, size_t nbytes,
                                    int iters, int warmup) {
    nbytes = rt_size(nbytes);
    char* src = malloc(nbytes);
    char* dst = malloc(nbytes);
    memset(src, 0xAB, nbytes);
    memset(dst, 0x00, nbytes);

    /* cpu_put() internally calls memcpy() */
    kccl_buffer_t lb = { .ptr = src, .size = nbytes,
                          .dtype = KCCL_DTYPE_INT8, .count = nbytes };
    kccl_buffer_t rb = { .ptr = dst, .size = nbytes,
                          .dtype = KCCL_DTYPE_INT8, .count = nbytes };
    for (int i = 0; i < warmup; i++) { ops->put(ch, 0, &lb, &rb, nbytes, st); DO_NOT_OPTIMIZE(); }
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++) { ops->put(ch, 0, &lb, &rb, nbytes, st); DO_NOT_OPTIMIZE(); }
    double ns = (double)(now_ns() - t0) / iters;

    free(src); free(dst);
    return ns;
}

static result_row_t trial_memcpy(kccl_plugin_ops_t* ops, kccl_channel_t ch,
                                  kccl_stream_t st, size_t nbytes,
                                  int iters, int warmup, int haccl_first)
{
    double direct_ns, haccl_ns;
    if (haccl_first) {
        haccl_ns  = measure_memcpy_haccl(ops, ch, st, nbytes, iters, warmup);
        direct_ns = measure_memcpy_direct(nbytes, iters, warmup);
    } else {
        direct_ns = measure_memcpy_direct(nbytes, iters, warmup);
        haccl_ns  = measure_memcpy_haccl(ops, ch, st, nbytes, iters, warmup);
    }
    result_row_t r = { NULL, direct_ns, haccl_ns };
    return r;
}

/* ─────────────────────────────────────────────────────────────────────────
 * atomic_fetch_add  —  direct atomic_fetch_add_explicit() vs. ops->signal()
 * ───────────────────────────────────────────────────────────────────────── */
static double measure_atomic_direct(int iters, int warmup) {
    atomic_uint_fast64_t counter;
    atomic_init(&counter, 0);
    for (int i = 0; i < warmup; i++)
        { atomic_fetch_add_explicit(&counter, 1, memory_order_release); DO_NOT_OPTIMIZE(); }
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++)
        { atomic_fetch_add_explicit(&counter, 1, memory_order_release); DO_NOT_OPTIMIZE(); }
    return (double)(now_ns() - t0) / iters;
}

static double measure_atomic_haccl(kccl_plugin_ops_t* ops, kccl_channel_t ch,
                                    kccl_stream_t st, int iters, int warmup) {
    kccl_semaphore_t sem;
    ops->sem_create(&sem, NULL);
    for (int i = 0; i < warmup; i++) { ops->signal(ch, 0, sem, st); DO_NOT_OPTIMIZE(); }
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++) { ops->signal(ch, 0, sem, st); DO_NOT_OPTIMIZE(); }
    double ns = (double)(now_ns() - t0) / iters;
    ops->sem_destroy(sem);
    return ns;
}

static result_row_t trial_atomic(kccl_plugin_ops_t* ops, kccl_channel_t ch,
                                  kccl_stream_t st, int iters, int warmup,
                                  int haccl_first)
{
    double direct_ns, haccl_ns;
    if (haccl_first) {
        haccl_ns  = measure_atomic_haccl(ops, ch, st, iters, warmup);
        direct_ns = measure_atomic_direct(iters, warmup);
    } else {
        direct_ns = measure_atomic_direct(iters, warmup);
        haccl_ns  = measure_atomic_haccl(ops, ch, st, iters, warmup);
    }
    result_row_t r = { NULL, direct_ns, haccl_ns };
    return r;
}

/* ─────────────────────────────────────────────────────────────────────────
 * Spin-poll wait  —  direct atomic_load_explicit() vs. ops->wait()
 * (semaphore is pre-satisfied so both paths take exactly one poll)
 * ───────────────────────────────────────────────────────────────────────── */
static double measure_spinwait_direct(int iters, int warmup) {
    atomic_uint_fast64_t v;
    atomic_init(&v, 1);
    volatile uint64_t sink = 0;
    struct timespec start;

    /* Inline exactly what cpu_wait() does (clock_gettime() once for
     * timeout tracking, then one atomic_load poll that already succeeds),
     * so the comparison isolates pure dispatch overhead instead of
     * comparing against a bare atomic_load that omits the timeout
     * feature ops->wait() provides. */
    for (int i = 0; i < warmup; i++) {
        clock_gettime(CLOCK_MONOTONIC, &start);
        sink += atomic_load_explicit(&v, memory_order_acquire);
    }
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++) {
        clock_gettime(CLOCK_MONOTONIC, &start);
        sink += atomic_load_explicit(&v, memory_order_acquire);
    }
    double ns = (double)(now_ns() - t0) / iters;
    (void)sink;
    return ns;
}

static double measure_spinwait_haccl(kccl_plugin_ops_t* ops, kccl_channel_t ch,
                                      kccl_stream_t st, int iters, int warmup) {
    kccl_semaphore_t sem;
    ops->sem_create(&sem, NULL);
    ops->signal(ch, 0, sem, st);   /* counter = 1, so wait(expected=1) never spins */
    for (int i = 0; i < warmup; i++)
        { ops->wait(ch, 0, sem, 1, 1000000 /* 1s, unused fast path */, st); DO_NOT_OPTIMIZE(); }
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++)
        { ops->wait(ch, 0, sem, 1, 1000000, st); DO_NOT_OPTIMIZE(); }
    double ns = (double)(now_ns() - t0) / iters;
    ops->sem_destroy(sem);
    return ns;
}

static result_row_t trial_spinwait(kccl_plugin_ops_t* ops, kccl_channel_t ch,
                                    kccl_stream_t st, int iters, int warmup,
                                    int haccl_first)
{
    double direct_ns, haccl_ns;
    if (haccl_first) {
        haccl_ns  = measure_spinwait_haccl(ops, ch, st, iters, warmup);
        direct_ns = measure_spinwait_direct(iters, warmup);
    } else {
        direct_ns = measure_spinwait_direct(iters, warmup);
        haccl_ns  = measure_spinwait_haccl(ops, ch, st, iters, warmup);
    }
    result_row_t r = { NULL, direct_ns, haccl_ns };
    return r;
}

/* ─────────────────────────────────────────────────────────────────────────
 * PingPong RTT (CPU shm)  —  two pthread "ranks", one signal+wait exchange
 * each way per iteration.  Measures the full round trip on the initiator.
 * ───────────────────────────────────────────────────────────────────────── */

/* ---- Direct variant: raw atomics, no plugin indirection ----
 * sem_ping/sem_pong are each pinned to their own 64-byte cache line.
 * Without this, the two counters sit 8 bytes apart in the same line and
 * every cross-thread write to one falsely invalidates the other, making
 * this "Direct" reference artificially slower than a competently written
 * direct implementation (and slower than ops->sem_create(), which heap-
 * allocates each semaphore separately) -- that would bias the comparison,
 * not measure dispatch overhead. */
typedef struct {
    _Alignas(64) atomic_uint_fast64_t sem_ping;
    _Alignas(64) atomic_uint_fast64_t sem_pong;
    pthread_barrier_t    bar;
    int                  warmup;
    int                  iters;
} pp_direct_shared_t;

typedef struct {
    pp_direct_shared_t* sh;
    int    is_a;
    double elapsed_ns;
} pp_direct_ctx_t;

static void direct_wait(atomic_uint_fast64_t* sem, uint64_t expected) {
    for (;;) {
        if (atomic_load_explicit(sem, memory_order_acquire) >= expected) return;
        sched_yield();
    }
}
static void direct_signal(atomic_uint_fast64_t* sem) {
    atomic_fetch_add_explicit(sem, 1, memory_order_release);
}

static void* pp_direct_thread(void* arg) {
    pp_direct_ctx_t* c = (pp_direct_ctx_t*)arg;
    pp_direct_shared_t* sh = c->sh;
    pin_to_core(c->is_a ? g_core_a : g_core_b);
    pthread_barrier_wait(&sh->bar);

    uint64_t exp = 0;
    if (c->is_a) {
        for (int i = 0; i < sh->warmup; i++) {
            direct_signal(&sh->sem_ping);
            exp++;
            direct_wait(&sh->sem_pong, exp);
        }
        pthread_barrier_wait(&sh->bar);
        uint64_t t0 = now_ns();
        for (int i = 0; i < sh->iters; i++) {
            direct_signal(&sh->sem_ping);
            exp++;
            direct_wait(&sh->sem_pong, exp);
        }
        c->elapsed_ns = (double)(now_ns() - t0);
    } else {
        for (int i = 0; i < sh->warmup; i++) {
            exp++;
            direct_wait(&sh->sem_ping, exp);
            direct_signal(&sh->sem_pong);
        }
        pthread_barrier_wait(&sh->bar);
        for (int i = 0; i < sh->iters; i++) {
            exp++;
            direct_wait(&sh->sem_ping, exp);
            direct_signal(&sh->sem_pong);
        }
    }
    return NULL;
}

static double measure_pingpong_direct(int iters, int warmup) {
    pp_direct_shared_t dsh;
    atomic_init(&dsh.sem_ping, 0);
    atomic_init(&dsh.sem_pong, 0);
    pthread_barrier_init(&dsh.bar, NULL, 2);
    dsh.warmup = warmup; dsh.iters = iters;

    pp_direct_ctx_t da = { .sh = &dsh, .is_a = 1, .elapsed_ns = 0 };
    pp_direct_ctx_t db = { .sh = &dsh, .is_a = 0, .elapsed_ns = 0 };
    pthread_t ta, tb;
    pthread_create(&tb, NULL, pp_direct_thread, &db);
    pthread_create(&ta, NULL, pp_direct_thread, &da);
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    pthread_barrier_destroy(&dsh.bar);
    return da.elapsed_ns / iters;
}

/* ---- KCCL variant: through kccl_plugin_ops_t function pointers ---- */
typedef struct {
    kccl_plugin_ops_t* ops;
    kccl_channel_t     ch;
    kccl_stream_t      st;
    kccl_semaphore_t   sem_ping;
    kccl_semaphore_t   sem_pong;
    pthread_barrier_t  bar;
    int                warmup;
    int                iters;
} pp_haccl_shared_t;

typedef struct {
    pp_haccl_shared_t* sh;
    int    is_a;
    double elapsed_ns;
} pp_haccl_ctx_t;

static void* pp_haccl_thread(void* arg) {
    pp_haccl_ctx_t* c = (pp_haccl_ctx_t*)arg;
    pp_haccl_shared_t* sh = c->sh;
    pin_to_core(c->is_a ? g_core_a : g_core_b);
    pthread_barrier_wait(&sh->bar);

    uint64_t exp = 0;
    if (c->is_a) {
        for (int i = 0; i < sh->warmup; i++) {
            sh->ops->signal(sh->ch, 1, sh->sem_ping, sh->st);
            exp++;
            sh->ops->wait(sh->ch, 1, sh->sem_pong, exp, 1000000, sh->st);
        }
        pthread_barrier_wait(&sh->bar);
        uint64_t t0 = now_ns();
        for (int i = 0; i < sh->iters; i++) {
            sh->ops->signal(sh->ch, 1, sh->sem_ping, sh->st);
            exp++;
            sh->ops->wait(sh->ch, 1, sh->sem_pong, exp, 1000000, sh->st);
        }
        c->elapsed_ns = (double)(now_ns() - t0);
    } else {
        for (int i = 0; i < sh->warmup; i++) {
            exp++;
            sh->ops->wait(sh->ch, 0, sh->sem_ping, exp, 1000000, sh->st);
            sh->ops->signal(sh->ch, 0, sh->sem_pong, sh->st);
        }
        pthread_barrier_wait(&sh->bar);
        for (int i = 0; i < sh->iters; i++) {
            exp++;
            sh->ops->wait(sh->ch, 0, sh->sem_ping, exp, 1000000, sh->st);
            sh->ops->signal(sh->ch, 0, sh->sem_pong, sh->st);
        }
    }
    return NULL;
}

static double measure_pingpong_haccl(kccl_plugin_ops_t* ops, kccl_channel_t ch,
                                      kccl_stream_t st, int iters, int warmup) {
    pp_haccl_shared_t hsh;
    hsh.ops = ops; hsh.ch = ch; hsh.st = st;
    ops->sem_create(&hsh.sem_ping, NULL);
    ops->sem_create(&hsh.sem_pong, NULL);
    pthread_barrier_init(&hsh.bar, NULL, 2);
    hsh.warmup = warmup; hsh.iters = iters;

    pp_haccl_ctx_t ha = { .sh = &hsh, .is_a = 1, .elapsed_ns = 0 };
    pp_haccl_ctx_t hb = { .sh = &hsh, .is_a = 0, .elapsed_ns = 0 };
    pthread_t ta, tb;
    pthread_create(&tb, NULL, pp_haccl_thread, &hb);
    pthread_create(&ta, NULL, pp_haccl_thread, &ha);
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    pthread_barrier_destroy(&hsh.bar);
    ops->sem_destroy(hsh.sem_ping);
    ops->sem_destroy(hsh.sem_pong);
    return ha.elapsed_ns / iters;
}

static result_row_t trial_pingpong(kccl_plugin_ops_t* ops, kccl_channel_t ch,
                                    kccl_stream_t st, int iters, int warmup,
                                    int haccl_first)
{
    double direct_ns, haccl_ns;
    if (haccl_first) {
        haccl_ns  = measure_pingpong_haccl(ops, ch, st, iters, warmup);
        direct_ns = measure_pingpong_direct(iters, warmup);
    } else {
        direct_ns = measure_pingpong_direct(iters, warmup);
        haccl_ns  = measure_pingpong_haccl(ops, ch, st, iters, warmup);
    }
    result_row_t r = { NULL, direct_ns, haccl_ns };
    return r;
}

/* ─────────────────────────────────────────────────────────────────────────
 * Repeat each measurement NTRIALS times, alternating which side runs
 * first each trial (see file header), and report the per-side median.
 * ───────────────────────────────────────────────────────────────────────── */
#define NTRIALS 5

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}

static result_row_t reduce_median(result_row_t* trials, int n, const char* label) {
    double d[NTRIALS], h[NTRIALS];
    for (int i = 0; i < n; i++) { d[i] = trials[i].direct_ns; h[i] = trials[i].haccl_ns; }
    qsort(d, n, sizeof(double), cmp_double);
    qsort(h, n, sizeof(double), cmp_double);
    result_row_t r = { label, d[n / 2], h[n / 2] };
    return r;
}

/* `call` must reference `haccl_first`, e.g.:
 *   RUN_MEDIAN(r, "x", trial_foo(ops, ch, st, iters, warmup, haccl_first));
 * trial index parity flips which side is measured first each trial. */
#define RUN_MEDIAN(dest, label, call)                                     \
    do {                                                                  \
        result_row_t _trials[NTRIALS];                                    \
        for (int _t = 0; _t < NTRIALS; _t++) {                            \
            int haccl_first = (_t % 2);                                   \
            _trials[_t] = (call);                                         \
        }                                                                 \
        (dest) = reduce_median(_trials, NTRIALS, (label));                 \
    } while (0)

/* ─────────────────────────────────────────────────────────────────────────
 * main
 * ───────────────────────────────────────────────────────────────────────── */
int main(int argc, char** argv)
{
    int iters_small = (argc > 1) ? atoi(argv[1]) : 500000;   /* memcpy/atomic/wait */
    int iters_pp     = (argc > 2) ? atoi(argv[2]) : 200000;  /* pingpong RTT */
    if (argc > 3) g_core_a = atoi(argv[3]);
    if (argc > 4) g_core_b = atoi(argv[4]);
    /* put must copy on one thread, like the memcpy it is compared with. */
    setenv("KCCL_HOST_THREADS", "1", 1);

    printf("\n=== KCCL Primitive Dispatch Overhead Benchmark (CPU Plugin) ===\n\n");
    printf("  iters_small=%d  iters_pingpong=%d  pingpong_cores=%d,%d\n\n",
           iters_small, iters_pp, g_core_a, g_core_b);
    printf("  (verify %d,%d are distinct physical cores with: lscpu -e)\n\n",
           g_core_a, g_core_b);

    kccl_plugin_ops_t* ops = kccl_plugin_register();
    kccl_config_t cfg = {
        .device_type         = KCCL_DEVICE_CPU,
        .device_id           = 0,
        .preferred_transport = KCCL_TRANSPORT_INTRA_NODE,
    };
    ops->init(&cfg);

    kccl_channel_t ch;
    ops->channel_create(&ch, NULL, 0, KCCL_TRANSPORT_INTRA_NODE);
    kccl_stream_t st = (kccl_stream_t)calloc(1, 8);

    printf("  %-24s  %10s  %10s   %s   (median of %d trials, order alternated)\n",
           "Operation", "Direct(ns)", "KCCL(ns)", "Overhead", NTRIALS);
    printf("  %s\n",
           "──────────────────────────────────────────────────────────────");

    result_row_t r;
    RUN_MEDIAN(r, "memcpy 1KB",
        trial_memcpy(ops, ch, st, 1024, iters_small, 200, haccl_first));
    print_row(&r);
    RUN_MEDIAN(r, "memcpy 1MB",
        trial_memcpy(ops, ch, st, 1024*1024, iters_small/50, 50, haccl_first));
    print_row(&r);
    RUN_MEDIAN(r, "memcpy 128MB",
        trial_memcpy(ops, ch, st, 128*1024*1024, 50, 5, haccl_first));
    print_row(&r);
    RUN_MEDIAN(r, "atomic_fetch_add",
        trial_atomic(ops, ch, st, iters_small, 1000, haccl_first));
    print_row(&r);
    RUN_MEDIAN(r, "Spin-poll wait",
        trial_spinwait(ops, ch, st, iters_small, 1000, haccl_first));
    print_row(&r);
    RUN_MEDIAN(r, "PingPong RTT (CPU shm)",
        trial_pingpong(ops, ch, st, iters_pp, 2000, haccl_first));
    print_row(&r);

    free(st);
    ops->channel_destroy(ch);
    ops->finalize();

    printf("\n  Note: 'Overhead' = (KCCL - Direct) / Direct * 100%%.\n");
    printf("  The CSV: lines above can be collected into a CSV file by a wrapper script.\n\n");
    return 0;
}
