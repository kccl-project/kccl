/**
 * bench_cpu_ring_step.c — isolate the CPU ring step's memory behaviour.
 *
 * The CPU-plugin AllReduce bus bandwidth falls off a cliff between 16 MB
 * (8.44 GB/s) and 64 MB (3.95 GB/s).
 * The suspicion is the two-pass structure of a ReduceScatter step:
 *
 *     put:     memcpy work[send_chunk] -> peer's recv[send_chunk]
 *     reduce:  work[recv_chunk] += recv[recv_chunk]
 *
 * The two passes touch *different* chunks, so they cannot be fused; but the
 * bytes a peer just wrote into our recv buffer are read back by us one barrier
 * later.  This host has 256 MiB of L3 in 8 slices of 32 MiB, so a rank's
 * effective LLC is 32 MiB — and the per-step working set (work chunk + recv
 * chunk) is 8 MB at a 16 MB message, 32 MB at 64 MB, 64 MB at 128 MB.  That
 * lines up with where the cliff is.
 *
 * This reproduces the step with plain pthreads, no KCCL, and sweeps the piece
 * size that each step is split into.  If splitting a step into LLC-resident
 * pieces recovers bandwidth here, it is worth doing in kccl_allreduce_ring.
 *
 * Also measures a non-temporal-store variant of the copy: on Zen, a line left
 * dirty in the writer's L3 slice may cost more to pull cross-CCX than a clean
 * line fetched from DRAM, in which case streaming the copy straight out is
 * faster for the reader.
 *
 * Build: gcc -O3 -march=native -pthread -o bench_cpu_ring_step bench_cpu_ring_step.c
 * Run:   ./bench_cpu_ring_step [total_MB] [nranks] [iters]
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <immintrin.h>

static int      g_n, g_iters;
static size_t   g_total, g_chunk;
static float**  g_work;
static float**  g_recv;
static pthread_barrier_t g_bar;
static size_t   g_piece;      /* 0 = whole chunk */
static int      g_nt;         /* 1 = non-temporal store copy */

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* streaming copy: bypass the cache so the line lands clean in DRAM */
static void copy_nt(float* __restrict d, const float* __restrict s, size_t nb)
{
    const size_t n = nb / sizeof(float);
    size_t i = 0;
    if (((uintptr_t)d % 32) == 0) {
        for (; i + 8 <= n; i += 8)
            _mm256_stream_ps(d + i, _mm256_loadu_ps(s + i));
        _mm_sfence();
    }
    if (i < n) memcpy(d + i, s + i, (n - i) * sizeof(float));
}

static void add_f32(float* __restrict d, const float* __restrict s, size_t n)
{
    for (size_t i = 0; i < n; i++) d[i] += s[i];
}

static void* worker(void* arg)
{
    const int rank    = (int)(long)arg;
    const int send_to = (rank + 1) % g_n;

    for (int it = 0; it < g_iters; it++) {
        for (int step = 0; step < g_n - 1; step++) {
            int sc = ((rank - step)     % g_n + g_n) % g_n;
            int rc = ((rank - step - 1) % g_n + g_n) % g_n;
            size_t so = (size_t)sc * g_chunk;
            size_t ro = (size_t)rc * g_chunk;

            size_t piece = g_piece ? g_piece : g_chunk;

            /* Interleaved: move a piece, sync, reduce that piece.  Reducing
             * right after arrival is the whole point — it is the pattern that
             * gives the incoming bytes a chance to still be resident. */
            for (size_t off = 0; off < g_chunk; off += piece) {
                size_t sz = (off + piece <= g_chunk) ? piece : g_chunk - off;

                if (g_nt)
                    copy_nt((float*)((char*)g_recv[send_to] + so + off),
                            (const float*)((char*)g_work[rank] + so + off), sz);
                else
                    memcpy((char*)g_recv[send_to] + so + off,
                           (char*)g_work[rank]    + so + off, sz);

                pthread_barrier_wait(&g_bar);

                add_f32((float*)((char*)g_work[rank] + ro + off),
                        (const float*)((char*)g_recv[rank] + ro + off),
                        sz / sizeof(float));

                pthread_barrier_wait(&g_bar);
            }
        }
    }
    return NULL;
}

int main(int argc, char** argv)
{
    size_t total_mb = argc > 1 ? (size_t)atol(argv[1]) : 64;
    g_n     = argc > 2 ? atoi(argv[2]) : 4;
    g_iters = argc > 3 ? atoi(argv[3]) : 20;

    g_total = total_mb << 20;
    g_chunk = g_total / (size_t)g_n;

    g_work = calloc(g_n, sizeof(float*));
    g_recv = calloc(g_n, sizeof(float*));
    for (int i = 0; i < g_n; i++) {
        if (posix_memalign((void**)&g_work[i], 64, g_total) ||
            posix_memalign((void**)&g_recv[i], 64, g_total)) {
            fprintf(stderr, "alloc failed\n"); return 1;
        }
        memset(g_work[i], 0, g_total);
        memset(g_recv[i], 0, g_total);
    }

    printf("total=%zu MB  nranks=%d  chunk=%zu MB  iters=%d\n",
           total_mb, g_n, g_chunk >> 20, g_iters);
    printf("  per-step working set (work chunk + recv chunk) = %zu MB   [L3 slice = 32 MB]\n\n",
           (g_chunk * 2) >> 20);
    printf("  %-22s %10s  %10s\n", "piece", "time/iter", "busBW");
    printf("  %-22s %10s  %10s\n", "-----", "---------", "-----");

    struct { const char* name; size_t piece; int nt; } cases[] = {
        {"whole chunk (current)",   0,             0},
        {"16 MB",                   16ull << 20,   0},
        {"8 MB",                     8ull << 20,   0},
        {"4 MB",                     4ull << 20,   0},
        {"2 MB",                     2ull << 20,   0},
        {"1 MB",                     1ull << 20,   0},
        {"512 KB",                 512ull << 10,   0},
        {"256 KB",                 256ull << 10,   0},
        {"whole chunk + NT store",   0,            1},
        {"4 MB + NT store",          4ull << 20,   1},
    };

    for (unsigned c = 0; c < sizeof(cases)/sizeof(cases[0]); c++) {
        if (cases[c].piece && cases[c].piece > g_chunk) continue;
        g_piece = cases[c].piece;
        g_nt    = cases[c].nt;

        pthread_barrier_init(&g_bar, NULL, g_n);
        pthread_t th[64];

        /* warm up */
        int saved = g_iters; g_iters = 2;
        for (long i = 0; i < g_n; i++) pthread_create(&th[i], NULL, worker, (void*)i);
        for (int i = 0; i < g_n; i++) pthread_join(th[i], NULL);
        g_iters = saved;

        double t0 = now_s();
        for (long i = 0; i < g_n; i++) pthread_create(&th[i], NULL, worker, (void*)i);
        for (int i = 0; i < g_n; i++) pthread_join(th[i], NULL);
        double dt = (now_s() - t0) / g_iters;
        pthread_barrier_destroy(&g_bar);

        /* Report as AllReduce bus bandwidth so the number is comparable with
         * the CPU AllReduce benchmark.  This measures the ReduceScatter half only, so the
         * AllGather half is modelled as the same time again. */
        double bus = (double)g_total / (dt * 2.0) * (2.0 * (g_n - 1) / g_n) / 1e9;
        printf("  %-22s %8.2f ms  %8.2f GB/s\n", cases[c].name, dt * 1e3, bus);
    }
    return 0;
}
