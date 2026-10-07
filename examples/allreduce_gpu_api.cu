/**
 * allreduce_gpu_api.cu — KCCL GPU AllReduce Benchmark (Multi-Channel Ring)
 *
 * Runs N_CHAN (=4) independent ring channels in parallel, in the same way as
 * NCCL's multi-channel ring.  Each channel owns an independent kccl_comm_t,
 * an independent semaphore and a data slice, and NRANKS x N_CHAN pthreads
 * execute concurrently.
 *
 * Architecture:
 *   N_CHAN = 4  (same as the NCCL default)
 *   data split: total_bytes / N_CHAN per channel
 *   pthreads:   NRANKS x N_CHAN = 8 threads
 *   GPU DMA:    2 GPUs (GPU 0<->1 NVLink pair), making full use of the NVLink copy engines
 *
 * Usage:
 *   ./allreduce_gpu_api [nelem=1048576] [iters=100] [warmup=20] [n_chan=4] [nranks=2]
 *
 * nranks: number of participating GPUs (rank r → CUDA device r).  The
 *         evaluation node has 4 GPUs (RTX A5000, NVLink pairs {0,1} and {2,3},
 *         PCIe across), so up to 4 are possible.  N=4 is an asymmetric
 *         topology, and the flat ring is bound by the slowest hop
 *         (PCIe, 26.4 GB/s).
 *
 * Output: one summary block, parseable by the sweep scripts
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <pthread.h>
#include <time.h>

#include "kccl/kccl.h"

extern "C" kccl_plugin_ops_t* kccl_plugin_register(void);

/* ── macros ──────────────────────────────────────────────────────────────── */
#define CUDA_CHECK(x)                                                           \
    do {                                                                        \
        cudaError_t _e = (x);                                                   \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
                    cudaGetErrorString(_e), __FILE__, __LINE__);                 \
            exit(1);                                                            \
        }                                                                       \
    } while(0)

#define KCCL_CHECK(x)                                                           \
    do {                                                                        \
        kccl_result_t _r = (x);                                                 \
        if (_r != KCCL_SUCCESS) {                                               \
            fprintf(stderr, "KCCL error %s (%d) at %s:%d\n",                   \
                    kccl_result_str(_r), _r, __FILE__, __LINE__);               \
            exit(1);                                                            \
        }                                                                       \
    } while(0)

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* ── Constants ───────────────────────────────────────────────────────────── */
#define MAX_RANKS       8      /* compile-time upper bound (max GPUs per node) */
#define MAX_CHAN        8      /* compile-time upper bound */
#define EXCHANGE_SLOT_SZ 256   /* >= sizeof(buf_ptr) + sizeof(sem) */

/* Number of participating ranks — set by a runtime argument (up to the number
 * of GPUs on the node).  rank r maps 1:1 to CUDA device r. */
static int g_nranks = 2;

/* ── Bootstrap structures ────────────────────────────────────────────────── */

/* per-channel shared state: barrier for g_nranks participants + exchange slots */
typedef struct {
    pthread_barrier_t bar;                   /* g_nranks participants */
    char              slot[MAX_RANKS][EXCHANGE_SLOT_SZ];
} chan_shared_t;

/* global shared state */
typedef struct {
    chan_shared_t     chan[MAX_CHAN];
    pthread_barrier_t global_bar;            /* NRANKS × n_chan participants */
    int               n_chan;
} shared_t;

/* allgather callback context */
typedef struct {
    chan_shared_t* cs;
} allgather_ctx_t;

static kccl_result_t chan_allgather(
    void* ctx_, const void* local, void* all,
    size_t elem_sz, int nranks, int rank)
{
    allgather_ctx_t* ctx = (allgather_ctx_t*)ctx_;
    chan_shared_t*   cs  = ctx->cs;

    memcpy(cs->slot[rank], local, elem_sz);
    pthread_barrier_wait(&cs->bar);                      /* write before read */
    for (int i = 0; i < nranks; i++)
        memcpy((char*)all + (size_t)i * elem_sz, cs->slot[i], elem_sz);
    pthread_barrier_wait(&cs->bar);                      /* read before next use */
    return KCCL_SUCCESS;
}

/* ── Per-(rank, channel) context ─────────────────────────────────────────── */
typedef struct {
    int                rank;
    int                chan_id;
    int                n_chan;
    size_t             total_bytes;   /* total buffer size */
    size_t             recv_stride;   /* recv region size per channel (see recv layout) */
    int                iters;
    int                warmup;
    float*             d_sendbuf;    /* whole device send buffer (per rank) */
    float*             d_recvbuf;    /* whole device recv buffer (per rank) */
    shared_t*          sh;
    kccl_plugin_ops_t* ops;
    pthread_barrier_t* bench_bar;
    double             elapsed_us;   /* output: this channel's average latency per iteration */
} rank_chan_ctx_t;

/* ── Barrier pass-through helper (dummy channels with chan_off >= total) ─────────── */
static void drain_barriers(rank_chan_ctx_t* ctx)
{
    /* global_bar × 2 (comm_create, p2p_setup) */
    pthread_barrier_wait(&ctx->sh->global_bar);
    pthread_barrier_wait(&ctx->sh->global_bar);
    /* warmup barrier: warmup + 1 */
    for (int i = 0; i < ctx->warmup + 1; i++)
        pthread_barrier_wait(ctx->bench_bar);
    /* bench barrier: iters */
    for (int i = 0; i < ctx->iters; i++)
        pthread_barrier_wait(ctx->bench_bar);
}

/* ── Per-(rank, channel) thread ──────────────────────────────────────────── */
static void* rank_chan_thread(void* arg)
{
    rank_chan_ctx_t* ctx   = (rank_chan_ctx_t*)arg;
    const int        rank  = ctx->rank;
    const int        chan  = ctx->chan_id;
    const int        nchan = ctx->n_chan;
    const size_t     total = ctx->total_bytes;

    CUDA_CHECK(cudaSetDevice(rank));

    /* ── Per-channel data slice ── */
    /* slice size aligned to float */
    size_t base_slice = (total + (size_t)nchan - 1) / (size_t)nchan;
    base_slice = (base_slice + sizeof(float) - 1) & ~(sizeof(float) - 1);

    size_t chan_off   = (size_t)chan * base_slice;
    if (chan_off >= total) {
        /* this channel has no data — take part in barriers only */
        ctx->elapsed_us = 0.0;
        drain_barriers(ctx);
        return NULL;
    }
    size_t chan_bytes  = (chan_off + base_slice <= total)
                        ? base_slice : total - chan_off;
    size_t chan_nelem  = chan_bytes / sizeof(float);
    float* d_send      = ctx->d_sendbuf + chan_off / sizeof(float);
    /* Unlike send, the recv regions are spaced recv_stride apart per channel —
     * the one-shot path KCCL picks for small messages places per-rank inboxes
     * behind the result region (kccl_collectives.c: kccl_allreduce_oneshot).
     * For large messages recv_stride == base_slice, giving a contiguous
     * layout. */
    float* d_recv      = ctx->d_recvbuf + (size_t)chan * ctx->recv_stride
                                          / sizeof(float);

    /* ── Create communicator ── */
    kccl_config_t cfg = {};
    cfg.device_type          = KCCL_DEVICE_GPU;
    cfg.device_id            = rank;
    cfg.preferred_transport  = KCCL_TRANSPORT_INTRA_NODE;
    cfg.max_buffer_size      = ctx->recv_stride;

    kccl_comm_t comm;
    KCCL_CHECK(kccl_comm_create(&comm, g_nranks, rank, ctx->ops, &cfg));

    pthread_barrier_wait(&ctx->sh->global_bar);   /* wait for all comms to be created */

    /* ── Bootstrap: exchange per-channel recvbuf pointers and semaphores ── */
    allgather_ctx_t ag_ctx = { &ctx->sh->chan[chan] };
    KCCL_CHECK(kccl_comm_exchange_peer_info(
        comm, d_recv, ctx->recv_stride, chan_allgather, &ag_ctx));

    /* ── Enable NVLink P2P channels ── */
    KCCL_CHECK(kccl_comm_setup_p2p_channels(comm));

    pthread_barrier_wait(&ctx->sh->global_bar);   /* wait for all P2P setups */

    /* ── Warmup ── */
    for (int i = 0; i < ctx->warmup; i++) {
        KCCL_CHECK(kccl_allreduce(d_send, d_recv, chan_nelem,
                                   KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL));
        pthread_barrier_wait(ctx->bench_bar);
    }
    /* Drain the GPU queue completely before starting the timer.  A
     * pthread_barrier only aligns CPU threads; it does not guarantee that
     * device work has finished. */
    CUDA_CHECK(cudaDeviceSynchronize());
    pthread_barrier_wait(ctx->bench_bar);   /* sync: warmup fully finished */

    /* ── Benchmark ──
     *
     * Important: the cudaDeviceSynchronize() after the loop is mandatory.
     * The reduce kernels of kccl_allreduce are enqueued asynchronously on the
     * stream; without this sync the measurement would be the "time to
     * enqueue", giving a constant latency regardless of size and a bandwidth
     * above the physical limit.
     * (Same method as nccl-tests: N enqueues → 1 sync → measure.) */
    double t0 = now_us();
    for (int i = 0; i < ctx->iters; i++) {
        KCCL_CHECK(kccl_allreduce(d_send, d_recv, chan_nelem,
                                   KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL));
        pthread_barrier_wait(ctx->bench_bar);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    ctx->elapsed_us = (now_us() - t0) / ctx->iters;

    kccl_comm_destroy(comm);
    return NULL;
}

/* ── main ────────────────────────────────────────────────────────────────── */
int main(int argc, char** argv)
{
    size_t nelem  = argc > 1 ? (size_t)atoll(argv[1]) : 1048576;
    int    iters  = argc > 2 ? atoi(argv[2])           : 100;
    int    warmup = argc > 3 ? atoi(argv[3])           : 20;
    int    n_chan = argc > 4 ? atoi(argv[4])           : 4;
    g_nranks      = argc > 5 ? atoi(argv[5])           : 2;

    if (n_chan < 1 || n_chan > MAX_CHAN) {
        fprintf(stderr, "[ERROR] n_chan must be 1..%d\n", MAX_CHAN);
        return 1;
    }
    if (g_nranks < 2 || g_nranks > MAX_RANKS) {
        fprintf(stderr, "[ERROR] nranks must be 2..%d\n", MAX_RANKS);
        return 1;
    }

    /* ── Device check ── */
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < g_nranks) {
        fprintf(stderr, "[ERROR] %d GPUs required (found %d)\n", g_nranks, ndev);
        return 1;
    }

    /* P2P summary: how many NVLink pairs there are and whether the cross paths
     * support P2P.  On the evaluation node only {0,1},{2,3} are NVLink and the
     * cross paths are SYS (PCIe) P2P. */
    int n_nvlink = 0, n_pcie_p2p = 0, n_nop2p = 0;
    for (int a = 0; a < g_nranks; a++) {
        for (int b = a + 1; b < g_nranks; b++) {
            int can = 0, atomic = 0;
            cudaDeviceCanAccessPeer(&can, a, b);
            if (!can) { n_nop2p++; continue; }
            cudaDeviceGetP2PAttribute(&atomic,
                                      cudaDevP2PAttrNativeAtomicSupported, a, b);
            if (atomic) n_nvlink++; else n_pcie_p2p++;
        }
    }
    char p2p_desc[64];
    snprintf(p2p_desc, sizeof(p2p_desc), "NVLink %d / PCIe-P2P %d / none %d",
             n_nvlink, n_pcie_p2p, n_nop2p);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    const size_t  nbytes  = nelem * sizeof(float);
    const double  size_mb = (double)nbytes / (1024.0 * 1024.0);

    printf("\n╔══════════════════════════════════════════════════════════╗\n");
    printf("║  KCCL GPU AllReduce Benchmark — Multi-Channel Ring      ║\n");
    printf("╠══════════════════════════════════════════════════════════╣\n");
    printf("║  GPU     : %-47s║\n", prop.name);
    printf("║  P2P     : %-47s║\n", p2p_desc);
    printf("║  nranks  : %-47d║\n", g_nranks);
    printf("║  nelem   : %-8zu (%.2f MB)                           ║\n",
           nelem, size_mb);
    printf("║  n_chan  : %-4d  iters=%-4d  warmup=%-3d               ║\n",
           n_chan, iters, warmup);
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    /* ── Plugin initialisation ── */
    kccl_plugin_ops_t* ops = kccl_plugin_register();
    if (!ops) { fprintf(stderr, "[ERROR] kccl_plugin_register failed\n"); return 1; }

    /* ── Shared state initialisation ── */
    shared_t sh;
    sh.n_chan = n_chan;
    pthread_barrier_init(&sh.global_bar, NULL, (unsigned)(g_nranks * n_chan));
    for (int c = 0; c < n_chan; c++)
        pthread_barrier_init(&sh.chan[c].bar, NULL, (unsigned)g_nranks);

    pthread_barrier_t bench_bar;
    pthread_barrier_init(&bench_bar, NULL, (unsigned)(g_nranks * n_chan));

    /* ── recv buffer layout ───────────────────────────────────────────────
     * The per-channel slice size (base_slice) is computed with the same
     * formula as in rank_chan_thread.
     *
     * For small and medium messages KCCL picks the direct-exchange AllReduce,
     * which requires the registered recv buffer to be large enough to hold
     * per-rank inboxes behind the result region.  The bytes needed are given
     * by kccl_allreduce_direct_reserve() and are independent of the message
     * size.
     *
     * For slices larger than that reserve (the large-message range),
     * recv_stride == base_slice, so allocation, registration and measurement
     * use a plain contiguous layout. */
    size_t base_slice = (nbytes + (size_t)n_chan - 1) / (size_t)n_chan;
    base_slice = (base_slice + sizeof(float) - 1) & ~(sizeof(float) - 1);

    size_t reserve     = kccl_allreduce_direct_reserve(g_nranks);
    size_t recv_stride = (base_slice > 0 && base_slice < reserve)
                       ? reserve
                       : base_slice;
    size_t recv_alloc  = recv_stride * (size_t)n_chan;

    /* ── Per-rank device buffer allocation ── */
    float *d_send[MAX_RANKS], *d_recv[MAX_RANKS];
    {
        float* h = (float*)malloc(nbytes);
        if (!h) { fprintf(stderr, "malloc failed\n"); return 1; }
        for (int r = 0; r < g_nranks; r++) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaMalloc(&d_send[r], nbytes));
            CUDA_CHECK(cudaMalloc(&d_recv[r], recv_alloc));
            CUDA_CHECK(cudaMemset(d_recv[r], 0, recv_alloc));

            /* Init: rank r = (r+1).0  →  sum = g_nranks*(g_nranks+1)/2 */
            float val = (float)(r + 1);
            for (size_t i = 0; i < nelem; i++) h[i] = val;
            CUDA_CHECK(cudaMemcpy(d_send[r], h, nbytes, cudaMemcpyHostToDevice));
            /* recv is scattered per channel slice, so only each channel's
             * result region is initialised (the in-place path reads recv as
             * an operand). */
            for (int c = 0; c < n_chan; c++) {
                size_t off = (size_t)c * base_slice;
                if (off >= nbytes) break;
                size_t len = (off + base_slice <= nbytes) ? base_slice
                                                          : nbytes - off;
                CUDA_CHECK(cudaMemcpy((char*)d_recv[r] + (size_t)c * recv_stride,
                                      (char*)h + off, len,
                                      cudaMemcpyHostToDevice));
            }
        }
        free(h);
    }

    /* ── (rank, chan) context setup ── */
    rank_chan_ctx_t ctx[MAX_RANKS * MAX_CHAN];
    for (int r = 0; r < g_nranks; r++) {
        for (int c = 0; c < n_chan; c++) {
            rank_chan_ctx_t* cc = &ctx[r * n_chan + c];
            cc->rank         = r;
            cc->chan_id      = c;
            cc->n_chan       = n_chan;
            cc->total_bytes  = nbytes;
            cc->recv_stride  = recv_stride;
            cc->iters        = iters;
            cc->warmup       = warmup;
            cc->d_sendbuf    = d_send[r];
            cc->d_recvbuf    = d_recv[r];
            cc->sh           = &sh;
            cc->ops          = ops;
            cc->bench_bar    = &bench_bar;
            cc->elapsed_us   = 0.0;
        }
    }

    /* ── Run threads ── */
    pthread_t threads[MAX_RANKS * MAX_CHAN];
    for (int i = 0; i < g_nranks * n_chan; i++)
        pthread_create(&threads[i], NULL, rank_chan_thread, &ctx[i]);
    for (int i = 0; i < g_nranks * n_chan; i++)
        pthread_join(threads[i], NULL);

    /* ── Correctness: SUM(1+2+...+g_nranks) on EVERY rank ──
     *
     * Check the whole buffer on every rank.  Looking at rank 0 alone could
     * pass even if part of the ring is broken, and the L2 stale reads that
     * asynchronous P2P DMA can cause show up only on specific ranks and
     * offsets. */
    float expected_sum = (float)(g_nranks * (g_nranks + 1) / 2);  /* N=2: 3.0, N=4: 10.0 */
    float* h  = (float*)malloc(nbytes);
    int    ok = 1;
    for (int r = 0; r < g_nranks && ok; r++) {
        CUDA_CHECK(cudaSetDevice(r));
        /* Check only the channel result regions — when recv_stride >
         * base_slice the gap holds one-shot inboxes with partial sums, not
         * results. */
        for (int c = 0; c < n_chan && ok; c++) {
            size_t off = (size_t)c * base_slice;
            if (off >= nbytes) break;
            size_t len = (off + base_slice <= nbytes) ? base_slice : nbytes - off;
            CUDA_CHECK(cudaMemcpy(h, (char*)d_recv[r] + (size_t)c * recv_stride,
                                  len, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < len / sizeof(float); i++) {
                if (fabsf(h[i] - expected_sum) > 1e-3f) {
                    fprintf(stderr,
                            "[MISMATCH] rank=%d chan=%d idx=%zu got=%.3f expected=%.3f\n",
                            r, c, i, h[i], expected_sum);
                    ok = 0;
                    break;
                }
            }
        }
    }
    free(h);

    /* ── Performance: based on the slowest (rank, chan) ── */
    double elapsed_us = 0.0;
    for (int i = 0; i < g_nranks * n_chan; i++) {
        if (ctx[i].elapsed_us > elapsed_us)
            elapsed_us = ctx[i].elapsed_us;
    }

    /* BusBW = AlgoBW × 2(N-1)/N  (standard NCCL formula) */
    double algo_gbps = (double)nbytes / elapsed_us / 1e3;
    double bus_gbps  = algo_gbps * 2.0 * (g_nranks - 1) / g_nranks;

    printf("── Performance ─────────────────────────────────────────────\n");
    printf("  Size         : %.2f MB\n",   size_mb);
    printf("  Channels     : %d  (%.2f MB per channel)\n",
           n_chan, size_mb / n_chan);
    printf("  Avg latency  : %.2f us\n",   elapsed_us);
    printf("  AlgoBW       : %.2f GB/s\n", algo_gbps);
    printf("  BusBW        : %.2f GB/s\n", bus_gbps);
    printf("\n── Correctness ─────────────────────────────────────────────\n");
    printf("  AllReduce SUM (rank 1~%d, expected=%.0f): %s\n\n",
           g_nranks, expected_sum, ok ? "[PASS]" : "[FAIL]");

    /* ── Cleanup ── */
    for (int r = 0; r < g_nranks; r++) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaFree(d_send[r]));
        CUDA_CHECK(cudaFree(d_recv[r]));
    }
    for (int c = 0; c < n_chan; c++)
        pthread_barrier_destroy(&sh.chan[c].bar);
    pthread_barrier_destroy(&sh.global_bar);
    pthread_barrier_destroy(&bench_bar);

    return ok ? 0 : 1;
}
