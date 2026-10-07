/**
 * allreduce_topo_intra.cu — Topology-aware hierarchical AllReduce benchmark (intra-node)
 *
 * The evaluation node has 4 GPUs (RTX A5000) with an asymmetric topology:
 *   NVLink cliques {0,1}, {2,3}  = 52.8 GB/s
 *   cross-clique (SYS/PCIe)      = 26.4 GB/s
 *
 * Any ring order includes a PCIe hop, so a flat ring is bound to 26.4 GB/s.
 * The hierarchical decomposition reduces the data sent over the slow link
 * itself to 1/n:
 *
 *   L0 ReduceScatter (NVLink)  →  L1 AllReduce (PCIe, 1/2 of the data)  →  L0 AllGather
 *
 * This benchmark starts one pthread per rank, bootstraps both the per-level
 * sub-communicators and the flat communicator, and then measures **what the
 * integration code actually picks**:
 *
 *   nbytes <= KCCL_TOPO_HIER_MIN  →  kccl_allreduce()      (flat entry point)
 *   above that                    →  kccl_allreduce_hier() (hierarchical)
 *
 * Why: the hierarchy is a large-message schedule — for small messages the
 * per-level barriers outweigh the saved data rounds and it is slower than
 * the flat entry point (N=4, 1 KB: 52 vs 34 us).  Conversely, the flat entry
 * point is bound by the PCIe hop for large messages.  Measuring only one of
 * the two gives the curve of a single algorithm rather than the curve the
 * library actually delivers, which leads to the wrong conclusion that "small
 * messages are slow".  The choice made here mirrors the real integration
 * (the vLLM backend's VLLM_HACCL_HIER_MIN_KIB).
 *
 * For small messages the flat entry point picks the direct-exchange schedule,
 * which requires room for per-rank inboxes behind the result in the
 * registered recv buffer (kccl_allreduce_direct_reserve).  d_recv is therefore
 * allocated that large — a smaller buffer silently falls back to the ring,
 * which changes what is being measured.
 *
 * Usage:
 *   ./allreduce_topo_intra [nelem=1048576] [iters=50] [warmup=15] [nranks=4]
 *
 * The output format matches allreduce_gpu_api so the same sweep script can
 * parse both.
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

#define CUDA_CHECK(x)                                                          \
    do { cudaError_t _e = (x);                                                 \
         if (_e != cudaSuccess) {                                              \
             fprintf(stderr, "CUDA %s at %s:%d\n",                             \
                     cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); }   \
    } while (0)

#define KCHECK(x)                                                              \
    do { kccl_result_t _r = (x);                                               \
         if (_r != KCCL_SUCCESS) {                                             \
             fprintf(stderr, "KCCL error %d at %s:%d\n", _r, __FILE__, __LINE__); \
             exit(1); }                                                        \
    } while (0)

static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

#define MAX_RANKS 8
#define NLEVELS   2
#define SLOT_SZ   256

static int g_nranks = 4;
static int g_n0     = 2;   /* NVLink clique size                      */
static int g_n1     = 2;   /* number of cliques (= level-1 group size) */

/* ── Group-wise allgather (pthread) ───────────────────────────────────────── */
typedef struct {
    pthread_barrier_t bar;
    char              slot[MAX_RANKS][SLOT_SZ];
} group_t;

/* groups[level][group_id] */
static group_t g_groups[NLEVELS][MAX_RANKS];
/* for the flat communicator (all ranks) */
static group_t g_flat_group;

typedef struct { group_t* g; } ag_ctx_t;

static kccl_result_t group_allgather(void* ctx_, const void* local, void* all,
                                     size_t elem_sz, int nranks, int rank)
{
    group_t* g = ((ag_ctx_t*)ctx_)->g;
    memcpy(g->slot[rank], local, elem_sz);
    pthread_barrier_wait(&g->bar);
    for (int i = 0; i < nranks; i++)
        memcpy((char*)all + (size_t)i * elem_sz, g->slot[i], elem_sz);
    pthread_barrier_wait(&g->bar);
    return KCCL_SUCCESS;
}

/* ── rank ↔ (index within clique g0, clique id g1) decomposition ─────────
 * rank = g1 * n0 + g0
 *   level 0 (NVLink clique) : group = g1, index = g0, size = n0
 *   level 1 (cross-clique)  : group = g0, index = g1, size = n1           */
static inline int g0_of(int r) { return r % g_n0; }
static inline int g1_of(int r) { return r / g_n0; }

/* ── Per-rank thread ─────────────────────────────────────────────────────── */
typedef struct {
    int                rank;
    size_t             nelem;
    size_t             recv_bytes;  /* actual d_recv allocation size (>= nbytes) */
    int                use_hier;    /* 0 = flat entry point, 1 = hierarchical */
    int                iters, warmup;
    float*             d_send;
    float*             d_recv;
    kccl_plugin_ops_t* ops;
    pthread_barrier_t* gbar;
    double             elapsed_us;
    kccl_hier_prof_t   prof;      /* filled only when KCCL_HIER_PROFILE=1 */
} rank_ctx_t;

/* Lower bound for switching to the hierarchy.  The default is the crossover
 * measured in this harness by forcing both paths at the same sizes (N=4,
 * 4x RTX A5000, per-call us):
 *
 *       64 KB   flat 37.3  hier 52.7      512 KB  flat  72.5  hier  70.2
 *      128 KB   flat 47.2  hier 54.7        1 MB  flat 114.7  hier  92.8
 *      256 KB   flat 54.3  hier 59.9        2 MB  flat 175.1  hier 136.2
 *
 * Flat wins up to 256 KB, the hierarchy from 512 KB on.  KCCL_TOPO_HIER_MIN
 * overrides it: 0 means always hierarchical, a very large value always flat,
 * which gives an A/B comparison. */
static size_t hier_min_bytes(void)
{
    const char* e = getenv("KCCL_TOPO_HIER_MIN");
    long long   v = (e && *e) ? atoll(e) : -1;
    return (v >= 0) ? (size_t)v : (size_t)(256u << 10);   /* 256 KB */
}

static void* rank_thread(void* arg)
{
    rank_ctx_t* c    = (rank_ctx_t*)arg;
    const int   rank = c->rank;
    const size_t nbytes = c->nelem * sizeof(float);

    CUDA_CHECK(cudaSetDevice(rank));

    const int g0 = g0_of(rank), g1 = g1_of(rank);

    kccl_comm_t lvl[NLEVELS];
    kccl_comm_t flat = NULL;

    /* ── Flat communicator (small-message path) ─────────────────────────
     * Put every rank into one communicator and use the public entry point
     * kccl_allreduce().  recvbuf is registered with recv_bytes so that it
     * also covers the direct-exchange inboxes. */
    if (!c->use_hier) {
        kccl_config_t cfg = {};
        cfg.device_type         = KCCL_DEVICE_GPU;
        cfg.device_id           = rank;
        cfg.preferred_transport = KCCL_TRANSPORT_INTRA_NODE;
        cfg.max_buffer_size     = c->recv_bytes;

        KCHECK(kccl_comm_create(&flat, g_nranks, rank, c->ops, &cfg));
        for (int i = 0; i < g_nranks; i++)
            KCHECK(kccl_comm_set_rank_device(flat, i, i));

        ag_ctx_t ag = { &g_flat_group };
        KCHECK(kccl_comm_exchange_peer_info(flat, c->d_recv, c->recv_bytes,
                                            group_allgather, &ag));
        KCHECK(kccl_comm_setup_p2p_channels(flat));
    }

    /* ── Create and bootstrap the per-level sub-communicators ────────────────────── */
    for (int l = 0; c->use_hier && l < NLEVELS; l++) {
        const int size     = (l == 0) ? g_n0 : g_n1;
        const int my_idx   = (l == 0) ? g0   : g1;
        const int group_id = (l == 0) ? g1   : g0;

        kccl_config_t cfg = {};
        cfg.device_type         = KCCL_DEVICE_GPU;
        cfg.device_id           = rank;
        cfg.preferred_transport = KCCL_TRANSPORT_INTRA_NODE;
        cfg.max_buffer_size     = nbytes;

        KCHECK(kccl_comm_create(&lvl[l], size, my_idx, c->ops, &cfg));

        /* In a sub-communicator rank != device.  Level-1 group {0,2} is built
         * from local ranks {0,1}, so local rank 1 lives on device 2. */
        for (int i = 0; i < size; i++) {
            int global = (l == 0) ? (group_id * g_n0 + i)   /* within clique */
                                  : (i * g_n0 + group_id);  /* across cliques */
            KCHECK(kccl_comm_set_rank_device(lvl[l], i, global));
        }

        /* Both levels register the peer's whole recvbuf.  The hierarchical
         * algorithm PUTs at absolute offsets, so the destinations agree
         * across levels. */
        ag_ctx_t ag = { &g_groups[l][group_id] };
        KCHECK(kccl_comm_exchange_peer_info(lvl[l], c->d_recv, nbytes,
                                            group_allgather, &ag));
        KCHECK(kccl_comm_setup_p2p_channels(lvl[l]));
    }

    pthread_barrier_wait(c->gbar);

/* Call only what the integration code actually calls at this size. */
#define TOPO_ALLREDUCE()                                                       \
    do {                                                                       \
        if (c->use_hier)                                                       \
            KCHECK(kccl_allreduce_hier(c->d_send, c->d_recv, NULL, c->nelem,   \
                                       KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,    \
                                       lvl, NULL /* all RS/AG */, NLEVELS,     \
                                       NULL));                                 \
        else                                                                   \
            KCHECK(kccl_allreduce(c->d_send, c->d_recv, c->nelem,              \
                                  KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,         \
                                  flat, NULL));                                \
    } while (0)

    /* ── Warmup ── */
    for (int i = 0; i < c->warmup; i++) {
        TOPO_ALLREDUCE();
        pthread_barrier_wait(c->gbar);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    pthread_barrier_wait(c->gbar);

    /* Exclude warmup from the profile — it includes the lazy allocations of the first call. */
    kccl_hier_profile_reset();

    /* ── Measurement (N enqueues → 1 sync, same as nccl-tests) ── */
    double t0 = now_us();
    for (int i = 0; i < c->iters; i++) {
        TOPO_ALLREDUCE();
        pthread_barrier_wait(c->gbar);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    c->elapsed_us = (now_us() - t0) / c->iters;
    kccl_hier_profile_get(&c->prof);

#undef TOPO_ALLREDUCE

    if (c->use_hier)
        for (int l = 0; l < NLEVELS; l++) kccl_comm_destroy(lvl[l]);
    else if (flat)
        kccl_comm_destroy(flat);
    return NULL;
}

/* ── NVLink clique detection ──────────────────────────────────────────────────── */
static int detect_clique_size(int nranks)
{
    /* number of devices linked to device 0 via NVLink (NativeAtomic), plus itself */
    int n = 1;
    for (int d = 1; d < nranks; d++) {
        int atomic = 0;
        cudaDeviceGetP2PAttribute(&atomic, cudaDevP2PAttrNativeAtomicSupported, 0, d);
        if (atomic) n++;
    }
    if (n < 1 || nranks % n != 0) {
        fprintf(stderr, "[WARN] clique size %d does not divide nranks %d -> falling back to 1\n",
                n, nranks);
        return 1;
    }
    return n;
}

int main(int argc, char** argv)
{
    size_t nelem  = argc > 1 ? (size_t)atoll(argv[1]) : 1048576;
    int    iters  = argc > 2 ? atoi(argv[2])          : 50;
    int    warmup = argc > 3 ? atoi(argv[3])          : 15;
    g_nranks      = argc > 4 ? atoi(argv[4])          : 4;

    if (g_nranks < 2 || g_nranks > MAX_RANKS) {
        fprintf(stderr, "[ERROR] nranks must be 2..%d\n", MAX_RANKS); return 1;
    }

    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < g_nranks) {
        fprintf(stderr, "[ERROR] %d GPUs required (found %d)\n", g_nranks, ndev);
        return 1;
    }

    g_n0 = detect_clique_size(g_nranks);
    g_n1 = g_nranks / g_n0;

    const size_t nbytes  = nelem * sizeof(float);
    const double size_mb = (double)nbytes / (1024.0 * 1024.0);

    /* What the integration code calls at this size — measure only that. */
    const int    use_hier = (nbytes > hier_min_bytes());
    /* The flat path needs room for the direct-exchange inboxes.  The
     * hierarchical path does not, but the cost of over-allocating the same
     * buffer is negligible, so there is no branch — for large messages the
     * reserve is smaller than nbytes and has no effect. */
    const size_t reserve   = kccl_allreduce_direct_reserve(g_nranks);
    const size_t recv_bytes = (!use_hier && reserve > nbytes) ? reserve : nbytes;

    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("\n=== KCCL topology-aware AllReduce (intra-node) ===\n");
    printf("  GPU        : %s\n", prop.name);
    printf("  nranks     : %d   levels: L0(NVLink clique)=%d x L1(cross)=%d\n",
           g_nranks, g_n0, g_n1);
    printf("  nelem      : %zu (%.2f MB)   iters=%d warmup=%d\n",
           nelem, size_mb, iters, warmup);
    printf("  path       : %s  (hier from %zu KB up)\n\n",
           use_hier ? "hierarchical" : "flat entry point (direct exchange)",
           hier_min_bytes() >> 10);

    if (nelem % ((size_t)g_n0 * g_n1) != 0)
        fprintf(stderr, "[WARN] nelem is not divisible by %d — the last chunk will be short\n",
                g_n0 * g_n1);

    kccl_plugin_ops_t* ops = kccl_plugin_register();
    if (!ops) { fprintf(stderr, "[ERROR] plugin register failed\n"); return 1; }

    /* initialise group barriers */
    for (int gid = 0; gid < g_n1; gid++)
        pthread_barrier_init(&g_groups[0][gid].bar, NULL, (unsigned)g_n0);
    for (int gid = 0; gid < g_n0; gid++)
        pthread_barrier_init(&g_groups[1][gid].bar, NULL, (unsigned)g_n1);
    pthread_barrier_init(&g_flat_group.bar, NULL, (unsigned)g_nranks);

    pthread_barrier_t gbar;
    pthread_barrier_init(&gbar, NULL, (unsigned)g_nranks);

    float *d_send[MAX_RANKS], *d_recv[MAX_RANKS];
    for (int r = 0; r < g_nranks; r++) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMalloc(&d_send[r], nbytes));
        CUDA_CHECK(cudaMalloc(&d_recv[r], recv_bytes));
        float* h = (float*)malloc(nbytes);
        for (size_t i = 0; i < nelem; i++) h[i] = (float)(r + 1);
        CUDA_CHECK(cudaMemcpy(d_send[r], h, nbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_recv[r], 0, recv_bytes));
        free(h);
    }

    rank_ctx_t ctx[MAX_RANKS];
    pthread_t  th[MAX_RANKS];
    for (int r = 0; r < g_nranks; r++) {
        ctx[r] = { r, nelem, recv_bytes, use_hier, iters, warmup,
                   d_send[r], d_recv[r], ops, &gbar, 0.0, {} };
        pthread_create(&th[r], NULL, rank_thread, &ctx[r]);
    }
    for (int r = 0; r < g_nranks; r++) pthread_join(th[r], NULL);

    /* ── Correctness: every rank, every offset ── */
    float expected = (float)(g_nranks * (g_nranks + 1) / 2);
    float* h  = (float*)malloc(nbytes);
    int    ok = 1;
    for (int r = 0; r < g_nranks && ok; r++) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMemcpy(h, d_recv[r], nbytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < nelem; i++) {
            if (fabsf(h[i] - expected) > 1e-3f) {
                fprintf(stderr, "[MISMATCH] rank=%d idx=%zu got=%.3f want=%.3f\n",
                        r, i, h[i], expected);
                ok = 0; break;
            }
        }
    }
    free(h);

    double elapsed = 0.0;
    for (int r = 0; r < g_nranks; r++)
        if (ctx[r].elapsed_us > elapsed) elapsed = ctx[r].elapsed_us;

    double algo = (double)nbytes / elapsed / 1e3;
    double bus  = algo * 2.0 * (g_nranks - 1) / g_nranks;

    printf("  Avg latency  : %.2f us\n", elapsed);
    printf("  AlgoBW       : %.2f GB/s\n", algo);
    printf("  BusBW        : %.2f GB/s\n", bus);
    printf("  AllReduce SUM (expected=%.0f): %s\n\n",
           expected, ok ? "[PASS]" : "[FAIL]");

    /* ── Per-level breakdown (KCCL_HIER_PROFILE=1) ───────────────────────
     * Shows where the time goes.  Rank 0 only, averaged per call.
     * On the pipelined path the slices of one level overlap with another
     * level, so the sum can exceed the total latency — the overlap is the
     * point. */
    {
        const char* pe = getenv("KCCL_HIER_PROFILE");
        if (pe && *pe && *pe != '0') {
            const kccl_hier_prof_t* p = &ctx[0].prof;
            const double n = (double)(p->calls ? p->calls : 1);
            printf("  --- per-level breakdown (rank 0, us/call) ---\n");
            printf("  copy(send->work) : %8.1f\n", p->copy_us / n);
            for (int l = 0; l < NLEVELS; l++)
                printf("  L%d bar/RS/AG     : %8.1f %8.1f %8.1f\n",
                       l, p->bar_us[l] / n, p->rs_us[l] / n, p->ag_us[l] / n);
            printf("  seed(work->recv) : %8.1f\n", p->seed_us / n);
            printf("  calls            : %8llu\n\n",
                   (unsigned long long)p->calls);
        }
    }

    for (int r = 0; r < g_nranks; r++) {
        CUDA_CHECK(cudaSetDevice(r));
        cudaFree(d_send[r]); cudaFree(d_recv[r]);
    }
    return ok ? 0 : 1;
}
