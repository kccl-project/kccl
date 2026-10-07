/**
 * allreduce_topo_inter.cu — Topology-aware 3-level hierarchical AllReduce (inter-node)
 *
 * 2 nodes x 4 GPUs = 8 ranks, one MPI process per GPU.
 *
 *   L0  NVLink clique {local 0,1} / {local 2,3}   — GPU plugin, CUDA IPC
 *   L1  cross-clique  {local 0,2} / {local 1,3}   — GPU plugin, CUDA IPC (PCIe P2P)
 *   L2  inter-node    {node 0, node 1}            — IB plugin, GPUDirect RDMA
 *
 * The data crossing level l is 1/(n0·…·n_{l-1}) of the total, so the amount
 * crossing IB shrinks to S/4 per GPU (S per node).  A flat 8-rank ring sends
 * every hop over IB and is not competitive.
 *
 * Why one process per GPU: the IB plugin keeps its QP state in *process-global*
 * arrays indexed by peer_rank (g_qp/g_scq/g_peer_qp), so a single process
 * cannot own more than one inter-node communicator.
 *
 * Run:
 *   mpirun -np 8 --hostfile hostfile --map-by ppr:4:node --bind-to none \
 *          -x LD_LIBRARY_PATH  ./allreduce_topo_inter <nelem> <iters> <warmup>
 *
 *   hostfile:
 *     node0 slots=4
 *     node1 slots=4
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <mpi.h>
#include <unistd.h>

#include "kccl/kccl.h"
#include "../src/plugins/gpu_ib/kccl_plugin_gpu_ib_internal.h"

#define CUDA_CHECK(x)                                                          \
    do { cudaError_t _e = (x);                                                 \
         if (_e != cudaSuccess) {                                              \
             fprintf(stderr, "[r%d] CUDA %s at %s:%d\n", g_wrank,              \
                     cudaGetErrorString(_e), __FILE__, __LINE__);              \
             MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

#define KCHECK(x)                                                              \
    do { kccl_result_t _r = (x);                                               \
         if (_r != KCCL_SUCCESS) {                                             \
             fprintf(stderr, "[r%d] KCCL error %d at %s:%d\n", g_wrank,        \
                     _r, __FILE__, __LINE__);                                  \
             MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

static int g_wrank = -1;

#define NLEVELS      3
#define GPUS_PER_NODE 4
#define CLIQUE        2      /* NVLink clique size */

/* L0 = NVLink RS/AG, L1 = cross-clique **proxy**, L2 = inter-node IB RS/AG.
 * Making L1 a proxy level cuts the concurrent IB flows per node from 4 to 2.
 *
 * With KCCL_HIER_PROXY=0, L1 becomes an ordinary RS/AG level and all four GPUs
 * use IB (4 flows per node, L2 window S/4).  The proxy is motivated by a
 * measurement showing that 4 concurrent flows collapse on a single HCA
 * (2 GPUs: 24 GB/s, 4 GPUs: 7.7 GB/s), but that measurement was a synthetic
 * probe with four independent mpirun jobs.  The runtime switch allows both
 * configurations to be compared directly inside the real hierarchical
 * AllReduce. */
static unsigned g_level_flags[NLEVELS] = {
    KCCL_HIER_LEVEL_RS_AG,
    KCCL_HIER_LEVEL_PROXY,
    KCCL_HIER_LEVEL_RS_AG,
};

static int use_proxy(void)
{
    const char* e = getenv("KCCL_HIER_PROXY");
    return (e && *e) ? (*e != '0') : 1;
}

/* IB memory registration range for L2.
 *
 * On the sequential path, L2 only touches the single contiguous window that
 * the two preceding levels leave behind after their reduce-scatter, so only
 * that window needs to be registered.  Registering the whole 128 MB recvbuf
 * plus the accumulator would fail, because the RTX A5000 exposes only
 * 256 MiB of BAR1.
 *
 * Inter-level pipelining, however, splits the buffer into K slices and uses
 * the *same proportional position* of each slice as the L2 window.  The
 * region L2 touches is then scattered into K strided pieces; with a single
 * registered window, ib_put() cannot find an lkey from the second slice
 * onwards ("[ib] put: lkey not found").  Registering the whole buffer
 * instead (recv + work = 2·S) would exceed BAR1 at 128 MB.
 *
 * Per-slice MRs solve this: kccl_allreduce_hier_level_windows() reports the
 * K windows, one MR is registered per window, and (raddr, rkey) pairs are
 * exchanged with the peer per window.  The registered total stays at
 * S/(n0·n1) x 2 (64 MB for a 128 MB buffer), which fits comfortably in BAR1,
 * so 128 MB can be measured with pipelining as well.
 *
 * BAR1_MR_BUDGET only serves as an upper-bound sanity check. */
#define BAR1_MR_BUDGET  (192u << 20)   /* headroom below the 256 MiB BAR1 */

/* Is slicing on — i.e. is the L2 window scattered into K pieces?
 *
 * Two paths slice the buffer:
 *   KCCL_HIER_PIPELINE_MIXED=1   pipeline every level (including L2)
 *   KCCL_HIER_PIPELINE_LEVELS>=2 pipeline the leading levels only; L2 runs
 *                                once per slice
 * In both cases the region L2 touches is scattered into K pieces.
 * KCCL_HIER_PIPELINE=0 forces the slice count to 0, so neither is enabled. */
static int hier_slicing_on(void)
{
    const char* k = getenv("KCCL_HIER_PIPELINE");
    if (k && *k && atoi(k) == 0) return 0;

    const char* m = getenv("KCCL_HIER_PIPELINE_MIXED");
    if (m && *m && *m != '0') return 1;

    const char* p = getenv("KCCL_HIER_PIPELINE_LEVELS");
    if (p && *p) return (strcmp(p, "auto") == 0) || (atoi(p) >= 2);
    return 0;
}

/* diagnostics — number of windows L2 registered (0 = not computed yet, 1 = sequential, K = sliced) */
static int g_l2_nwin = 0;

/* ── Intra-node IPC exchange payload ───────────────────────────────────────────── */
typedef struct {
    uint8_t mem_handle[64];    /* cudaIpcMemHandle_t (recvbuf)   */
    char    sem_name[96];      /* POSIX shm name (IPC semaphore) */
} intra_share_t;

/* ── Inter-node IB exchange payload ────────────────────────────────────────────── */
/* Pipelining scatters the L2 window into K pieces, so a list of windows is
 * exchanged rather than a single one.  The sequential schedule has K=1, and
 * win[0] is then the single window. */
#define MAX_WIN 16

typedef struct {
    uint64_t raddr;            /* DMA address of the window's MR   */
    uint64_t virt;             /* GPU virtual address of the window */
    uint64_t len;              /* window length (bytes)            */
    uint32_t rkey;
    uint32_t _pad;
} win_share_t;

typedef struct {
    /* QP connection info.  Holds lid/gid/QPN/PSN, and when there are several
     * QPs per peer pair (KCCL_IB_QPS_PER_CONN) the QPN/PSN list as well.
     * ib_plugin_pre_create_qps() fills the whole structure. */
    ib_qp_connect_t qp;
    int32_t  nwin;             /* number of registered windows (must match on both sides) */
    uint32_t _pad;
    win_share_t win[MAX_WIN];
    uint64_t recv_base;        /* GPU virtual address of the whole recvbuf */
    kccl_semaphore_t sem;      /* IB semaphore handle (pointer value exchanged as-is) */
} inter_share_t;

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    g_wrank = world_rank;

    size_t nelem  = argc > 1 ? (size_t)atoll(argv[1]) : 1048576;
    int    iters  = argc > 2 ? atoi(argv[2])          : 50;
    int    warmup = argc > 3 ? atoi(argv[3])          : 15;
    const char* ib_dev = getenv("KCCL_IB_DEV") ? getenv("KCCL_IB_DEV") : "mlx5_0";

    if (world_size != 8) {
        if (world_rank == 0)
            fprintf(stderr, "[ERROR] this benchmark requires exactly 8 ranks (2 nodes x 4 GPUs), got %d\n",
                    world_size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const int node_rank  = world_rank / GPUS_PER_NODE;   /* 0 or 1 */
    const int local_rank = world_rank % GPUS_PER_NODE;   /* 0..3     */
    const int peer_node  = 1 - node_rank;
    const int g0 = local_rank % CLIQUE;                  /* index within clique */
    const int g1 = local_rank / CLIQUE;                  /* clique id */

    CUDA_CHECK(cudaSetDevice(local_rank));

    const size_t nbytes = nelem * sizeof(float);

    /* ── Intra-node / inter-node MPI sub-communicators ─────────────────────────── */
    MPI_Comm node_comm, l0_comm, l1_comm, l2_comm;
    MPI_Comm_split(MPI_COMM_WORLD, node_rank, local_rank, &node_comm);
    /* L0: same node + same clique */
    MPI_Comm_split(MPI_COMM_WORLD, node_rank * 16 + g1, g0, &l0_comm);
    /* L1: same node + same index within clique */
    MPI_Comm_split(MPI_COMM_WORLD, node_rank * 16 + 8 + g0, g1, &l1_comm);
    /* L1 is the proxy level — only group index 0 (g1 == 0, i.e.
     * local_rank < CLIQUE) uses IB directly.  This cuts the concurrent IB
     * flows per node from 4 to 2 (single HCA: 2 concurrent GPUs 24 GB/s,
     * 4 concurrent GPUs 7.7 GB/s).
     * With KCCL_HIER_PROXY=0 all four GPUs take part in L2. */
    const int proxy_on = use_proxy();
    if (!proxy_on) g_level_flags[1] = KCCL_HIER_LEVEL_RS_AG;
    const int is_proxy = proxy_on ? (g1 == 0) : 1;

    /* L2: inter-node — proxies only.  Non-proxies receive MPI_COMM_NULL. */
    MPI_Comm_split(MPI_COMM_WORLD,
                   is_proxy ? (100 + local_rank) : MPI_UNDEFINED,
                   node_rank, &l2_comm);

    /* ── Buffers ────────────────────────────────────────────────────────────── */
    float *d_send = NULL, *d_recv = NULL, *d_work = NULL;
    CUDA_CHECK(cudaMalloc(&d_send, nbytes));
    CUDA_CHECK(cudaMalloc(&d_recv, nbytes));
    CUDA_CHECK(cudaMalloc(&d_work, nbytes));
    CUDA_CHECK(cudaMemset(d_recv, 0, nbytes));
    {
        float* h = (float*)malloc(nbytes);
        for (size_t i = 0; i < nelem; i++) h[i] = (float)(world_rank + 1);
        CUDA_CHECK(cudaMemcpy(d_send, h, nbytes, cudaMemcpyHostToDevice));
        free(h);
    }

    /* ── Plugins ────────────────────────────────────────────────────────── */
    KCHECK(kccl_init(NULL));
    kccl_plugin_ops_t* gpu_ops = NULL;
    KCHECK(kccl_plugin_load("libkccl_plugin_gpu.so", &gpu_ops));
    kccl_plugin_ops_t* ib_ops = kccl_plugin_register();   /* IB: statically linked */
    if (!ib_ops) { fprintf(stderr, "[r%d] IB plugin register failed\n", world_rank);
                   MPI_Abort(MPI_COMM_WORLD, 1); }
    KCHECK(ib_ops->init(NULL));
    KCHECK(ib_plugin_init_ib(ib_dev, 1));

    kccl_comm_t lvl[NLEVELS];

    /* ═══ L0 / L1 : intra-node, CUDA IPC ═══════════════════════════════════ */
    for (int l = 0; l < 2; l++) {
        MPI_Comm gcomm = (l == 0) ? l0_comm : l1_comm;
        const int size   = CLIQUE;
        const int my_idx = (l == 0) ? g0 : g1;

        kccl_config_t cfg = {};
        cfg.device_type         = KCCL_DEVICE_GPU;
        cfg.device_id           = local_rank;
        cfg.preferred_transport = KCCL_TRANSPORT_INTRA_NODE;
        cfg.max_buffer_size     = nbytes;
        KCHECK(kccl_comm_create(&lvl[l], size, my_idx, gpu_ops, &cfg));

        /* rank → device: in a sub-communicator rank != device */
        for (int i = 0; i < size; i++) {
            int dev = (l == 0) ? (g1 * CLIQUE + i)   /* within clique */
                               : (i  * CLIQUE + g0); /* across cliques */
            KCHECK(kccl_comm_set_rank_device(lvl[l], i, dev));
        }

        /* IPC semaphore: unique name per process */
        char sem_name[96];
        snprintf(sem_name, sizeof(sem_name), "/kccl_topo_l%d_w%d_p%d",
                 l, world_rank, (int)getpid());
        KCHECK(kccl_comm_setup_ipc_sem(lvl[l], sem_name));

        intra_share_t mine; memset(&mine, 0, sizeof(mine));
        KCHECK(gpu_ops->mem_ipc_export(d_recv, mine.mem_handle));
        snprintf(mine.sem_name, sizeof(mine.sem_name), "%s", sem_name);

        intra_share_t all[CLIQUE];
        MPI_Allgather(&mine, sizeof(mine), MPI_BYTE,
                      all,   sizeof(mine), MPI_BYTE, gcomm);

        for (int p = 0; p < size; p++) {
            if (p == my_idx) continue;
            void* peer_ptr = NULL;
            KCHECK(gpu_ops->mem_ipc_import(all[p].mem_handle, &peer_ptr));
            KCHECK(kccl_comm_register_peer_buf(lvl[l], p, peer_ptr, nbytes));
            KCHECK(kccl_comm_open_peer_ipc_sem(lvl[l], p, all[p].sem_name));
        }
        KCHECK(kccl_comm_setup_p2p_channels(lvl[l]));
    }

    /* ═══ L2 : inter-node, IB GPUDirect RDMA — proxies only ═══════════════════ */
    if (!is_proxy) {
        /* Non-proxies do not take part in L2 at all.  They create neither QPs
         * nor MRs, which saves BAR1 and avoids HCA contention.  This only
         * fills the array slot. */
        kccl_config_t cfg = {};
        cfg.device_type         = KCCL_DEVICE_GPU;
        cfg.device_id           = local_rank;
        cfg.preferred_transport = KCCL_TRANSPORT_INTER_NODE;
        cfg.max_buffer_size     = 4096;
        KCHECK(kccl_comm_create(&lvl[2], 2, node_rank, ib_ops, &cfg));
    } else {
        /* BAR1 budget.
         *
         * The RTX A5000 has only 256 MiB of BAR1, so ibv_reg_mr on a whole
         * 128 MB recvbuf plus a 128 MB accumulator fails (KCCL_ERR_TRANSPORT).
         * L2 only touches the 1/(n0·n1) region left by the reduce-scatter of
         * the two preceding levels, so only that window is registered.
         *
         * The IB plugin also registers the communicator's internal scratch,
         * so max_buffer_size must be limited to the window size as well. */
        /* With the proxy on, L1 does not shrink the range, so the L2 window is
         * S/CLIQUE; with the proxy off, L1 also reduce-scatters, giving
         * S/(CLIQUE·CLIQUE). */
        const size_t win_hint = proxy_on ? (nbytes / CLIQUE)
                                         : (nbytes / (CLIQUE * CLIQUE));

        kccl_config_t cfg = {};
        cfg.device_type         = KCCL_DEVICE_GPU;  /* buffers live in GPU memory */
        cfg.device_id           = local_rank;
        cfg.preferred_transport = KCCL_TRANSPORT_INTER_NODE;
        /* This communicator's scratch is unused (work is passed directly).
         * The IB plugin registers the scratch as an MR too, so keep it
         * minimal to save BAR1. */
        cfg.max_buffer_size     = 1u << 20;
        KCHECK(kccl_comm_create(&lvl[2], 2, node_rank, ib_ops, &cfg));

        /* Registration range — every window this level actually touches.
         * (All three levels must exist before this rank's windows can be
         * computed.)
         *
         * The sequential schedule yields a single window; level-selective
         * pipelining yields K windows, one per slice.  In both cases the
         * registered total is nbytes/(n0·n1), which fits in BAR1 even at
         * 128 MB, unlike registering the whole buffer (2·nbytes). */
        size_t woff[MAX_WIN], wlen[MAX_WIN];
        int nwin = 0;
        KCHECK(kccl_allreduce_hier_level_windows(lvl, g_level_flags, NLEVELS, 2,
                                                 nelem, KCCL_DTYPE_FLOAT32,
                                                 woff, wlen, MAX_WIN, &nwin));
        g_l2_nwin = nwin;

        size_t reg_total = 0;
        for (int w = 0; w < nwin; w++) {
            if (wlen[w] > win_hint) {
                fprintf(stderr, "[r%d] L2 window[%d] (%zu) > expected (%zu)\n",
                        world_rank, w, wlen[w], win_hint);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            reg_total += wlen[w];
        }
        /* recv and work are both registered, hence x2. */
        if (2 * reg_total > BAR1_MR_BUDGET) {
            if (world_rank == 0)
                fprintf(stderr,
                    "[ERROR] registering %d window(s) totalling %zu MB for both "
                    "recv/work needs %zu MB, exceeding the BAR1 budget of %u MB.\n",
                    nwin, reg_total >> 20, (2 * reg_total) >> 20,
                    BAR1_MR_BUDGET >> 20);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        inter_share_t mine; memset(&mine, 0, sizeof(mine));
        mine.nwin = nwin;
        for (int w = 0; w < nwin; w++) {
            kccl_memory_t rm = NULL, wm = NULL;
            KCHECK(ib_ops->mem_register(&rm, (char*)d_recv + woff[w], wlen[w],
                                        KCCL_MEM_DEVICE));
            KCHECK(ib_ops->mem_register(&wm, (char*)d_work + woff[w], wlen[w],
                                        KCCL_MEM_DEVICE));
            uint64_t ra; uint32_t rk;
            KCHECK(ib_plugin_get_mr_info(rm, &ra, &rk));
            mine.win[w].raddr = ra;
            mine.win[w].rkey  = rk;
            mine.win[w].virt  = (uint64_t)(uintptr_t)((char*)d_recv + woff[w]);
            mine.win[w].len   = wlen[w];
        }

        /* Open KCCL_IB_QPS_PER_CONN QPs and fill the exchange structure
         * (default 1, i.e. a single QP exactly as ib_plugin_pre_create_qp()
         * creates). */
        KCHECK(ib_plugin_pre_create_qps(peer_node, &mine.qp));

        kccl_semaphore_t my_sem;
        KCHECK(kccl_comm_get_own_sem(lvl[2], &my_sem));
        KCHECK(ib_plugin_set_sem_rank(my_sem, node_rank));

        mine.recv_base = (uint64_t)(uintptr_t)d_recv;
        mine.sem       = my_sem;

        inter_share_t all[2];
        MPI_Allgather(&mine, sizeof(mine), MPI_BYTE,
                      all,   sizeof(mine), MPI_BYTE, l2_comm);

        const inter_share_t* pr = &all[peer_node];
        KCHECK(ib_plugin_set_peer_qp(peer_node, &pr->qp));

        /* ib_put looks up the window containing the destination and folds it
         * to raddr + (remote_ptr - virt).  With one window this is the plain
         * single-window computation; with several, a different rkey is
         * selected per slice.
         *
         * Window i is computed as the same range on both sides, so only the
         * order has to match.  If that assumption breaks, abort here rather
         * than silently producing wrong results. */
        if (pr->nwin != mine.nwin) {
            fprintf(stderr, "[r%d] window count mismatch: mine %d, peer %d\n",
                    world_rank, mine.nwin, pr->nwin);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        KCHECK(ib_plugin_clear_peer_rbuf_windows(peer_node));
        for (int w = 0; w < pr->nwin; w++) {
            if (pr->win[w].len != mine.win[w].len ||
                (pr->win[w].virt - pr->recv_base) !=
                (mine.win[w].virt - mine.recv_base)) {
                fprintf(stderr,
                        "[r%d] window[%d] range mismatch: mine off=%llu len=%llu, "
                        "peer off=%llu len=%llu\n", world_rank, w,
                        (unsigned long long)(mine.win[w].virt - mine.recv_base),
                        (unsigned long long)mine.win[w].len,
                        (unsigned long long)(pr->win[w].virt - pr->recv_base),
                        (unsigned long long)pr->win[w].len);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            KCHECK(ib_plugin_add_peer_rbuf_window(
                       peer_node, (void*)(uintptr_t)pr->win[w].virt,
                       (size_t)pr->win[w].len,
                       pr->win[w].raddr, pr->win[w].rkey));
        }
        /* peer_bufs is the base of the whole buffer — the ring PUTs at absolute offsets. */
        KCHECK(kccl_comm_register_peer_buf(lvl[2], peer_node,
                                           (void*)(uintptr_t)pr->recv_base, nbytes));
        KCHECK(kccl_comm_set_peer_sem(lvl[2], peer_node, pr->sem));
        KCHECK(kccl_comm_setup_p2p_channels(lvl[2]));
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (world_rank == 0) {
        printf("\n=== KCCL 3-level hierarchical AllReduce (inter-node) ===\n");
        printf("  ranks : %d  (2 nodes x %d GPU)\n", world_size, GPUS_PER_NODE);
        printf("  levels: L0 NVLink(%d) x L1 cross(%d) x L2 IB(2)\n", CLIQUE, CLIQUE);
        printf("  nelem : %zu (%.2f MB)  iters=%d warmup=%d\n",
               nelem, (double)nbytes / 1048576.0, iters, warmup);
        printf("  L2 MR : %d window(s), per-window MR%s\n", g_l2_nwin,
               g_l2_nwin > 1 ? " (sliced schedule)" : " (sequential)");
        /* Recorded in the run log — the sweep script validates the tag from this line. */
        printf("  L2 QP : %d per peer pair\n\n", ib_plugin_qps_per_conn());
        fflush(stdout);
    }

    /* ── Warmup ── */
    for (int i = 0; i < warmup; i++) {
        KCHECK(kccl_allreduce_hier(d_send, d_recv, d_work, nelem,
                                   KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                                   lvl, g_level_flags, NLEVELS, NULL));
        MPI_Barrier(MPI_COMM_WORLD);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    kccl_hier_profile_reset();   /* exclude warmup from the profile */

    /* ── Measurement: time each rank and take the worst via MPI_MAX ── */
    double t0 = MPI_Wtime();
    for (int i = 0; i < iters; i++) {
        KCHECK(kccl_allreduce_hier(d_send, d_recv, d_work, nelem,
                                   KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                                   lvl, g_level_flags, NLEVELS, NULL));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double my_us = (MPI_Wtime() - t0) * 1e6 / iters;

    double max_us = 0.0;
    MPI_Allreduce(&my_us, &max_us, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    /* ── Correctness: every rank, every offset ── */
    float expected = (float)(world_size * (world_size + 1) / 2);
    int   ok = 1;
    {
        float* h = (float*)malloc(nbytes);
        CUDA_CHECK(cudaMemcpy(h, d_recv, nbytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < nelem; i++) {
            if (fabsf(h[i] - expected) > 1e-2f) {
                fprintf(stderr, "[MISMATCH] rank=%d idx=%zu got=%.3f want=%.3f\n",
                        world_rank, i, h[i], expected);
                ok = 0; break;
            }
        }
        free(h);
    }
    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    if (world_rank == 0) {
        double algo = (double)nbytes / max_us / 1e3;
        double bus  = algo * 2.0 * (world_size - 1) / world_size;
        printf("  Avg latency  : %.2f us\n", max_us);
        printf("  AlgoBW       : %.2f GB/s\n", algo);
        printf("  BusBW        : %.2f GB/s\n", bus);
        printf("  AllReduce SUM (expected=%.0f): %s\n\n",
               expected, all_ok ? "[PASS]" : "[FAIL]");
        fflush(stdout);
    }

    /* ── Per-level breakdown (when KCCL_HIER_PROFILE=1) ── */
    if (getenv("KCCL_HIER_PROFILE")) {
        kccl_hier_prof_t p;
        kccl_hier_profile_get(&p);
        const double n = (p.calls > 0) ? (double)p.calls : 1.0;

        /* Gather per-rank values with MPI_MAX to see the critical path. */
        double mine[3 * NLEVELS + 2], worst[3 * NLEVELS + 2];
        for (int l = 0; l < NLEVELS; l++) {
            mine[l]                = p.rs_us[l]  / n;
            mine[NLEVELS + l]      = p.ag_us[l]  / n;
            mine[2 * NLEVELS + l]  = p.bar_us[l] / n;
        }
        mine[3 * NLEVELS]     = p.copy_us / n;
        mine[3 * NLEVELS + 1] = p.seed_us / n;
        MPI_Reduce(mine, worst, 3 * NLEVELS + 2, MPI_DOUBLE, MPI_MAX, 0,
                   MPI_COMM_WORLD);

        if (world_rank == 0) {
            static const char* lname[NLEVELS] = { "L0 NVLink", "L1 cross", "L2 IB" };
            double sum = 0.0;
            printf("  ── per-level breakdown (us/call, MPI_MAX across ranks) ──\n");
            printf("  %-12s %10s %10s %10s\n", "level", "barrier", "RS", "AG");
            for (int l = 0; l < NLEVELS; l++) {
                printf("  %-12s %10.1f %10.1f %10.1f\n", lname[l],
                       worst[2 * NLEVELS + l], worst[l], worst[NLEVELS + l]);
                sum += worst[2 * NLEVELS + l] + worst[l] + worst[NLEVELS + l];
            }
            printf("  %-12s %10s %10.1f %10s\n", "copy in",  "", worst[3 * NLEVELS],     "");
            printf("  %-12s %10s %10.1f %10s\n", "seed out", "", worst[3 * NLEVELS + 1], "");
            sum += worst[3 * NLEVELS] + worst[3 * NLEVELS + 1];
            printf("  %-12s %10s %10.1f  (total %.1f)\n\n",
                   "sum", "", sum, max_us);
            fflush(stdout);
        }
    }

    for (int l = 0; l < NLEVELS; l++) kccl_comm_destroy(lvl[l]);
    cudaFree(d_send); cudaFree(d_recv); cudaFree(d_work);
    MPI_Finalize();
    return all_ok ? 0 : 1;
}
