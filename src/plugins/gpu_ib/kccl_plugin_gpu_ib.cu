/**
 * kccl_plugin_gpu_ib.cu — KCCL GPU plugin, inter-node GPUDirect RDMA transport
 * GPUDirect RDMA (RC QP) + CUDA reduce kernel
 *
 * Requirements:
 *   - libibverbs  (sudo apt install libibverbs-dev)
 *   - nvidia-peermem kernel module loaded:
 *       sudo modprobe nvidia-peermem
 *   - ConnectX-6 / Mellanox IB HCA
 *
 * Implementation of the 8 primitives:
 *   put    → RDMA_WRITE  (data transfer)
 *   signal → RDMA_WRITE_WITH_IMM len=0 (completion notification)
 *   wait   → rcq polling
 *   reduce → CUDA kernel (element-wise add on the GPU)
 *   get    → RDMA_READ
 *   read/write → offset-based RDMA_READ/WRITE
 *   broadcast → put to all peers
 */

#include <infiniband/verbs.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <stdint.h>
#include <atomic>
#include <pthread.h>
#include <arpa/inet.h>   /* htonl / ntohl */
#include <time.h>

#include "kccl/kccl.h"
#include "kccl_plugin_gpu_ib_internal.h"

/* =========================================================================
 * Convenience macros
 * ========================================================================= */

#define IB_CHECK(expr) do {                                         \
    int _rc = (expr);                                               \
    if (_rc) { fprintf(stderr, "[ib] %s:%d error %d\n",            \
                       __FILE__, __LINE__, _rc);                    \
               return KCCL_ERR_TRANSPORT; }                        \
} while(0)

#define CUDA_CHECK(expr) do {                                       \
    cudaError_t _e = (expr);                                        \
    if (_e != cudaSuccess) {                                        \
        fprintf(stderr, "[ib] CUDA %s at %s:%d\n",                 \
                cudaGetErrorString(_e), __FILE__, __LINE__);        \
        return KCCL_ERR_TRANSPORT;                                  \
    }                                                               \
} while(0)

/* =========================================================================
 * Internal structure definitions (backing the opaque handles)
 * ========================================================================= */

struct kccl_memory_s {
    void*          ptr;         /* first field: kccl_comm_create reads *(void**)handle */
    struct ibv_mr* mr;
    size_t         size;
    int            cuda_alloc;  /* 1: allocated with cudaMalloc */
};

struct kccl_channel_s {
    struct ibv_qp* qp;         /* qpv[0] — used by the single-QP path */
    struct ibv_cq* scq;        /* send CQ (scqv[0]) */
    int            peer_rank;
    /* peer remote buffer (used by put/get) */
    uint64_t       peer_raddr; /* DMA address */
    uint32_t       peer_rkey;
    void*          peer_virt;  /* GPU virtual address base */
    /* Our rank — signal() carries it in imm_data and the receiver
     * accumulates into g_sig_recv[sender rank]. */
    int            local_rank;

    /* Last local MR put()/get() resolved on this channel; see find_lkey_ch().
     * Lives here rather than in thread-local storage because TLS in a shared
     * library costs a __tls_get_addr call per access. */
    uint64_t       lk_gen;
    const char*    lk_base;
    size_t         lk_size;
    uint32_t       lk_lkey;

    /* ── Multiple QPs per peer pair (KCCL_IB_QPS_PER_CONN > 1) ───────────
     * When nqp == 1 only [0] is filled below and put/signal take the
     * single-QP path above unchanged. */
    int            nqp;
    struct ibv_qp* qpv [IB_MAX_QP_PER_CONN];
    struct ibv_cq* scqv[IB_MAX_QP_PER_CONN];
    /* Per-QP count of unsignaled WRs left by put().  signal() posts one
     * signaled imm per QP, and its completion retires all earlier WRs on
     * the same QP.  With a single QP only [0] is used. */
    int            unsig_v[IB_MAX_QP_PER_CONN];
};

/* Cap that keeps the SQ from filling up when put() is not followed by signal() */
#define IB_MAX_UNSIGNALED 16

/* ── QPs per peer pair ─────────────────────────────────────────────────────
 *
 * A QP is a single ordered flow inside the HCA, so when one large RDMA_WRITE
 * cannot fill the pipeline, the remaining bandwidth is only reachable through
 * other QPs.  Opening several QPs per peer pair and striping one transfer
 * across them is the standard remedy (the same idea as NCCL's
 * NCCL_IB_QPS_PER_CONNECTION) and the first lever against this plugin's
 * ~63% inter-node line rate.
 *
 * Default 1 = the plain single-QP code path.  Multi-QP is opt-in so the
 * default behaviour stays the well-characterised one. */
static int ib_qps_per_conn_cached = -1;

int ib_plugin_qps_per_conn(void)
{
    if (ib_qps_per_conn_cached < 0) {
        const char* e = getenv("KCCL_IB_QPS_PER_CONN");
        long n = (e && *e) ? strtol(e, NULL, 10) : 1;
        if (n < 1) n = 1;
        if (n > IB_MAX_QP_PER_CONN) {
            fprintf(stderr, "[ib] KCCL_IB_QPS_PER_CONN=%ld exceeds the cap %d, clamping\n",
                    n, IB_MAX_QP_PER_CONN);
            n = IB_MAX_QP_PER_CONN;
        }
        ib_qps_per_conn_cached = (int)n;
    }
    return ib_qps_per_conn_cached;
}

/* Stripe threshold — a put smaller than this goes over a single QP.
 *
 * Splitting a transfer that has nothing to split only adds CQE and post cost
 * for no gain, and the 256 KiB–1 MiB range is where the single-QP path
 * already performs best, so it must be protected.  Default 64 KiB,
 * tunable via KCCL_IB_QP_STRIPE_MIN_KIB. */
static size_t ib_qp_stripe_min(void)
{
    static long v = -1;
    if (v < 0) {
        const char* e = getenv("KCCL_IB_QP_STRIPE_MIN_KIB");
        v = (e && *e) ? strtol(e, NULL, 10) : 64;
        if (v < 1) v = 1;
    }
    return (size_t)v << 10;
}

/* Whether ib_reduce() left a kernel running asynchronously — ib_put() checks
 * this before the DMA.  Work left by other plugins is flushed by the framework
 * at level boundaries (level_handoff_flush in kccl_collectives.c), so it need
 * not be tracked here. */
static __thread int tl_ib_kernel_pending
    __attribute__((tls_model("initial-exec"))) = 0;

/* Device sync ahead of ib_put() — on by default.
 *
 * With KCCL_IB_PUT_SYNC=0 only our own reduce kernel is waited for.  Since the
 * framework flushes at level boundaries (level_handoff_flush) that should
 * logically suffice, **but measurements say otherwise**: with the sync off,
 * the 16 MB sequential path produced a wrong result in 1 of 12 runs (got=46
 * want=36 — the remote node's partial sum added twice).  Some ordering
 * dependency is not covered by the boundary flush and has not been isolated.
 *
 * There is also no incentive to turn it off.  The motivation for removing the
 * sync was inter-level pipelining, but measurements show the pipeline itself
 * is slower than the sequential schedule (64 MB: 16.1 → 12.7 GB/s).  The L2
 * IB path reaches the HCA over PCIe and the L1 cross-clique path uses the same
 * PCIe, so the two stages have no bandwidth to overlap — unlike the
 * intra-node case where NVLink and PCIe are independent.
 *
 * Hence 0 is kept for experimentation only. */
static int ib_put_sync_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("KCCL_IB_PUT_SYNC");
        v = (e && *e && *e == '0') ? 0 : 1;
    }
    return v;
}

struct kccl_semaphore_s {
    std::atomic<uint64_t> received;  /* cumulative count of received signals */
    int              my_rank;
};

struct kccl_stream_s {
    cudaStream_t cs;
};

/* =========================================================================
 * Global IB state
 * ========================================================================= */

#define MAX_RANKS    32
#define MAX_MR       128
#define PRE_RECV_N   512
#define MAX_SEND_WR  1024
#define MAX_RECV_WR  1024

typedef struct {
    void*          base;
    size_t         size;
    struct ibv_mr* mr;
} mr_slot_t;

static struct {
    struct ibv_context* ctx;
    struct ibv_pd*      pd;
    struct ibv_cq*      rcq;   /* global receive CQ (shared by all QPs) */
    int                 port;
    uint16_t            lid;
    uint8_t             gid[16];
} g_ib;

/* MR table: GPU ptr → lkey lookup */
static mr_slot_t       g_mr[MAX_MR];
static int             g_mr_n;
static pthread_mutex_t g_mr_lock = PTHREAD_MUTEX_INITIALIZER;

/* Bumped (under g_mr_lock) whenever g_mr changes; a thread's cached lookup is
 * valid only while the generation it was filled under is still current. */
static std::atomic<uint64_t> g_mr_gen{1};


/* Received signal counters (per rank) */
static std::atomic<uint64_t> g_sig_recv[MAX_RANKS];

/* Serializes concurrent rcq polling */
static pthread_mutex_t  g_rcq_lock = PTHREAD_MUTEX_INITIALIZER;

/* Pre-created QPs / SCQs.  g_nqp[r] per peer pair (default 1) — [0] is the
 * single QP.  QP i pairs with the peer's QP i. */
static struct ibv_qp*  g_qp [MAX_RANKS][IB_MAX_QP_PER_CONN];
static struct ibv_cq*  g_scq[MAX_RANKS][IB_MAX_QP_PER_CONN];
static uint32_t        g_psn[MAX_RANKS][IB_MAX_QP_PER_CONN];  /* local initial PSN */
static int             g_nqp[MAX_RANKS];

/* Peer QP connection info */
static ib_qp_connect_t g_peer_qp [MAX_RANKS];
static int             g_peer_qp_set[MAX_RANKS];

/* Peer remote buffer info */
static uint64_t  g_peer_raddr[MAX_RANKS];
static uint32_t  g_peer_rkey [MAX_RANKS];
static void*     g_peer_virt [MAX_RANKS];
static int       g_peer_rbuf_set[MAX_RANKS];

/* Peer remote buffer — multiple windows.
 *
 * In the sequential schedule a level touches a single contiguous region, so
 * the single (raddr, rkey, virt) above suffices.  Level-selective pipelining
 * splits the buffer into K pieces and runs the level once per piece, so the
 * same level touches K strided windows.  Each window has its own MR and thus
 * its own rkey, so computing the destination first has to resolve "which
 * window".
 *
 * Window i is computed identically on both ranks
 * (kccl_allreduce_hier_level_windows), so the exchange only has to preserve
 * order and no separate agreement protocol is needed.
 *
 * When g_peer_nwin[r] == 0 the single-window path above is used unchanged,
 * so the sequential schedule is unaffected. */
#define MAX_PEER_WIN 32

typedef struct {
    uint64_t virt;    /* peer virtual address (window start) */
    uint64_t len;     /* window length (bytes)               */
    uint64_t raddr;   /* DMA address of that window's MR     */
    uint32_t rkey;
} peer_win_t;

static peer_win_t g_peer_win [MAX_RANKS][MAX_PEER_WIN];
static int        g_peer_nwin[MAX_RANKS];

/* Find the window containing remote_ptr and resolve it to (raddr, rkey).
 * With an empty window list, use the single-window path. */
static inline int peer_target(int peer_rank, const void* remote_ptr,
                              uint64_t* raddr_out, uint32_t* rkey_out)
{
    const int nw = g_peer_nwin[peer_rank];
    if (nw <= 0) {
        ptrdiff_t off = (const char*)remote_ptr - (const char*)g_peer_virt[peer_rank];
        *raddr_out = g_peer_raddr[peer_rank] + (uint64_t)off;
        *rkey_out  = g_peer_rkey [peer_rank];
        return 1;
    }
    const uint64_t p = (uint64_t)(uintptr_t)remote_ptr;
    for (int i = 0; i < nw; i++) {
        const peer_win_t* w = &g_peer_win[peer_rank][i];
        if (p >= w->virt && p < w->virt + w->len) {
            *raddr_out = w->raddr + (p - w->virt);
            *rkey_out  = w->rkey;
            return 1;
        }
    }
    /* Never write silently to the wrong place — an unregistered destination is a bug. */
    fprintf(stderr,
            "[ib] put/get: peer %d has no registered window containing "
            "remote_ptr %p (%d windows).  Per-piece MR registration is out of "
            "sync with the schedule.\n",
            peer_rank, remote_ptr, nw);
    for (int i = 0; i < nw; i++)
        fprintf(stderr, "[ib]   win[%d] virt=0x%llx len=%llu\n", i,
                (unsigned long long)g_peer_win[peer_rank][i].virt,
                (unsigned long long)g_peer_win[peer_rank][i].len);
    return 0;
}

/* dummy buffer (for pre-posted RECV WRs) */
static uint8_t         g_dummy[8];
static struct ibv_mr*  g_dummy_mr;

/* =========================================================================
 * CUDA Kernels
 * ========================================================================= */

/* Fence kernel that guarantees GPU L2 cache coherence after GPUDirect RDMA */
__global__ static void k_system_fence(void) { __threadfence_system(); }

/*
 * The system-scope fence that guards against reading an RDMA-written buffer
 * through a stale cache line is issued ONCE, by k_system_fence above, on the
 * same stream just ahead of the add — not once per thread inside the add
 * kernel.
 *
 * A per-thread fence is the single largest cost on the inter-node path.
 * Measured with tests/bench_fence_reduce.cu on an RTX A5000, 32 MB / f32:
 *
 *     fence in every thread   2941.7 us      34 GB/s
 *     plain add                149.0 us     676 GB/s
 *     fence-once + plain add   151.0 us     667 GB/s
 *
 * That is 2.8 ms of pure overhead per 32 MB reduce, enough to make the L2
 * ReduceScatter (6.8 ms) twice as slow as the L2 AllGather (3.3 ms) despite
 * moving the same bytes — AG has no reduce.  Ordering is preserved: the fence
 * kernel precedes the add on the stream, so it is still in the dependency
 * chain, while the 8 M redundant per-thread copies are not needed.
 */
__global__ static void k_add_f32(float* __restrict__ dst,
                                  const float* __restrict__ src,
                                  size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ static void k_add_f16(__half* __restrict__ dst,
                                  const __half* __restrict__ src,
                                  size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __hadd(dst[i], src[i]);
}

__global__ static void k_add_bf16(__nv_bfloat16* __restrict__ dst,
                                   const __nv_bfloat16* __restrict__ src,
                                   size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __hadd(dst[i], src[i]);
}

static void gpu_add(kccl_dtype_t dt, void* dst, const void* src,
                    size_t n, cudaStream_t s)
{
    int tpb = 256;
    int blk = (int)((n + tpb - 1) / tpb);
    /* One system fence for the whole reduce, ordered ahead of it by the stream. */
    k_system_fence<<<1, 1, 0, s>>>();
    switch (dt) {
    case KCCL_DTYPE_FLOAT32:
        k_add_f32 <<<blk, tpb, 0, s>>>((float*)dst, (const float*)src, n);
        break;
    case KCCL_DTYPE_FLOAT16:
        k_add_f16 <<<blk, tpb, 0, s>>>((__half*)dst, (const __half*)src, n);
        break;
    case KCCL_DTYPE_BFLOAT16:
        k_add_bf16<<<blk, tpb, 0, s>>>((__nv_bfloat16*)dst, (const __nv_bfloat16*)src, n);
        break;
    default:
        /* Integer types: no CPU fallback, silently ignored (to be added) */
        break;
    }
}

/* =========================================================================
 * Internal utilities
 * ========================================================================= */

/* Table lookup under the lock.  Optionally reports the MR's extent and the
 * table generation it was found under, so a caller can cache the result. */
static uint32_t find_lkey_slow(const void* ptr, const char** base_out,
                               size_t* size_out, uint64_t* gen_out)
{
    const char* p = (const char*)ptr;
    pthread_mutex_lock(&g_mr_lock);
    for (int i = 0; i < g_mr_n; i++) {
        if (p >= (char*)g_mr[i].base &&
            p <  (char*)g_mr[i].base + g_mr[i].size) {
            uint32_t lk = g_mr[i].mr->lkey;
            if (base_out) *base_out = (const char*)g_mr[i].base;
            if (size_out) *size_out = g_mr[i].size;
            if (gen_out)  *gen_out  = g_mr_gen.load(std::memory_order_relaxed);
            pthread_mutex_unlock(&g_mr_lock);
            return lk;
        }
    }
    pthread_mutex_unlock(&g_mr_lock);
    return 0;
}

static uint32_t find_lkey(const void* ptr)
{
    return find_lkey_slow(ptr, NULL, NULL, NULL);
}

/* find_lkey() with a one-entry cache on the channel.  A collective issues
 * every put() of a step from the same registered buffer, so this hits on all
 * but the first call and keeps the global lock and the table scan off the
 * per-put path -- on a 1 KB write they cost several percent of the transfer.
 * The entry is valid only while the MR table generation is unchanged. */
static inline uint32_t find_lkey_ch(struct kccl_channel_s* c, const void* ptr)
{
    const char* p = (const char*)ptr;
    if (c->lk_gen == g_mr_gen.load(std::memory_order_acquire) &&
        p >= c->lk_base && p < c->lk_base + c->lk_size)
        return c->lk_lkey;
    const char* base; size_t size; uint64_t gen;
    uint32_t lk = find_lkey_slow(ptr, &base, &size, &gen);
    if (lk) { c->lk_gen = gen; c->lk_base = base; c->lk_size = size; c->lk_lkey = lk; }
    return lk;
}

static kccl_result_t poll_scq_one(struct ibv_cq* scq)
{
    struct ibv_wc wc;
    int n;
    struct timespec deadline;
    clock_gettime(CLOCK_MONOTONIC, &deadline);
    deadline.tv_sec += 30;  /* 30 s timeout */

    do {
        n = ibv_poll_cq(scq, 1, &wc);
        if (n == 0) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (now.tv_sec > deadline.tv_sec) {
                fprintf(stderr, "[ib] SCQ poll timeout\n");
                return KCCL_ERR_TIMEOUT;
            }
        }
    } while (n == 0);

    if (n < 0 || wc.status != IBV_WC_SUCCESS) {
        fprintf(stderr, "[ib] SCQ error: %s\n",
                n < 0 ? "poll failed" : ibv_wc_status_str(wc.status));
        return KCCL_ERR_TRANSPORT;
    }
    return KCCL_SUCCESS;
}

/* wr_id carries both "which peer" and "which QP".  With multiple QPs an imm
 * arrives per QP (ib_signal), so completion handling must know which QP to
 * re-post the RECV WR on — the peer alone is not enough.  MAX_RANKS is 32,
 * so the low 8 bits suffice. */
#define RECV_WRID(peer, qi)   (((uint64_t)(uint32_t)(qi) << 8) | (uint32_t)(peer))
#define RECV_WRID_PEER(id)    ((int)((id) & 0xff))
#define RECV_WRID_QP(id)      ((int)(((id) >> 8) & 0xff))

static kccl_result_t post_recv_wr(struct ibv_qp* qp, int peer_rank, int qp_idx,
                                  int n)
{
    struct ibv_recv_wr rwr = {0};
    struct ibv_sge sge = {0};

    if (g_dummy_mr) {
        sge.addr   = (uint64_t)g_dummy;
        sge.length = sizeof(g_dummy);
        sge.lkey   = g_dummy_mr->lkey;
        rwr.sg_list = &sge;
        rwr.num_sge = 1;
    }
    rwr.wr_id = RECV_WRID(peer_rank, qp_idx);

    for (int i = 0; i < n; i++) {
        struct ibv_recv_wr* bad;
        if (ibv_post_recv(qp, &rwr, &bad)) {
            perror("[ib] post_recv");
            return KCCL_ERR_TRANSPORT;
        }
    }
    return KCCL_SUCCESS;
}

/* Drain the rcq: accumulate completed RECV WCs into g_sig_recv and re-post RECV WRs */
static void drain_rcq_locked(void)
{
    struct ibv_wc wc[32];
    int n = ibv_poll_cq(g_ib.rcq, 32, wc);
    for (int i = 0; i < n; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            fprintf(stderr, "[ib] RCQ WC error: %s\n",
                    ibv_wc_status_str(wc[i].status));
            continue;
        }
        if (wc[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
            uint32_t to = ntohl(wc[i].imm_data);
            if (to < MAX_RANKS)
                g_sig_recv[to].fetch_add(1, std::memory_order_release);
        }
        /* Re-post the RECV WR: wr_id holds both peer_rank and the QP index.
         * It must go back on the QP it came from — with multiple QPs an imm
         * arrives per QP, so re-posting only on [0] would starve the other
         * QPs' RECV queues and stall with RNR. */
        const int pr = RECV_WRID_PEER(wc[i].wr_id);
        const int qi = RECV_WRID_QP(wc[i].wr_id);
        if (pr >= 0 && pr < MAX_RANKS &&
            qi >= 0 && qi < IB_MAX_QP_PER_CONN && g_qp[pr][qi])
            post_recv_wr(g_qp[pr][qi], pr, qi, 1);
    }
}

/* Transition one QP INIT → RTR → RTS.
 * dest_qpn/rq_psn belong to the peer's paired QP, sq_psn is ours. */
static kccl_result_t connect_qp_one(int peer_rank, struct ibv_qp* qp,
                                    uint32_t dest_qpn, uint32_t rq_psn,
                                    uint32_t sq_psn)
{
    if (!g_peer_qp_set[peer_rank]) return KCCL_ERR_NOT_INITIALIZED;
    ib_qp_connect_t* pi = &g_peer_qp[peer_rank];

    /* INIT → RTR */
    struct ibv_qp_attr ra;
    memset(&ra, 0, sizeof(ra));
    ra.qp_state              = IBV_QPS_RTR;
    ra.path_mtu              = IBV_MTU_4096;
    ra.dest_qp_num           = dest_qpn;
    ra.rq_psn                = rq_psn;
    ra.max_dest_rd_atomic    = 1;
    ra.min_rnr_timer         = 12;
    ra.ah_attr.dlid          = pi->lid;
    ra.ah_attr.sl            = 0;
    ra.ah_attr.src_path_bits = 0;
    ra.ah_attr.port_num      = g_ib.port;

    int gid_zero = 1;
    for (int k = 0; k < 16; k++) if (pi->gid[k]) { gid_zero = 0; break; }
    if (!gid_zero) {
        ra.ah_attr.is_global = 1;
        memcpy(&ra.ah_attr.grh.dgid, pi->gid, 16);
        ra.ah_attr.grh.sgid_index = 0;
        ra.ah_attr.grh.hop_limit  = 1;
    }

    if (ibv_modify_qp(qp, &ra,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
            IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
            IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) {
        perror("[ib] QP RTR"); return KCCL_ERR_TRANSPORT;
    }

    /* RTR → RTS */
    struct ibv_qp_attr sa;
    memset(&sa, 0, sizeof(sa));
    sa.qp_state      = IBV_QPS_RTS;
    sa.timeout       = 14;
    sa.retry_cnt     = 7;
    sa.rnr_retry     = 7;
    sa.sq_psn        = sq_psn;
    sa.max_rd_atomic = 1;

    if (ibv_modify_qp(qp, &sa,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)) {
        perror("[ib] QP RTS"); return KCCL_ERR_TRANSPORT;
    }
    return KCCL_SUCCESS;
}

/* Connect every QP opened towards this peer.
 *
 * This is where both sides are checked for the same QP count.  Proceeding
 * with a mismatch would send half of the stripes over unconnected QPs and
 * stall silently — failing here is better. */
static kccl_result_t connect_qp_all(int peer_rank)
{
    if (!g_peer_qp_set[peer_rank]) return KCCL_ERR_NOT_INITIALIZED;
    const ib_qp_connect_t* pi = &g_peer_qp[peer_rank];
    const int nq    = g_nqp[peer_rank] > 0 ? g_nqp[peer_rank] : 1;
    const int npeer = pi->nqp > 0 ? (int)pi->nqp : 1;

    if (npeer != nq) {
        fprintf(stderr,
                "[ib] peer %d: QP count mismatch — local %d, peer %d.  "
                "Check that KCCL_IB_QPS_PER_CONN is the same on both nodes "
                "(mpirun -x KCCL_IB_QPS_PER_CONN=N).\n",
                peer_rank, nq, npeer);
        return KCCL_ERR_INVALID_ARGUMENT;
    }

    for (int i = 0; i < nq; i++) {
        const uint32_t dqpn = (pi->nqp > 0) ? pi->qpn_v[i] : pi->qpn;
        const uint32_t rpsn = (pi->nqp > 0) ? pi->psn_v[i] : pi->psn;
        kccl_result_t r = connect_qp_one(peer_rank, g_qp[peer_rank][i],
                                         dqpn, rpsn, g_psn[peer_rank][i]);
        if (r != KCCL_SUCCESS) {
            fprintf(stderr, "[ib] peer %d QP[%d] connect failed\n", peer_rank, i);
            return r;
        }
    }
    return KCCL_SUCCESS;
}

/* Create an SCQ + QP and bring it RESET → INIT.  Kept in one place so the
 * single-QP and multi-QP paths open QPs with identical attributes. */
static kccl_result_t create_qp_init(struct ibv_qp** qp_out,
                                    struct ibv_cq** scq_out)
{
    struct ibv_cq* scq = ibv_create_cq(g_ib.ctx, MAX_SEND_WR, NULL, NULL, 0);
    if (!scq) { perror("[ib] scq"); return KCCL_ERR_TRANSPORT; }

    struct ibv_qp_init_attr ia;
    memset(&ia, 0, sizeof(ia));
    ia.send_cq          = scq;
    ia.recv_cq          = g_ib.rcq;
    ia.qp_type          = IBV_QPT_RC;
    ia.cap.max_send_wr  = MAX_SEND_WR;
    ia.cap.max_recv_wr  = MAX_RECV_WR;
    ia.cap.max_send_sge = 1;
    ia.cap.max_recv_sge = 1;
    ia.sq_sig_all       = 0;

    struct ibv_qp* qp = ibv_create_qp(g_ib.pd, &ia);
    if (!qp) { ibv_destroy_cq(scq); perror("[ib] create_qp"); return KCCL_ERR_TRANSPORT; }

    struct ibv_qp_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.qp_state        = IBV_QPS_INIT;
    qa.pkey_index      = 0;
    qa.port_num        = g_ib.port;
    qa.qp_access_flags = IBV_ACCESS_REMOTE_WRITE |
                         IBV_ACCESS_REMOTE_READ  |
                         IBV_ACCESS_LOCAL_WRITE;
    if (ibv_modify_qp(qp, &qa,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX |
            IBV_QP_PORT  | IBV_QP_ACCESS_FLAGS)) {
        ibv_destroy_qp(qp); ibv_destroy_cq(scq);
        perror("[ib] QP INIT"); return KCCL_ERR_TRANSPORT;
    }

    *qp_out = qp; *scq_out = scq;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Extended API (bootstrap only)
 * ========================================================================= */

kccl_result_t ib_plugin_init_ib(const char* dev_name, int port_num)
{
    int n_dev;
    struct ibv_device** devs = ibv_get_device_list(&n_dev);
    if (!devs || n_dev == 0) {
        fprintf(stderr, "[ib] no IB device found\n");
        return KCCL_ERR_TRANSPORT;
    }

    struct ibv_device* dev = NULL;
    if (dev_name) {
        for (int i = 0; i < n_dev; i++) {
            if (strcmp(ibv_get_device_name(devs[i]), dev_name) == 0) {
                dev = devs[i]; break;
            }
        }
    }
    if (!dev) dev = devs[0];

    g_ib.ctx = ibv_open_device(dev);
    ibv_free_device_list(devs);
    if (!g_ib.ctx) { perror("[ib] ibv_open_device"); return KCCL_ERR_TRANSPORT; }

    g_ib.pd = ibv_alloc_pd(g_ib.ctx);
    if (!g_ib.pd) { perror("[ib] ibv_alloc_pd"); return KCCL_ERR_TRANSPORT; }

    g_ib.rcq = ibv_create_cq(g_ib.ctx, MAX_RECV_WR * MAX_RANKS, NULL, NULL, 0);
    if (!g_ib.rcq) { perror("[ib] rcq"); return KCCL_ERR_TRANSPORT; }

    g_ib.port = port_num;

    /* Query LID/GID */
    struct ibv_port_attr pa;
    ibv_query_port(g_ib.ctx, port_num, &pa);
    g_ib.lid = pa.lid;

    union ibv_gid gid;
    ibv_query_gid(g_ib.ctx, port_num, 0, &gid);
    memcpy(g_ib.gid, &gid, 16);

    /* dummy MR (host memory, for RECV WRs) */
    g_dummy_mr = ibv_reg_mr(g_ib.pd, g_dummy, sizeof(g_dummy),
                             IBV_ACCESS_LOCAL_WRITE);
    if (!g_dummy_mr) { perror("[ib] dummy_mr"); return KCCL_ERR_TRANSPORT; }

    fprintf(stderr, "[ib] init: %s port=%d lid=0x%04x\n",
            ibv_get_device_name(dev), port_num, g_ib.lid);
    return KCCL_SUCCESS;
}

kccl_result_t ib_plugin_get_local_lid_gid(uint16_t* lid_out, uint8_t gid_out[16])
{
    if (!g_ib.ctx) return KCCL_ERR_NOT_INITIALIZED;
    *lid_out = g_ib.lid;
    memcpy(gid_out, g_ib.gid, 16);
    return KCCL_SUCCESS;
}

/* Open nq QPs for this peer pair and store them in g_qp/g_scq/g_psn.
 * Does nothing if already open (safe if bootstrap is called twice). */
static kccl_result_t open_qps(int peer_rank, int nq)
{
    if (!g_ib.ctx) return KCCL_ERR_NOT_INITIALIZED;
    if (peer_rank < 0 || peer_rank >= MAX_RANKS) return KCCL_ERR_INVALID_ARGUMENT;
    if (g_nqp[peer_rank] > 0) return KCCL_SUCCESS;

    for (int i = 0; i < nq; i++) {
        struct ibv_qp* qp = NULL; struct ibv_cq* scq = NULL;
        kccl_result_t r = create_qp_init(&qp, &scq);
        if (r != KCCL_SUCCESS) {
            /* finalize reclaims the ones opened so far — record g_nqp. */
            g_nqp[peer_rank] = i;
            return r;
        }
        /* The PSN must differ per QP.  "qp_num ^ stack address" alone does
         * not vary within one loop (the stack address is fixed), so the
         * index is mixed in as well. */
        uint32_t psn = ((uint32_t)qp->qp_num
                        ^ (uint32_t)(uintptr_t)&psn
                        ^ (0x9e3779b9u * (uint32_t)(i + 1))) & 0xffffff;
        g_qp [peer_rank][i] = qp;
        g_scq[peer_rank][i] = scq;
        g_psn[peer_rank][i] = psn;
    }
    g_nqp[peer_rank] = nq;
    return KCCL_SUCCESS;
}

kccl_result_t ib_plugin_pre_create_qps(int peer_rank, ib_qp_connect_t* local_out)
{
    if (!local_out) return KCCL_ERR_INVALID_ARGUMENT;
    if (!g_ib.ctx)  return KCCL_ERR_NOT_INITIALIZED;

    const int nq = ib_plugin_qps_per_conn();
    kccl_result_t r = open_qps(peer_rank, nq);
    if (r != KCCL_SUCCESS) return r;

    memset(local_out, 0, sizeof(*local_out));
    const int have = g_nqp[peer_rank];
    for (int i = 0; i < have; i++) {
        local_out->qpn_v[i] = g_qp[peer_rank][i]->qp_num;
        local_out->psn_v[i] = g_psn[peer_rank][i];
    }
    local_out->nqp = (uint32_t)have;
    local_out->qpn = local_out->qpn_v[0];
    local_out->psn = local_out->psn_v[0];
    local_out->lid = g_ib.lid;
    memcpy(local_out->gid, g_ib.gid, 16);

    static int announced = 0;
    if (!announced && have > 1) {
        announced = 1;
        fprintf(stderr, "[ib] %d QPs per peer pair (stripe threshold %zu KiB)\n",
                have, ib_qp_stripe_min() >> 10);
    }
    return KCCL_SUCCESS;
}

kccl_result_t ib_plugin_pre_create_qp(int peer_rank,
                                        uint32_t* qpn_out,
                                        uint32_t* psn_out)
{
    /* Single-QP entry point.  The caller exchanges only one qpn/psn pair, so
     * exactly one QP must be opened — with two, the peer would not know about
     * the second and stripes sent over it would stall on an unconnected QP. */
    static int warned = 0;
    if (!warned && ib_plugin_qps_per_conn() > 1) {
        warned = 1;
        fprintf(stderr,
                "[ib] KCCL_IB_QPS_PER_CONN=%d but the ib_plugin_pre_create_qp() "
                "path uses only 1 QP (the exchange carries a single pair).  "
                "Bootstrap with ib_plugin_pre_create_qps() to use multiple QPs.\n",
                ib_plugin_qps_per_conn());
    }

    kccl_result_t r = open_qps(peer_rank, 1);
    if (r != KCCL_SUCCESS) return r;

    *qpn_out = g_qp [peer_rank][0]->qp_num;
    *psn_out = g_psn[peer_rank][0];
    return KCCL_SUCCESS;
}

kccl_result_t ib_plugin_set_peer_qp(int peer_rank, const ib_qp_connect_t* info)
{
    if (peer_rank < 0 || peer_rank >= MAX_RANKS) return KCCL_ERR_INVALID_ARGUMENT;
    if (info->nqp > (uint32_t)IB_MAX_QP_PER_CONN) {
        /* A caller that fills only lid/qpn/psn without zeroing the structure
         * leaves nqp as stack garbage.  An out-of-range value is treated as
         * "no multi-QP info". */
        fprintf(stderr,
                "[ib] peer %d: nqp=%u is out of range (cap %d) — treating as a "
                "single QP.  The caller did not memset ib_qp_connect_t.\n",
                peer_rank, info->nqp, IB_MAX_QP_PER_CONN);
        g_peer_qp[peer_rank]     = *info;
        g_peer_qp[peer_rank].nqp = 0;
        g_peer_qp_set[peer_rank] = 1;
        return KCCL_SUCCESS;
    }
    g_peer_qp[peer_rank]     = *info;
    g_peer_qp_set[peer_rank] = 1;
    return KCCL_SUCCESS;
}

kccl_result_t ib_plugin_set_peer_rbuf(int peer_rank,
                                        uint64_t raddr, uint32_t rkey, void* virt)
{
    if (peer_rank < 0 || peer_rank >= MAX_RANKS) return KCCL_ERR_INVALID_ARGUMENT;
    g_peer_raddr    [peer_rank] = raddr;
    g_peer_rkey     [peer_rank] = rkey;
    g_peer_virt     [peer_rank] = virt;
    g_peer_rbuf_set [peer_rank] = 1;
    g_peer_nwin     [peer_rank] = 0;   /* revert to the single-window path */
    return KCCL_SUCCESS;
}

kccl_result_t ib_plugin_clear_peer_rbuf_windows(int peer_rank)
{
    if (peer_rank < 0 || peer_rank >= MAX_RANKS) return KCCL_ERR_INVALID_ARGUMENT;
    g_peer_nwin[peer_rank] = 0;
    return KCCL_SUCCESS;
}

kccl_result_t ib_plugin_add_peer_rbuf_window(int peer_rank, void* virt, size_t len,
                                             uint64_t raddr, uint32_t rkey)
{
    if (peer_rank < 0 || peer_rank >= MAX_RANKS) return KCCL_ERR_INVALID_ARGUMENT;
    if (!len) return KCCL_ERR_INVALID_ARGUMENT;
    int i = g_peer_nwin[peer_rank];
    if (i >= MAX_PEER_WIN) {
        fprintf(stderr, "[ib] peer %d: more than %d windows\n", peer_rank, MAX_PEER_WIN);
        return KCCL_ERR_OUT_OF_MEMORY;
    }
    g_peer_win[peer_rank][i].virt  = (uint64_t)(uintptr_t)virt;
    g_peer_win[peer_rank][i].len   = (uint64_t)len;
    g_peer_win[peer_rank][i].raddr = raddr;
    g_peer_win[peer_rank][i].rkey  = rkey;
    g_peer_nwin[peer_rank] = i + 1;
    g_peer_rbuf_set[peer_rank] = 1;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Plugin ops: Lifecycle
 * ========================================================================= */

static kccl_result_t ib_init(kccl_config_t* cfg) { (void)cfg; return KCCL_SUCCESS; }

static kccl_result_t ib_finalize(void)
{
    for (int r = 0; r < MAX_RANKS; r++) {
        for (int i = 0; i < IB_MAX_QP_PER_CONN; i++) {
            if (g_qp[r][i])  { ibv_destroy_qp(g_qp[r][i]);  g_qp[r][i]  = NULL; }
            if (g_scq[r][i]) { ibv_destroy_cq(g_scq[r][i]); g_scq[r][i] = NULL; }
        }
        g_nqp[r] = 0;
    }
    if (g_dummy_mr) { ibv_dereg_mr(g_dummy_mr);    g_dummy_mr = NULL; }
    if (g_ib.rcq)   { ibv_destroy_cq(g_ib.rcq);   g_ib.rcq  = NULL; }
    if (g_ib.pd)    { ibv_dealloc_pd(g_ib.pd);     g_ib.pd   = NULL; }
    if (g_ib.ctx)   { ibv_close_device(g_ib.ctx);  g_ib.ctx  = NULL; }
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Plugin ops: Memory
 * ========================================================================= */

static kccl_result_t ib_mem_alloc(kccl_memory_t* handle,
                                   size_t size, kccl_mem_flags_t flags)
{
    (void)flags;
    struct kccl_memory_s* m = (struct kccl_memory_s*)calloc(1, sizeof(*m));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;

    if (cudaMalloc(&m->ptr, size) != cudaSuccess) { free(m); return KCCL_ERR_OUT_OF_MEMORY; }
    m->cuda_alloc = 1;
    m->size       = size;

    m->mr = ibv_reg_mr(g_ib.pd, m->ptr, size,
                        IBV_ACCESS_LOCAL_WRITE |
                        IBV_ACCESS_REMOTE_WRITE |
                        IBV_ACCESS_REMOTE_READ);
    if (!m->mr) {
        fprintf(stderr, "[ib] ibv_reg_mr failed (size=%zu): %s\n", size, strerror(errno));
        cudaFree(m->ptr); free(m); return KCCL_ERR_TRANSPORT;
    }

    pthread_mutex_lock(&g_mr_lock);
    if (g_mr_n < MAX_MR) g_mr[g_mr_n++] = (mr_slot_t){ m->ptr, size, m->mr };
    g_mr_gen.fetch_add(1, std::memory_order_release);
    pthread_mutex_unlock(&g_mr_lock);

    *handle = m;
    return KCCL_SUCCESS;
}

static kccl_result_t ib_mem_free(kccl_memory_t handle)
{
    struct kccl_memory_s* m = handle;
    if (!m) return KCCL_SUCCESS;

    pthread_mutex_lock(&g_mr_lock);
    for (int i = 0; i < g_mr_n; i++) {
        if (g_mr[i].mr == m->mr) { g_mr[i] = g_mr[--g_mr_n]; break; }
    }
    g_mr_gen.fetch_add(1, std::memory_order_release);
    pthread_mutex_unlock(&g_mr_lock);

    ibv_dereg_mr(m->mr);
    if (m->cuda_alloc) cudaFree(m->ptr);
    free(m);
    return KCCL_SUCCESS;
}

static kccl_result_t ib_mem_register(kccl_memory_t* handle,
                                      void* ptr, size_t size,
                                      kccl_mem_flags_t flags)
{
    (void)flags;
    struct kccl_memory_s* m = (struct kccl_memory_s*)calloc(1, sizeof(*m));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;
    m->ptr  = ptr;
    m->size = size;

    m->mr = ibv_reg_mr(g_ib.pd, ptr, size,
                        IBV_ACCESS_LOCAL_WRITE |
                        IBV_ACCESS_REMOTE_WRITE |
                        IBV_ACCESS_REMOTE_READ);
    if (!m->mr) { free(m); return KCCL_ERR_TRANSPORT; }

    pthread_mutex_lock(&g_mr_lock);
    if (g_mr_n < MAX_MR) g_mr[g_mr_n++] = (mr_slot_t){ ptr, size, m->mr };
    g_mr_gen.fetch_add(1, std::memory_order_release);
    pthread_mutex_unlock(&g_mr_lock);

    *handle = m;
    return KCCL_SUCCESS;
}

static kccl_result_t ib_mem_deregister(kccl_memory_t handle)
{
    return ib_mem_free(handle);
}

/* =========================================================================
 * Plugin ops: Channel
 * ========================================================================= */

static kccl_result_t ib_channel_create(kccl_channel_t* ch,
                                        kccl_comm_t     comm,
                                        int             peer_rank,
                                        kccl_transport_t transport)
{
    (void)transport;

    struct kccl_channel_s* c = (struct kccl_channel_s*)calloc(1, sizeof(*c));
    if (!c) return KCCL_ERR_OUT_OF_MEMORY;

    /* -1 when created without a communicator (direct primitive use, e.g. the
     * overhead benchmark); ib_signal() then takes the sender rank from the
     * semaphore set with ib_plugin_set_sem_rank(). */
    c->local_rank = kccl_comm_get_rank(comm);
    if (c->local_rank >= MAX_RANKS) c->local_rank = 0;

    /* If channel_create is called without pre_create_qp(s), create the QP
     * here.  That path has not exchanged QPNs with the peer, so it opens a
     * single QP only — multi-QP needs the exchanged QPN list to pair QPs. */
    if (g_nqp[peer_rank] <= 0) {
        kccl_result_t r = open_qps(peer_rank, 1);
        if (r != KCCL_SUCCESS) { free(c); return r; }
    }

    const int nq = g_nqp[peer_rank];

    /* If peer QP info is available, transition to RTR/RTS */
    if (g_peer_qp_set[peer_rank]) {
        kccl_result_t r = connect_qp_all(peer_rank);
        if (r != KCCL_SUCCESS) { free(c); return r; }
        /* Pre-post RECV WRs — an imm arrives per QP (ib_signal), so post on all. */
        for (int i = 0; i < nq; i++)
            post_recv_wr(g_qp[peer_rank][i], peer_rank, i, PRE_RECV_N);
    }

    c->nqp = nq;
    for (int i = 0; i < nq; i++) {
        c->qpv [i] = g_qp [peer_rank][i];
        c->scqv[i] = g_scq[peer_rank][i];
    }
    c->qp        = c->qpv [0];
    c->scq       = c->scqv[0];
    c->peer_rank = peer_rank;

    if (g_peer_rbuf_set[peer_rank]) {
        c->peer_raddr = g_peer_raddr[peer_rank];
        c->peer_rkey  = g_peer_rkey [peer_rank];
        c->peer_virt  = g_peer_virt [peer_rank];
    }

    *ch = c;
    return KCCL_SUCCESS;
}

static kccl_result_t ib_channel_destroy(kccl_channel_t ch)
{
    /* g_qp/g_scq are released together in finalize() */
    free(ch);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Plugin ops: Semaphore
 * ========================================================================= */

static kccl_result_t ib_sem_create(kccl_semaphore_t* sem, kccl_comm_t comm)
{
    struct kccl_semaphore_s* s =
        (struct kccl_semaphore_s*)calloc(1, sizeof(*s));
    if (!s) return KCCL_ERR_OUT_OF_MEMORY;

    /* The rank could be obtained from comm, but this is kept simple: in
     * allreduce_hier.cu the inter_comm rank is the node rank, and
     * sem->received tracks g_sig_recv[my_rank]. */
    s->received.store(0);
    s->my_rank = -1;  /* set by kccl_hier_comm_bootstrap after channel_create */
    *sem = s;
    return KCCL_SUCCESS;
}

static kccl_result_t ib_sem_destroy(kccl_semaphore_t sem)
{
    free(sem);
    return KCCL_SUCCESS;
}

static kccl_result_t ib_sem_get_value(kccl_semaphore_t sem, uint64_t* val)
{
    struct kccl_semaphore_s* s = sem;
    *val = s->received.load(std::memory_order_acquire);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Plugin ops: Stream
 * ========================================================================= */

static kccl_result_t ib_stream_sync(kccl_stream_t stream)
{
    if (!stream) return KCCL_SUCCESS;
    CUDA_CHECK(cudaStreamSynchronize(stream->cs));
    return KCCL_SUCCESS;
}

/* Plugin hand-off flush — quiesce what this plugin left running so the next
 * level's plugin may touch the same buffers.  Called once per level boundary.
 *
 * The only asynchronous work this plugin issues on the GPU is ib_reduce()'s
 * kernel, and only when the caller supplied a stream — with no stream ib_reduce
 * already synchronises before returning.  The RDMA path needs nothing: a put is
 * always followed by a signal on the same QP, and ib_signal() drains the send
 * CQ, so no local DMA read is outstanding once a step returns.
 *
 * Deliberately not an unconditional cudaDeviceSynchronize(): under the
 * pipelined schedule this runs while another level's intra-node DMAs are
 * legitimately in flight, and waiting for those would serialise exactly what
 * the pipeline exists to overlap. */
static kccl_result_t ib_device_sync(kccl_stream_t stream)
{
    if (stream) {
        CUDA_CHECK(cudaStreamSynchronize(stream->cs));
    } else if (tl_ib_kernel_pending) {
        CUDA_CHECK(cudaDeviceSynchronize());
        tl_ib_kernel_pending = 0;
    }
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Plugin ops: The 8 Primitives
 * ========================================================================= */

/* 1. PUT — RDMA_WRITE */
static kccl_result_t ib_put(kccl_channel_t ch, int dst_rank,
                              kccl_buffer_t* local_buf,
                              kccl_buffer_t* remote_buf,
                              size_t size, kccl_stream_t stream)
{
    (void)dst_rank; (void)stream;
    struct kccl_channel_s* c = ch;

    uint32_t lkey = find_lkey_ch(c, local_buf->ptr);
    if (!lkey) {
        /* Dump the table with the address: every time this has fired it was a
         * caller registering one window of a buffer and then sending from a
         * different part of it, and "which windows exist" is the one fact that
         * distinguishes that from a genuinely unregistered buffer. */
        fprintf(stderr, "[ib] put: lkey not found for %p (size %zu); "
                        "%d MR(s) registered:\n", local_buf->ptr, size, g_mr_n);
        pthread_mutex_lock(&g_mr_lock);
        for (int i = 0; i < g_mr_n; i++)
            fprintf(stderr, "[ib]   MR[%d] %p .. %p (%zu bytes)\n", i,
                    g_mr[i].base, (char*)g_mr[i].base + g_mr[i].size,
                    g_mr[i].size);
        pthread_mutex_unlock(&g_mr_lock);
        return KCCL_ERR_INVALID_ARGUMENT;
    }

    /* The NIC is about to DMA-read this buffer, so whatever produced it must
     * have finished.  There are two producers and they are handled in two
     * different places:
     *
     *  - Another plugin's work — the intra-node reduce kernel that wrote the
     *    accumulator.  The framework flushes that at the level hand-off
     *    (level_handoff_flush() in kccl_collectives.c).  A device sync here
     *    cannot substitute for it: the level-entry barrier signal goes out
     *    *before* the first put, so by the time we get here the peer has
     *    already been told it may write into our recvbuf.
     *  - Our own ib_reduce() kernel, if the caller gave it a stream and it is
     *    therefore still running.  That one is ours to wait for.
     *
     * The device sync stays on by default even with the hand-off flush in
     * place — dropping it still costs correctness (1 wrong answer in 12 runs
     * at 16 MB) for no speed, see ib_put_sync_on().  Narrowing it to
     * cudaStreamSynchronize(0) is not an option either: it measures worse
     * (128 MB: 13.20 → 9.38 GB/s) and cannot work in principle, because the
     * GPU plugin's reduce runs on a *non-blocking* stream of its own that
     * stream 0 never covers. */
    if (tl_ib_kernel_pending || ib_put_sync_on()) {
        cudaDeviceSynchronize();
        if (tl_ib_kernel_pending) tl_ib_kernel_pending = 0;
    }

    /* ── Multiple QPs per peer pair: split this transfer across the QPs ──
     *
     * A QP is a single ordered flow inside the HCA, so when one RDMA_WRITE
     * cannot fill the pipe, the remaining bandwidth is only reachable through
     * other QPs.  The stripes cover disjoint address ranges, so ordering
     * among them does not matter.
     *
     * The peer learns "all arrived" from signal()'s imm, and IB guarantees
     * ordering **within a single QP only**.  So signal() posts one imm per
     * QP, and each stripe sits ahead of its own imm on its own QP — intra-QP
     * ordering directly gives "data first, flag last".  The receiver counts
     * nqp imms per logical signal, so ib_wait() scales expected by nqp.  Both
     * the sender and receiver are inside this plugin, so the convention does
     * not leak outside.
     *
     * The alternative — "retire all stripes, then imm" — costs one extra
     * round trip per step and measures 2–7% slower than a single QP at
     * 4–16 MB (only +2.4% at 64–128 MB).  Leaving the stripes unsignaled and
     * attaching an imm per QP avoids that round trip.
     *
     * Below the threshold the single-QP path is taken: a transfer with
     * nothing to split only pays extra post cost, and that is the range where
     * this plugin is ahead of NCCL. */
    if (c->nqp > 1 && size >= ib_qp_stripe_min()) {
        const int nq = c->nqp;
        /* Cut at 64 B multiples — aligns the HCA read boundary to cache lines. */
        size_t base = (size / (size_t)nq) & ~(size_t)63;
        if (base == 0) base = size;         /* unreachable due to the threshold */

        size_t off = 0;
        for (int i = 0; i < nq && off < size; i++) {
            const size_t len = (i == nq - 1) ? (size - off) : base;

            uint64_t sraddr; uint32_t srkey;
            if (!peer_target(c->peer_rank,
                             (const char*)remote_buf->ptr + off,
                             &sraddr, &srkey))
                return KCCL_ERR_INVALID_ARGUMENT;

            /* Keep the SQ from filling up — same IB_MAX_UNSIGNALED as the single-QP path. */
            const int drain = (c->unsig_v[i] + 1 >= IB_MAX_UNSIGNALED);

            struct ibv_sge ssge = {
                .addr   = (uint64_t)local_buf->ptr + off,
                .length = (uint32_t)len,
                .lkey   = lkey,
            };
            struct ibv_send_wr swr;
            memset(&swr, 0, sizeof(swr));
            swr.opcode     = IBV_WR_RDMA_WRITE;
            swr.sg_list    = &ssge;
            swr.num_sge    = 1;
            swr.send_flags = drain ? IBV_SEND_SIGNALED : 0;
            swr.wr.rdma.remote_addr = sraddr;
            swr.wr.rdma.rkey        = srkey;

            struct ibv_send_wr* sbad;
            if (ibv_post_send(c->qpv[i], &swr, &sbad)) {
                perror("[ib] put post_send (stripe)"); return KCCL_ERR_TRANSPORT;
            }
            if (drain) {
                kccl_result_t r = poll_scq_one(c->scqv[i]);
                if (r != KCCL_SUCCESS) return r;
                c->unsig_v[i] = 0;
            } else {
                c->unsig_v[i]++;
            }
            off += len;
        }
        return KCCL_SUCCESS;
    }

    /* Remote offset: remote_buf->ptr is the peer GPU pointer.  With a single
     * window, offset from peer_virt; with several, resolve the containing one. */
    uint64_t raddr; uint32_t rkey;
    if (!peer_target(c->peer_rank, remote_buf->ptr, &raddr, &rkey))
        return KCCL_ERR_INVALID_ARGUMENT;

    struct ibv_sge sge = {
        .addr   = (uint64_t)local_buf->ptr,
        .length = (uint32_t)size,
        .lkey   = lkey,
    };
    /* Post unsignaled and return without draining the CQ.
     *
     * A ring step is always put() then signal() on the same QP, and IB
     * completes WRs on a QP in order — so the completion of signal()'s WR
     * already proves this write landed.  Waiting for a completion here too
     * costs an extra round trip per transfer for nothing, and was roughly half
     * the inter-node gap against a hand-written ring that sends one
     * RDMA_WRITE_WITH_IMM per step.
     *
     * The counter bounds the damage if a caller issues put() without a matching
     * signal(): past the cap we fall back to a signaled, drained WR so the send
     * queue cannot fill up. */
    const int drain = (c->unsig_v[0] + 1 >= IB_MAX_UNSIGNALED);

    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.opcode     = IBV_WR_RDMA_WRITE;
    wr.sg_list    = &sge;
    wr.num_sge    = 1;
    wr.send_flags = drain ? IBV_SEND_SIGNALED : 0;
    wr.wr.rdma.remote_addr = raddr;
    wr.wr.rdma.rkey        = rkey;

    struct ibv_send_wr* bad;
    if (ibv_post_send(c->qp, &wr, &bad)) {
        perror("[ib] put post_send"); return KCCL_ERR_TRANSPORT;
    }

    if (drain) {
        c->unsig_v[0] = 0;
        return poll_scq_one(c->scq);
    }
    c->unsig_v[0]++;
    return KCCL_SUCCESS;
}

/* 2. GET — RDMA_READ */
static kccl_result_t ib_get(kccl_channel_t ch, int src_rank,
                              kccl_buffer_t* local_buf,
                              kccl_buffer_t* remote_buf,
                              size_t size, kccl_stream_t stream)
{
    (void)src_rank; (void)stream;
    struct kccl_channel_s* c = ch;

    uint32_t lkey = find_lkey_ch(c, local_buf->ptr);
    if (!lkey) return KCCL_ERR_INVALID_ARGUMENT;

    /* This READ is signaled and waits for its own single completion.  Earlier
     * puts (single-QP or striped) are unsignaled and produce no CQE, so there
     * is no completion to pick up by mistake, and this one retires the earlier
     * WRs on [0].  Stripes on other QPs remain and are retired by the next
     * signal() — not this function's concern.
     * (The hierarchical AllReduce does not use get/read.) */
    c->unsig_v[0] = 0;

    uint64_t raddr; uint32_t rkey;
    if (!peer_target(c->peer_rank, remote_buf->ptr, &raddr, &rkey))
        return KCCL_ERR_INVALID_ARGUMENT;

    struct ibv_sge sge = {
        .addr   = (uint64_t)local_buf->ptr,
        .length = (uint32_t)size,
        .lkey   = lkey,
    };
    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.opcode     = IBV_WR_RDMA_READ;
    wr.sg_list    = &sge;
    wr.num_sge    = 1;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = raddr;
    wr.wr.rdma.rkey        = rkey;

    struct ibv_send_wr* bad;
    if (ibv_post_send(c->qp, &wr, &bad)) {
        perror("[ib] get post_send"); return KCCL_ERR_TRANSPORT;
    }
    return poll_scq_one(c->scq);
}

/* 3. SIGNAL — RDMA_WRITE_WITH_IMM (len=0) */
static kccl_result_t ib_signal(kccl_channel_t ch, int dst_rank,
                                 kccl_semaphore_t sem, kccl_stream_t stream)
{
    (void)stream;
    struct kccl_channel_s* c = ch;
    if (!c) return KCCL_ERR_INVALID_ARGUMENT;

    /* No cudaDeviceSynchronize() here.
     *
     * At this point it would be too late to be useful — ib_put() has already
     * posted the data WR — and it would cost a full-device barrier on every
     * signal.  The sync lives in ib_put(), before the NIC can read the
     * buffer. */

    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.opcode            = IBV_WR_RDMA_WRITE_WITH_IMM;
    /* Carry the *sender's* rank, not the destination's: the receiver keys its
     * counters by source so one peer's signal cannot release a wait that is
     * expecting another's. */
    int sender = c->local_rank;
    if (sender < 0) {
        const struct kccl_semaphore_s* s = sem;
        sender = (s && s->my_rank >= 0 && s->my_rank < MAX_RANKS) ? s->my_rank : 0;
    }
    wr.imm_data          = htonl((uint32_t)sender);
    wr.sg_list           = NULL;
    wr.num_sge           = 0;
    wr.send_flags        = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = 0;
    wr.wr.rdma.rkey        = 0;

    /* Multi-QP: post one imm per QP.
     *
     * IB guarantees ordering within a single QP only, so the proof that QP
     * i's stripe has arrived is the imm on the same QP.  One imm per QP puts
     * every stripe ahead of its own flag, and with the stripes unsignaled the
     * completion of this imm retires them as well.
     *
     * Hence one logical signal reaches the peer as nqp imms — ib_wait()
     * compensates by scaling expected by nqp.  Both sides are inside this
     * plugin and connect_qp_all() verified equal QP counts, so the convention
     * cannot go out of step.
     *
     * Post all, then retire all — a per-QP "post, retire" loop would
     * serialize the round trips. */
    if (c->nqp > 1) {
        for (int i = 0; i < c->nqp; i++) {
            struct ibv_send_wr* ibad;
            if (ibv_post_send(c->qpv[i], &wr, &ibad)) {
                perror("[ib] signal post_send (multi-QP)");
                return KCCL_ERR_TRANSPORT;
            }
        }
        for (int i = 0; i < c->nqp; i++) {
            kccl_result_t r = poll_scq_one(c->scqv[i]);
            if (r != KCCL_SUCCESS) return r;
            c->unsig_v[i] = 0;
        }
        return KCCL_SUCCESS;
    }

    struct ibv_send_wr* bad;
    if (ibv_post_send(c->qp, &wr, &bad)) {
        perror("[ib] signal post_send"); return KCCL_ERR_TRANSPORT;
    }
    /* This WR is signaled; its completion also retires every unsignaled put()
     * queued ahead of it on this QP. */
    c->unsig_v[0] = 0;
    return poll_scq_one(c->scq);
}

/* 4. WAIT — g_sig_recv[my_rank] polling */
static kccl_result_t ib_wait(kccl_channel_t ch, int src_rank,
                               kccl_semaphore_t sem, uint64_t expected,
                               uint64_t timeout_us, kccl_stream_t stream)
{
    (void)stream;
    struct kccl_semaphore_s* s = sem;

    /* With multiple QPs one logical signal arrives as nqp imms (see
     * ib_signal).  expected is the framework's cumulative counter incremented
     * by 1 per signal (recv_counters in kccl_collectives.c), so it is
     * multiplied by nqp here.
     *
     * The QP count is the same for every channel and connect_qp_all() verified
     * it matches on both sides, so the sender's unit and the unit expected
     * here cannot diverge.  Callers without a ch are treated as single-QP. */
    int nq = 1;
    if (ch) {
        nq = ((struct kccl_channel_s*)ch)->nqp;
        if (nq < 1) nq = 1;
    }
    expected *= (uint64_t)nq;

    struct timespec deadline;
    clock_gettime(CLOCK_MONOTONIC, &deadline);
    if (timeout_us == 0) {
        deadline.tv_sec += 60;
    } else {
        deadline.tv_nsec += (long)(timeout_us * 1000LL);
        deadline.tv_sec  += deadline.tv_nsec / 1000000000L;
        deadline.tv_nsec %= 1000000000L;
    }

    /* g_sig_recv is indexed by the **sender's** rank (ib_signal carries its
     * own rank in imm_data).  Only the awaited peer's slot is watched so that
     * another peer's signal cannot release this wait by mistake — several
     * peers signal us within a single collective. */
    int src = src_rank;
    if (src < 0 || src >= MAX_RANKS) src = 0;

    while (1) {
        uint64_t cur = g_sig_recv[src].load(std::memory_order_acquire);
        if (cur >= expected) return KCCL_SUCCESS;

        /* rcq polling */
        if (pthread_mutex_trylock(&g_rcq_lock) == 0) {
            drain_rcq_locked();
            pthread_mutex_unlock(&g_rcq_lock);
        }

        /* timeout check */
        if (timeout_us != 0) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (now.tv_sec > deadline.tv_sec ||
                (now.tv_sec == deadline.tv_sec &&
                 now.tv_nsec >= deadline.tv_nsec)) {
                fprintf(stderr, "[ib] wait timeout (src=%d expected=%lu got=%lu)\n",
                        src, (unsigned long)expected,
                        (unsigned long)g_sig_recv[src].load());
                return KCCL_ERR_TIMEOUT;
            }
        }
    }
}

/* 5. READ — offset-based RDMA_READ */
static kccl_result_t ib_read(kccl_channel_t ch, int src_rank,
                               kccl_buffer_t* local_buf,
                               kccl_buffer_t* remote_buf,
                               size_t offset, size_t size,
                               kccl_stream_t stream)
{
    /* remote_buf->ptr is the remote base; add the offset to it */
    kccl_buffer_t rb = *remote_buf;
    rb.ptr = (char*)remote_buf->ptr + offset;
    return ib_get(ch, src_rank, local_buf, &rb, size, stream);
}

/* 6. WRITE — offset-based RDMA_WRITE */
static kccl_result_t ib_write(kccl_channel_t ch, int dst_rank,
                                kccl_buffer_t* local_buf,
                                kccl_buffer_t* remote_buf,
                                size_t offset, size_t size,
                                kccl_stream_t stream)
{
    kccl_buffer_t rb = *remote_buf;
    rb.ptr = (char*)remote_buf->ptr + offset;
    return ib_put(ch, dst_rank, local_buf, &rb, size, stream);
}

/* 7. REDUCE — GPU kernel (element-wise add into dst) */
static kccl_result_t ib_reduce(kccl_channel_t ch, int dst_rank,
                                 kccl_buffer_t* dst_buf,
                                 kccl_buffer_t* src_buf,
                                 size_t count, kccl_dtype_t dtype,
                                 kccl_reduce_op_t op,
                                 kccl_stream_t stream)
{
    (void)ch; (void)dst_rank;
    if (op != KCCL_REDUCE_SUM) return KCCL_ERR_NOT_SUPPORTED;
    cudaStream_t cs = stream ? stream->cs : 0;
    gpu_add(dtype, dst_buf->ptr, src_buf->ptr, count, cs);
    /* With no stream the caller has no handle to wait on, so finish here.  With
     * one, leave it running and record that a kernel is outstanding — ib_put()
     * and ib_device_sync() consult the flag rather than syncing blindly. */
    if (!stream) cudaDeviceSynchronize();
    else         tl_ib_kernel_pending = 1;
    return KCCL_SUCCESS;
}

/* 8. BROADCAST — put to all peers */
static kccl_result_t ib_broadcast(kccl_channel_t ch, int root_rank,
                                    kccl_buffer_t* buf, size_t count,
                                    kccl_dtype_t dtype, kccl_stream_t stream)
{
    (void)ch; (void)root_rank; (void)buf; (void)count; (void)dtype; (void)stream;
    /* Stub — not used directly by the hierarchical AllReduce */
    return KCCL_ERR_NOT_SUPPORTED;
}

/* =========================================================================
 * Plugin ops: Memory copy
 * ========================================================================= */

static kccl_result_t ib_mem_copy(void* dst, const void* src, size_t size)
{
    cudaMemcpy(dst, src, size, cudaMemcpyDefault);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * GPU L2 cache flush — called from kccl_hier.c via C linkage
 *
 * After the RDMA WRITEs of the AG stage, stale values may remain in the GPU
 * L2.  Called between step2 (inter AR) and step3 (intra AG) of
 * kccl_hier_allreduce() so the GPU reads d_chunk coherently.
 * ========================================================================= */
extern "C" void ib_flush_gpu_l2(void)
{
    k_system_fence<<<1, 1>>>();
    cudaDeviceSynchronize();
}

/* =========================================================================
 * Plugin ops table + registration
 * ========================================================================= */

static kccl_plugin_ops_t g_ib_ops = {
    .name          = "gpu_ib",
    .version       = "1.0",
    .device_type   = KCCL_DEVICE_GPU,  /* GPUDirect RDMA */

    .init          = ib_init,
    .finalize      = ib_finalize,

    .mem_alloc     = ib_mem_alloc,
    .mem_free      = ib_mem_free,
    .mem_register  = ib_mem_register,
    .mem_deregister= ib_mem_deregister,

    .channel_create  = ib_channel_create,
    .channel_destroy = ib_channel_destroy,

    .put       = ib_put,
    .get       = ib_get,
    .signal    = ib_signal,
    .wait      = ib_wait,
    .read      = ib_read,
    .write     = ib_write,
    .reduce    = ib_reduce,
    .broadcast = ib_broadcast,

    .mem_copy    = ib_mem_copy,
    .stream_sync = ib_stream_sync,

    .sem_create    = ib_sem_create,
    .sem_destroy   = ib_sem_destroy,
    .sem_get_value = ib_sem_get_value,

    /* IPC: unused */
    .mem_ipc_export  = NULL,
    .mem_ipc_import  = NULL,
    .mem_ipc_close   = NULL,
    .sem_create_ipc  = NULL,
    .sem_open_ipc    = NULL,

    /* Plugin boundary flush — see ib_device_sync().
     * Placed here because C++ requires designated initializers in
     * declaration order. */
    .device_sync     = ib_device_sync,
};

kccl_plugin_ops_t* kccl_plugin_register(void)
{
    return &g_ib_ops;
}

/* =========================================================================
 * Helper functions (opaque handle access for allreduce_hier.cu)
 * ========================================================================= */

kccl_result_t ib_plugin_get_mr_info(kccl_memory_t handle,
                                     uint64_t* addr_out,
                                     uint32_t* rkey_out)
{
    struct kccl_memory_s* m = handle;
    if (!m || !m->mr) return KCCL_ERR_INVALID_ARGUMENT;
    if (addr_out) *addr_out = (uint64_t)(uintptr_t)m->ptr;
    if (rkey_out) *rkey_out = m->mr->rkey;
    return KCCL_SUCCESS;
}

kccl_result_t ib_plugin_set_sem_rank(kccl_semaphore_t sem, int rank)
{
    struct kccl_semaphore_s* s = sem;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;
    s->my_rank = rank;
    return KCCL_SUCCESS;
}

/* Benchmark only: expose a channel's raw ibverbs handles + peer buffer info */
kccl_result_t ib_plugin_get_channel_raw(kccl_channel_t ch, ib_channel_raw_t* out)
{
    struct kccl_channel_s* c = ch;
    if (!c || !out) return KCCL_ERR_INVALID_ARGUMENT;
    out->qp         = c->qp;
    out->scq        = c->scq;
    out->peer_raddr = c->peer_raddr;
    out->peer_rkey  = c->peer_rkey;
    out->peer_virt  = c->peer_virt;
    return KCCL_SUCCESS;
}

/* Benchmark only: look up the lkey of a registered local pointer (for put's local SGE) */
kccl_result_t ib_plugin_lkey_for(const void* ptr, uint32_t* lkey_out)
{
    if (!lkey_out) return KCCL_ERR_INVALID_ARGUMENT;
    uint32_t lk = find_lkey(ptr);
    if (!lk) return KCCL_ERR_INVALID_ARGUMENT;
    *lkey_out = lk;
    return KCCL_SUCCESS;
}
