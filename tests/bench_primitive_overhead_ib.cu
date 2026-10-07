/**
 * KCCL - bench_primitive_overhead_ib.cu
 *
 * INTER-NODE analog of tests/bench_primitive_overhead.c.
 *
 * Where bench_primitive_overhead.c measures the kccl_plugin_ops_t
 * function-pointer dispatch overhead of the CPU reference plugin on a
 * SINGLE node (shared-memory memcpy / atomics), this benchmark measures
 * the SAME dispatch overhead on the INTER-NODE GPUDirect-RDMA path, so the
 * plugin abstraction overhead can be reported for both intra-node and inter-node paths.
 *
 * Methodology (identical philosophy to the intra-node benchmark):
 *   For every primitive we run two implementations back-to-back and take
 *   the per-side median across NTRIALS trials, ALTERNATING which side runs
 *   first each trial so NIC/QP warm-up cannot bias either side:
 *
 *     "Direct" : a hand-written raw-ibverbs implementation issuing exactly
 *                the verbs calls the plugin issues internally.
 *     "KCCL"   : the identical operation through the IB plugin's
 *                ops->put()/ops->signal()/ops->wait() function pointers.
 *
 *   put   : BOTH variants issue the work ops->put() issues today:
 *             cudaDeviceSynchronize() first (unless KCCL_IB_PUT_SYNC=0, read
 *             exactly as the plugin reads it), then an RDMA_WRITE posted
 *             UNSIGNALED, with every IB_MAX_UNSIGNALED-th write signaled and
 *             its completion polled so the send queue cannot fill.  The
 *             plugin relies on the next signal() to retire unsignaled writes;
 *             here every timed loop on both sides ends with one signaled
 *             zero-length RDMA_WRITE fence on the same QP, so writes still in
 *             flight when the loop ends are counted on both sides alike.
 *             BOTH variants run on the SAME plugin QP and the SAME registered
 *           128 MB buffer (the Direct side reaches the raw QP/lkey through
 *           ib_plugin_get_channel_raw()/ib_plugin_lkey_for()). This isolates
 *           purely the indirect call + lkey lookup + offset computation, and
 *           -- crucially -- registers the big GPU buffer only ONCE, so GPU
 *           BAR1 is not exhausted (registering it twice, once per PD, blows
 *           past the ~256 MB BAR1 window on RTX A5000 and fails with EFAULT).
 *   RTT   : signal + wait round trip. KCCL uses ops->signal()/ops->wait();
 *           Direct uses a dedicated tiny RC QP (8-byte MR only, ~0 BAR1)
 *           issuing a signaled RDMA_WRITE_WITH_IMM + send-CQ poll, and a
 *           recv-CQ poll for the peer's credit.  ib_signal() issues no GPU
 *           synchronisation (it lives in ib_put()), so neither side does.
 *
 * Rows produced (initiator = rank 0):
 *   IB put 1 KB / 1 MB / 128 MB   raw RDMA_WRITE      vs. ops->put()
 *   IB PingPong RTT               raw WRITE_WITH_IMM  vs. ops->signal()/wait()
 *
 * Requirements (run on a two-node IB-connected testbed, NOT a single dev box):
 *   - libibverbs-dev, nvidia-peermem loaded, CUDA, MPI, ConnectX-6 IB HDR
 *   - build with  -DKCCL_BUILD_GPU_IB_PLUGIN=ON
 *
 * Usage (see scripts/bench_primitive_overhead_ib.sh for the full mpirun flags):
 *   mpirun -np 2 --hostfile ~/kccl/hostfile --map-by node \
 *       -x CUDA_VISIBLE_DEVICES=0 -x LD_LIBRARY_PATH=$BUILD_DIR ... \
 *       ./bench_primitive_overhead_ib [iters_put] [iters_pingpong] [ib_dev] [ib_port]
 *
 * Output: human-readable table on stdout (rank 0), plus "CSV: ..." lines a
 * wrapper script can grep into a CSV file (inter-node block).
 */

#include <mpi.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <errno.h>
#include <unistd.h>

#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"
#include "kccl_plugin_gpu_ib_internal.h"   /* ib_plugin_* bootstrap + raw accessors */

/* ───────────────────────────────────────────────────────────────────────── */
#define CUDA_CHECK(expr) do {                                               \
    cudaError_t _e = (expr);                                                \
    if (_e != cudaSuccess) {                                                \
        fprintf(stderr, "[CUDA] %s:%d %s\n", __FILE__, __LINE__,            \
                cudaGetErrorString(_e));                                    \
        MPI_Abort(MPI_COMM_WORLD, 1);                                       \
    } } while (0)

#define IB_CHECKP(ptr, msg) do {                                            \
    if (!(ptr)) {                                                           \
        fprintf(stderr, "[IB] %s:%d %s errno=%d (%s)\n", __FILE__, __LINE__,\
                (msg), errno, strerror(errno));                             \
        MPI_Abort(MPI_COMM_WORLD, 1);                                       \
    } } while (0)

#define IB_CHECK0(expr, msg) do {                                           \
    if ((expr)) {                                                           \
        fprintf(stderr, "[IB] %s:%d %s errno=%d (%s)\n", __FILE__, __LINE__,\
                (msg), errno, strerror(errno));                             \
        MPI_Abort(MPI_COMM_WORLD, 1);                                       \
    } } while (0)

#undef KCCL_CHECK   /* kccl_types.h defines its own; use a benchmark-local one */
#define CKR(expr) do {                                                      \
    kccl_result_t _r = (expr);                                              \
    if (_r != KCCL_SUCCESS) {                                               \
        fprintf(stderr, "[KCCL] %s:%d rc=%d\n", __FILE__, __LINE__, (int)_r);\
        MPI_Abort(MPI_COMM_WORLD, 1);                                       \
    } } while (0)

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* The largest message we measure. The (single, plugin-registered) buffer is
 * sized to this. Only ONE such buffer is registered per rank -> ~128 MB BAR1. */
#define MAX_BYTES  (128ull * 1024 * 1024)

/* ─────────────────────────────────────────────────────────────────────────
 * QP / buffer info exchanged over MPI (control plane only, one struct/rank)
 * ───────────────────────────────────────────────────────────────────────── */
typedef struct {
    /* Direct PingPong reference QP (len=0 WRITE_WITH_IMM, 8-byte MR only) */
    uint16_t d_lid;
    uint32_t d_qpn;
    uint32_t d_psn;
    /* KCCL plugin QP */
    uint16_t p_lid;
    uint8_t  p_gid[16];
    uint32_t p_qpn;
    uint32_t p_psn;
    /* Shared 128 MB GPU buffer (registered once by the plugin; used as the
     * RDMA_WRITE target for BOTH the Direct and KCCL put references) */
    uint64_t g_raddr;
    uint32_t g_rkey;
    uint64_t g_virt;
} exch_t;

/* ─────────────────────────────────────────────────────────────────────────
 * Direct PingPong reference context — a minimal independent RC QP.
 * Registers only an 8-byte dummy MR (RDMA_WRITE_WITH_IMM carries no payload),
 * so it consumes essentially no GPU BAR1.
 * ───────────────────────────────────────────────────────────────────────── */
typedef struct {
    struct ibv_context* ctx;
    struct ibv_pd*      pd;
    struct ibv_cq*      scq;
    struct ibv_cq*      rcq;
    struct ibv_qp*      qp;
    struct ibv_port_attr port_attr;
    int                 port;
    uint8_t             dummy[8];
    struct ibv_mr*      dummy_mr;
} direct_ib_t;

static void direct_open(direct_ib_t* d, const char* dev_name, int port)
{
    memset(d, 0, sizeof(*d));
    d->port = port;

    struct ibv_device** list = ibv_get_device_list(NULL);
    IB_CHECKP(list, "ibv_get_device_list");
    struct ibv_device* dev = NULL;
    for (int i = 0; list[i]; i++)
        if (strcmp(ibv_get_device_name(list[i]), dev_name) == 0) { dev = list[i]; break; }
    IB_CHECKP(dev, "IB device not found");

    d->ctx = ibv_open_device(dev);
    ibv_free_device_list(list);
    IB_CHECKP(d->ctx, "ibv_open_device");
    IB_CHECK0(ibv_query_port(d->ctx, port, &d->port_attr), "ibv_query_port");

    d->pd = ibv_alloc_pd(d->ctx);
    IB_CHECKP(d->pd, "ibv_alloc_pd");
    d->scq = ibv_create_cq(d->ctx, 256, NULL, NULL, 0);
    d->rcq = ibv_create_cq(d->ctx, 256, NULL, NULL, 0);
    IB_CHECKP(d->scq, "create scq");
    IB_CHECKP(d->rcq, "create rcq");

    d->dummy_mr = ibv_reg_mr(d->pd, d->dummy, sizeof(d->dummy),
                             IBV_ACCESS_LOCAL_WRITE);
    IB_CHECKP(d->dummy_mr, "reg_mr dummy");

    struct ibv_qp_init_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.send_cq = d->scq;
    qa.recv_cq = d->rcq;
    qa.qp_type = IBV_QPT_RC;
    qa.cap.max_send_wr  = 256;
    qa.cap.max_recv_wr  = 1024;   /* deep recv queue: pre-post a batch to avoid RNR */
    qa.cap.max_send_sge = 1;
    qa.cap.max_recv_sge = 1;
    qa.sq_sig_all = 0;
    d->qp = ibv_create_qp(d->pd, &qa);
    IB_CHECKP(d->qp, "ibv_create_qp");

    struct ibv_qp_attr a;
    memset(&a, 0, sizeof(a));
    a.qp_state        = IBV_QPS_INIT;
    a.pkey_index      = 0;
    a.port_num        = port;
    a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                        IBV_ACCESS_LOCAL_WRITE;
    IB_CHECK0(ibv_modify_qp(d->qp, &a,
        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS),
        "QP INIT");
}

static void direct_connect(direct_ib_t* d, uint16_t rlid, uint32_t rqpn,
                           uint32_t rpsn, uint32_t my_psn)
{
    struct ibv_qp_attr a;
    memset(&a, 0, sizeof(a));
    a.qp_state           = IBV_QPS_RTR;
    a.path_mtu           = IBV_MTU_4096;
    a.dest_qp_num        = rqpn;
    a.rq_psn             = rpsn;
    a.max_dest_rd_atomic = 1;
    a.min_rnr_timer      = 12;
    a.ah_attr.is_global  = 0;
    a.ah_attr.dlid       = rlid;
    a.ah_attr.sl         = 0;
    a.ah_attr.src_path_bits = 0;
    a.ah_attr.port_num   = d->port;
    IB_CHECK0(ibv_modify_qp(d->qp, &a,
        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
        "QP RTR");

    memset(&a, 0, sizeof(a));
    a.qp_state      = IBV_QPS_RTS;
    a.timeout       = 14;
    a.retry_cnt     = 7;
    a.rnr_retry     = 7;
    a.sq_psn        = my_psn;
    a.max_rd_atomic = 1;
    IB_CHECK0(ibv_modify_qp(d->qp, &a,
        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
        IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC), "QP RTS");
}

static void direct_post_recv(direct_ib_t* d)
{
    struct ibv_sge sge = { (uint64_t)(uintptr_t)d->dummy, sizeof(d->dummy),
                            d->dummy_mr->lkey };
    struct ibv_recv_wr wr, *bad;
    memset(&wr, 0, sizeof(wr));
    wr.sg_list = &sge;
    wr.num_sge = 1;
    IB_CHECK0(ibv_post_recv(d->qp, &wr, &bad), "post_recv");
}

/* Pre-post a deep batch of recv WRs so the Direct reference never stalls on
 * RNR (receiver-not-ready) -- matching the plugin, which pre-posts PRE_RECV_N
 * at channel setup. Without this the naive per-iteration post makes the Direct
 * side spuriously slower, so the RTT row would understate KCCL's true cost. */
#define DIRECT_PREPOST 512
static void direct_prepost(direct_ib_t* d, int n)
{
    for (int i = 0; i < n; i++) direct_post_recv(d);
}

static void poll_one(struct ibv_cq* cq, const char* tag)
{
    struct ibv_wc wc;
    int n;
    do { n = ibv_poll_cq(cq, 1, &wc); } while (n == 0);
    if (n < 0 || wc.status != IBV_WC_SUCCESS) {
        fprintf(stderr, "[IB] %s poll failed: %s\n", tag,
                n < 0 ? "poll<0" : ibv_wc_status_str(wc.status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

/* raw WRITE_WITH_IMM len=0 (signal) on the direct QP */
static void direct_signal(direct_ib_t* d, uint32_t imm)
{
    struct ibv_send_wr wr, *bad;
    memset(&wr, 0, sizeof(wr));
    wr.opcode     = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.imm_data   = imm;
    wr.sg_list    = NULL;
    wr.num_sge    = 0;
    wr.send_flags = IBV_SEND_SIGNALED;
    IB_CHECK0(ibv_post_send(d->qp, &wr, &bad), "signal post_send");
    poll_one(d->scq, "signal-scq");
}

/* Must equal IB_MAX_UNSIGNALED in src/plugins/gpu_ib/kccl_plugin_gpu_ib.cu. */
#define DIRECT_MAX_UNSIGNALED 16

/* ib_put()'s device sync switch, read the same way as the plugin reads it. */
static int direct_put_sync_on(void)
{
    const char* e = getenv("KCCL_IB_PUT_SYNC");
    return (e && *e && *e == '0') ? 0 : 1;
}

/* Raw RDMA_WRITE of `bytes` on the PLUGIN QP (same QP ops->put() uses), into
 * the peer's shared buffer -- the Direct reference for put().  Mirrors
 * ib_put(): device sync, unsignaled post, every DIRECT_MAX_UNSIGNALED-th WR
 * signaled and drained.  `unsig` is the caller's running count, like the
 * plugin's per-channel counter. */
static void direct_put_sel(struct ibv_qp* qp, struct ibv_cq* scq,
                           void* local, size_t bytes, uint32_t lkey,
                           uint64_t raddr, uint32_t rkey, int put_sync, int* unsig)
{
    if (put_sync) cudaDeviceSynchronize();
    const int drain = (*unsig + 1 >= DIRECT_MAX_UNSIGNALED);
    struct ibv_sge sge = { (uint64_t)(uintptr_t)local, (uint32_t)bytes, lkey };
    struct ibv_send_wr wr, *bad;
    memset(&wr, 0, sizeof(wr));
    wr.opcode              = IBV_WR_RDMA_WRITE;
    wr.sg_list             = &sge;
    wr.num_sge             = 1;
    wr.send_flags          = drain ? IBV_SEND_SIGNALED : 0;
    wr.wr.rdma.remote_addr = raddr;
    wr.wr.rdma.rkey        = rkey;
    IB_CHECK0(ibv_post_send(qp, &wr, &bad), "put post_send");
    if (drain) { *unsig = 0; poll_one(scq, "put-scq"); }
    else       { (*unsig)++; }
}

/* Signaled zero-length RDMA_WRITE on `qp`: in-order completion on an RC QP
 * means its CQE retires every earlier unsignaled write.  Ends every timed put
 * loop, on both sides, so in-flight writes are inside the measurement. */
static void put_fence(struct ibv_qp* qp, struct ibv_cq* scq,
                      uint64_t raddr, uint32_t rkey)
{
    struct ibv_send_wr wr, *bad;
    memset(&wr, 0, sizeof(wr));
    wr.opcode              = IBV_WR_RDMA_WRITE;
    wr.sg_list             = NULL;
    wr.num_sge             = 0;
    wr.send_flags          = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = raddr;
    wr.wr.rdma.rkey        = rkey;
    IB_CHECK0(ibv_post_send(qp, &wr, &bad), "fence post_send");
    poll_one(scq, "fence-scq");
}


/* ─────────────────────────────────────────────────────────────────────────
 * Per-side median over NTRIALS trials, alternating order (see file header)
 * ───────────────────────────────────────────────────────────────────────── */
#define NTRIALS 5

typedef struct { const char* label; double direct_ns; double kccl_ns; } row_t;

static int cmp_d(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}
static double median(double* v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    return v[n / 2];
}
static void print_row(const row_t* r) {
    double ov = 100.0 * (r->kccl_ns - r->direct_ns) / r->direct_ns;
    printf("  %-24s  %12.1f  %12.1f   %+6.2f%%\n",
           r->label, r->direct_ns, r->kccl_ns, ov);
    printf("CSV: %s,%.2f,%.2f,%.4f\n", r->label, r->direct_ns, r->kccl_ns, ov);
}

/* ─────────────────────────────────────────────────────────────────────────
 * main
 * ───────────────────────────────────────────────────────────────────────── */
int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, nranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (nranks != 2) {
        if (rank == 0) fprintf(stderr, "[ERROR] run with exactly 2 ranks\n");
        MPI_Finalize();
        return 1;
    }
    int peer = 1 - rank;

    int         iters_put = (argc > 1) ? atoi(argv[1]) : 2000;
    int         iters_pp  = (argc > 2) ? atoi(argv[2]) : 20000;
    const char* ib_dev    = (argc > 3) ? argv[3] : "mlx5_0";
    int         ib_port   = (argc > 4) ? atoi(argv[4]) : 1;

    int ngpu = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ngpu));
    CUDA_CHECK(cudaSetDevice(0));   /* one rank per node → node-local GPU 0 */

    /* Single shared 128 MB GPU buffer (registered once, by the plugin). */
    void* gbuf = NULL;
    CUDA_CHECK(cudaMalloc(&gbuf, MAX_BYTES));
    CUDA_CHECK(cudaMemset(gbuf, 0xAB, MAX_BYTES));

    /* ── Direct PingPong reference bootstrap (tiny QP, 8-byte MR) ─────────── */
    direct_ib_t d;
    direct_open(&d, ib_dev, ib_port);

    /* ── KCCL IB plugin bootstrap (mirrors allreduce_hier.cu) ────────────── */
    kccl_plugin_ops_t* ops = kccl_plugin_register();
    IB_CHECKP(ops, "kccl_plugin_register");
    CKR(ops->init(NULL));
    CKR(ib_plugin_init_ib(ib_dev, ib_port));

    kccl_memory_t gmem = NULL;
    CKR(ops->mem_register(&gmem, gbuf, MAX_BYTES, KCCL_MEM_DEVICE));
    uint64_t g_raddr; uint32_t g_rkey;
    CKR(ib_plugin_get_mr_info(gmem, &g_raddr, &g_rkey));

    uint32_t p_qpn, p_psn;
    CKR(ib_plugin_pre_create_qp(peer, &p_qpn, &p_psn));
    uint16_t p_lid; uint8_t p_gid[16];
    CKR(ib_plugin_get_local_lid_gid(&p_lid, p_gid));

    /* ── Exchange all QP/buffer info in one MPI_Allgather ─────────────────── */
    exch_t me, all[2];
    memset(&me, 0, sizeof(me));
    me.d_lid   = d.port_attr.lid;
    me.d_qpn   = d.qp->qp_num;
    me.d_psn   = ((uint32_t)d.qp->qp_num ^ 0x5a5a) & 0xffffff;
    me.p_lid   = p_lid;
    memcpy(me.p_gid, p_gid, 16);
    me.p_qpn   = p_qpn;
    me.p_psn   = p_psn;
    me.g_raddr = g_raddr;
    me.g_rkey  = g_rkey;
    me.g_virt  = (uint64_t)(uintptr_t)gbuf;   /* GPU VA == RDMA addr (GPUDirect) */
    MPI_Allgather(&me, sizeof(me), MPI_BYTE, all, sizeof(me), MPI_BYTE,
                  MPI_COMM_WORLD);
    exch_t* r = &all[peer];

    /* Direct PingPong QP: connect + pre-post a deep recv batch (avoid RNR) */
    direct_connect(&d, r->d_lid, r->d_qpn, r->d_psn, me.d_psn);
    direct_prepost(&d, DIRECT_PREPOST);

    /* Plugin QP: register peer QP + peer buffer, then channel_create */
    ib_qp_connect_t pqp;
    memset(&pqp, 0, sizeof(pqp));
    pqp.lid = r->p_lid;
    memcpy(pqp.gid, r->p_gid, 16);
    pqp.qpn = r->p_qpn;
    pqp.psn = r->p_psn;
    CKR(ib_plugin_set_peer_qp(peer, &pqp));
    CKR(ib_plugin_set_peer_rbuf(peer, r->g_raddr, r->g_rkey,
                                       (void*)(uintptr_t)r->g_virt));

    kccl_channel_t ch = NULL;
    CKR(ops->channel_create(&ch, NULL, peer, KCCL_TRANSPORT_INTER_NODE));

    kccl_semaphore_t sem = NULL;
    CKR(ops->sem_create(&sem, NULL));
    CKR(ib_plugin_set_sem_rank(sem, rank));

    kccl_stream_t st = NULL;   /* default stream */

    /* Raw handles for the Direct put reference (same QP as ops->put()) */
    ib_channel_raw_t raw;
    CKR(ib_plugin_get_channel_raw(ch, &raw));
    uint32_t g_lkey = 0;
    CKR(ib_plugin_lkey_for(gbuf, &g_lkey));

    /* Buffer descriptors for ops->put(): local gbuf → peer gbuf (offset 0) */
    kccl_buffer_t lb = { .ptr = gbuf, .size = MAX_BYTES,
                          .dtype = KCCL_DTYPE_INT8, .count = MAX_BYTES };
    kccl_buffer_t rb = { .ptr = (void*)(uintptr_t)r->g_virt, .size = MAX_BYTES,
                          .dtype = KCCL_DTYPE_INT8, .count = MAX_BYTES };

    MPI_Barrier(MPI_COMM_WORLD);

    if (rank == 0) {
        printf("\n=== KCCL Primitive Dispatch Overhead — INTER-NODE (IB HDR) ===\n\n");
        printf("  dev=%s port=%d  iters_put=%d iters_pingpong=%d\n\n",
               ib_dev, ib_port, iters_put, iters_pp);
        printf("  %-24s  %12s  %12s   %s   (median of %d, order alternated)\n",
               "Operation", "Direct(ns)", "KCCL(ns)", "Overhead", NTRIALS);
        printf("  %s\n",
               "──────────────────────────────────────────────────────────────");
    }

    /* ── put rows: initiator (rank 0) writes, responder idles at barriers ── */
    const struct { const char* label; size_t bytes; int iters_div; } puts[] = {
        { "IB put 1KB",   1024,              1  },
        { "IB put 1MB",   1024 * 1024,       1  },
        { "IB put 128MB", 128 * 1024 * 1024, 20 },
    };
    const int put_sync = direct_put_sync_on();
    int direct_unsig = 0;      /* Direct side's running unsignaled count */
    if (rank == 0)
        printf("  put contract: unsignaled, every %d-th WR signaled, device sync %s\n\n",
               DIRECT_MAX_UNSIGNALED, put_sync ? "on (KCCL_IB_PUT_SYNC=1)" : "off");
    for (int p = 0; p < 3; p++) {
        int it = iters_put / puts[p].iters_div;
        if (it < 1) it = 1;
        size_t bytes = puts[p].bytes;
        double dt[NTRIALS], kt[NTRIALS];
        for (int t = 0; t < NTRIALS; t++) {
            int kccl_first = (t % 2);
            double dns = 0, kns = 0;
            MPI_Barrier(MPI_COMM_WORLD);
            for (int pass = 0; pass < 2; pass++) {
                int do_kccl = (pass == 0) ? kccl_first : !kccl_first;
                if (rank == 0) {
                    for (int i = 0; i < 20; i++) {   /* warmup */
                        if (do_kccl) ops->put(ch, peer, &lb, &rb, bytes, st);
                        else         direct_put_sel(raw.qp, raw.scq, gbuf, bytes,
                                                    g_lkey, raw.peer_raddr, raw.peer_rkey,
                                                    put_sync, &direct_unsig);
                    }
                    put_fence(raw.qp, raw.scq, raw.peer_raddr, raw.peer_rkey);
                    uint64_t t0 = now_ns();
                    for (int i = 0; i < it; i++) {
                        if (do_kccl) ops->put(ch, peer, &lb, &rb, bytes, st);
                        else         direct_put_sel(raw.qp, raw.scq, gbuf, bytes,
                                                    g_lkey, raw.peer_raddr, raw.peer_rkey,
                                                    put_sync, &direct_unsig);
                    }
                    put_fence(raw.qp, raw.scq, raw.peer_raddr, raw.peer_rkey);
                    double ns = (double)(now_ns() - t0) / it;
                    if (do_kccl) kns = ns; else dns = ns;
                }
                MPI_Barrier(MPI_COMM_WORLD);
            }
            dt[t] = dns; kt[t] = kns;
        }
        if (rank == 0) {
            row_t row = { puts[p].label, median(dt, NTRIALS), median(kt, NTRIALS) };
            print_row(&row);
        }
    }

    /* ── PingPong RTT: signal + wait round trip (rank0 initiates) ─────────── */
    {
        double dt[NTRIALS], kt[NTRIALS];
        /* The IB plugin's signal counters (g_sig_recv / sem->received) are
         * cumulative for the whole process and never reset, so the expected
         * value must increase monotonically across ALL ops->wait() calls in
         * this run -- resetting it per measurement would make wait() return
         * instantly and break the ping-pong lockstep. Both ranks run the same
         * KCCL branches in the same passes, so this stays in step across ranks. */
        uint64_t exp = 0;
        for (int t = 0; t < NTRIALS; t++) {
            int kccl_first = (t % 2);
            double dns = 0, kns = 0;
            for (int pass = 0; pass < 2; pass++) {
                int do_kccl = (pass == 0) ? kccl_first : !kccl_first;
                MPI_Barrier(MPI_COMM_WORLD);

                if (do_kccl) {
                    /* KCCL: ops->signal()/ops->wait() through the plugin */
                    for (int i = 0; i < 200; i++) {   /* warmup */
                        if (rank == 0) {
                            ops->signal(ch, peer, sem, st); exp++;
                            ops->wait(ch, peer, sem, exp, 5000000, st);
                        } else {
                            exp++;
                            ops->wait(ch, peer, sem, exp, 5000000, st);
                            ops->signal(ch, peer, sem, st);
                        }
                    }
                    MPI_Barrier(MPI_COMM_WORLD);
                    uint64_t t0 = now_ns();
                    for (int i = 0; i < iters_pp; i++) {
                        if (rank == 0) {
                            ops->signal(ch, peer, sem, st); exp++;
                            ops->wait(ch, peer, sem, exp, 5000000, st);
                        } else {
                            exp++;
                            ops->wait(ch, peer, sem, exp, 5000000, st);
                            ops->signal(ch, peer, sem, st);
                        }
                    }
                    if (rank == 0) kns = (double)(now_ns() - t0) / iters_pp;
                } else {
                    /* Direct: raw WRITE_WITH_IMM + recv-CQ poll on the tiny QP.
                     * No GPU sync: ib_signal() does not issue one. */
                    /* recv WRs are pre-posted (DIRECT_PREPOST) and replenished
                     * one-per-consumed after each poll, keeping the queue deep. */
                    for (int i = 0; i < 200; i++) {   /* warmup */
                        if (rank == 0) {
                            direct_signal(&d, (uint32_t)peer);
                            poll_one(d.rcq, "pp-warm-rcq");
                            direct_post_recv(&d);
                        } else {
                            poll_one(d.rcq, "pp-warm-rcq");
                            direct_post_recv(&d);
                            direct_signal(&d, (uint32_t)peer);
                        }
                    }
                    MPI_Barrier(MPI_COMM_WORLD);
                    uint64_t t0 = now_ns();
                    for (int i = 0; i < iters_pp; i++) {
                        if (rank == 0) {
                            direct_signal(&d, (uint32_t)peer);
                            poll_one(d.rcq, "pp-rcq");
                            direct_post_recv(&d);
                        } else {
                            poll_one(d.rcq, "pp-rcq");
                            direct_post_recv(&d);
                            direct_signal(&d, (uint32_t)peer);
                        }
                    }
                    if (rank == 0) dns = (double)(now_ns() - t0) / iters_pp;
                }
                MPI_Barrier(MPI_COMM_WORLD);
            }
            dt[t] = dns; kt[t] = kns;
        }
        if (rank == 0) {
            row_t row = { "IB PingPong RTT", median(dt, NTRIALS), median(kt, NTRIALS) };
            print_row(&row);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    if (rank == 0) {
        printf("\n  Note: 'Overhead' = (KCCL - Direct) / Direct * 100%%.\n");
        printf("  The CSV: lines above can be collected into a CSV file (inter-node block).\n\n");
    }

    /* ── cleanup ─────────────────────────────────────────────────────────── */
    ops->sem_destroy(sem);
    ops->channel_destroy(ch);
    ops->mem_deregister(gmem);
    ops->finalize();

    ibv_destroy_qp(d.qp);
    ibv_dereg_mr(d.dummy_mr);
    ibv_destroy_cq(d.scq);
    ibv_destroy_cq(d.rcq);
    ibv_dealloc_pd(d.pd);
    ibv_close_device(d.ctx);

    cudaFree(gbuf);
    MPI_Finalize();
    return 0;
}
