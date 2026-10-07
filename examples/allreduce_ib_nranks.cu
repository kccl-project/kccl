/*
 * allreduce_ib_nranks.cu — KCCL N-rank Ring AllReduce via GPUDirect RDMA
 *
 * Uses the ibverbs API directly; with nvidia-peermem the IB NIC DMAs GPU
 * memory.  Generalises allreduce_ib_rdma.cu (N=2 only) to N ranks (2<=N<=8).
 *
 * Algorithm: Ring AllReduce
 *   Phase 1 - ReduceScatter (N-1 steps):
 *     In step s, rank i sends chunk (i-s+N)%N to the scratch buffer of its
 *     right neighbour (i+1)%N, then
 *     d_data[recv_chunk * cs] += d_scratch[0..cs),  recv_chunk = (i-s-1+N)%N
 *   Phase 2 - AllGather (N-1 steps):
 *     In step s, rank i sends chunk (i-s+1+N)%N to the matching offset of the
 *     right neighbour's data buffer.
 *
 * QP topology: RC QPs, one per peer
 *   Each rank creates N-1 RC QPs (one per peer); only the ring neighbours are
 *   connected.  Send CQs are per peer, the recv CQ is shared.
 *
 * Prerequisites:
 *   sudo apt install -y libibverbs-dev libopenmpi-dev
 *   sudo modprobe nvidia-peermem
 *   ibstat   # check for an Active port
 *
 * Build:
 *   nvcc -O2 -Xcompiler -fopenmp \
 *        allreduce_ib_nranks.cu \
 *        -lmpi -libverbs -lcudart \
 *        -o allreduce_ib_nranks
 *
 * Usage:
 *   mpirun -np N --hostfile hostfile --map-by slot \
 *       ./allreduce_ib_nranks <nelem> <iters> <warmup> [ib_dev] [ib_port]
 *
 *   nelem   : number of float elements (rounded down to a multiple of N, default: 4194304)
 *   iters   : iterations (default: 100)
 *   warmup  : warmup iterations (default: 20)
 *   ib_dev  : IB device name (default: mlx5_0)
 *   ib_port : IB port number (default: 1)
 *
 * Output (rank 0, stdout):
 *   one CSV line: size_bytes,size_label,nelem,avg_us,algo_gbps,bus_gbps,pass,mode,nranks
 */

#include <mpi.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <sys/time.h>
#include <errno.h>
#include <unistd.h>

/* ── Constants ───────────────────────────────────────────────────────────────── */
#define MAX_NRANKS  8
#define MAX_WR      256   /* max send/recv WRs per QP */

/* ── Macros ─────────────────────────────────────────────────────────────── */
#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERR] %s:%d  %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(_e)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

#define IB_CHECK(expr) do { \
    int _r = (int)(intptr_t)(expr); \
    if (_r) { \
        fprintf(stderr, "[IB ERR]  %s:%d  ret=%d errno=%d (%s)\n", \
                __FILE__, __LINE__, _r, errno, strerror(errno)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

#define IB_CHECKP(ptr, msg) do { \
    if (!(ptr)) { \
        fprintf(stderr, "[IB ERR]  %s:%d  %s  errno=%d (%s)\n", \
                __FILE__, __LINE__, (msg), errno, strerror(errno)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

/* ── GPU kernels ────────────────────────────────────────────────────────────── */
__global__ void k_reduce(float *dst, const float *src, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_fill(float *buf, size_t n, float val)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = val;
}

/* ── QP exchange structure ─────────────────────────────────────────────────────── */
/*
 * Information broadcast by rank i:
 *   qpn[j] : QP number that rank i created for talking to peer j.
 *            Peer j connects its own slot-i QP to this rank's qpn[i].
 *   psn[j] : initial PSN of that QP.
 */
typedef struct {
    uint16_t lid;
    uint32_t qpn[MAX_NRANKS];   /* slot j: rank i's QPN for peer j */
    uint32_t psn[MAX_NRANKS];   /* slot j: rank i's PSN for peer j */
    uint64_t data_raddr;        /* d_data GPU pointer (remote write address) */
    uint32_t data_rkey;
    uint64_t scratch_raddr;     /* d_scratch GPU pointer */
    uint32_t scratch_rkey;
} rank_info_t;

/* ── IB context ─────────────────────────────────────────────────────────── */
typedef struct {
    struct ibv_context  *ctx;
    struct ibv_pd       *pd;
    struct ibv_cq       *scq[MAX_NRANKS]; /* per-peer send CQ */
    struct ibv_cq       *rcq;             /* recv CQ (shared) */
    struct ibv_qp       *qp[MAX_NRANKS];  /* per-peer RC QP */
    struct ibv_mr       *mr_data;
    struct ibv_mr       *mr_scratch;
    struct ibv_port_attr port_attr;
    int                  ib_port;

    rank_info_t          local;

    /* remote peer info (filled after MPI Allgather) */
    uint64_t remote_data_raddr[MAX_NRANKS];
    uint32_t remote_data_rkey[MAX_NRANKS];
    uint64_t remote_scratch_raddr[MAX_NRANKS];
    uint32_t remote_scratch_rkey[MAX_NRANKS];
    uint16_t remote_lid[MAX_NRANKS];
} ib_ctx_t;

/* ── IB initialisation ───────────────────────────────────────────────────────────── */
/*
 * Open the device, register the GPU memory MRs and create N-1 RC QPs in the
 * INIT state.  Fills the qpn/psn arrays of the local rank_info_t (the peer
 * index is the ring slot number).
 */
static void ib_open(ib_ctx_t   *ib,
                    const char *dev_name,
                    int         ib_port,
                    float      *d_data,    size_t data_bytes,
                    float      *d_scratch, size_t scratch_bytes,
                    int         rank,
                    int         nranks)
{
    memset(ib, 0, sizeof(*ib));
    ib->ib_port = ib_port;

    /* ── Device lookup ────────────────────────────────────────────────────────── */
    struct ibv_device **dev_list = ibv_get_device_list(NULL);
    IB_CHECKP(dev_list, "ibv_get_device_list");

    struct ibv_device *found = NULL;
    for (int i = 0; dev_list[i]; i++) {
        if (strcmp(ibv_get_device_name(dev_list[i]), dev_name) == 0) {
            found = dev_list[i];
            break;
        }
    }
    if (!found) {
        fprintf(stderr, "[ERROR] IB device '%s' not found. Available devices:\n", dev_name);
        for (int i = 0; dev_list[i]; i++)
            fprintf(stderr, "         %s\n", ibv_get_device_name(dev_list[i]));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    ib->ctx = ibv_open_device(found);
    ibv_free_device_list(dev_list);
    IB_CHECKP(ib->ctx, "ibv_open_device");

    IB_CHECK(ibv_query_port(ib->ctx, ib_port, &ib->port_attr));

    ib->pd = ibv_alloc_pd(ib->ctx);
    IB_CHECKP(ib->pd, "ibv_alloc_pd");

    /* ── Create the shared recv CQ ───────────────────────────────────────────────── */
    ib->rcq = ibv_create_cq(ib->ctx, MAX_WR * MAX_NRANKS, NULL, NULL, 0);
    IB_CHECKP(ib->rcq, "ibv_create_cq (recv shared)");

    /* ── Register GPU MRs ─────────────────────────────────────────────────────── */
    int mr_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                   IBV_ACCESS_REMOTE_READ;

    ib->mr_data = ibv_reg_mr(ib->pd, d_data, data_bytes, mr_flags);
    if (!ib->mr_data) {
        fprintf(stderr,
            "[ERROR] ibv_reg_mr failed (GPU data buffer)\n"
            "        Check that nvidia-peermem is loaded: lsmod | grep nvidia_peermem\n"
            "        Fix: sudo modprobe nvidia-peermem\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    ib->mr_scratch = ibv_reg_mr(ib->pd, d_scratch, scratch_bytes, mr_flags);
    if (!ib->mr_scratch) {
        fprintf(stderr, "[ERROR] ibv_reg_mr failed (GPU scratch buffer)\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ── Fill the basic local rank_info fields ───────────────────────────────── */
    ib->local.lid           = ib->port_attr.lid;
    ib->local.data_raddr    = (uint64_t)(uintptr_t)d_data;
    ib->local.data_rkey     = ib->mr_data->rkey;
    ib->local.scratch_raddr = (uint64_t)(uintptr_t)d_scratch;
    ib->local.scratch_rkey  = ib->mr_scratch->rkey;

    srand((unsigned)(getpid() + rank * 1000));

    /* ── Create per-peer send CQs and RC QPs ───────────────────────────────────── */
    for (int p = 0; p < nranks; p++) {
        if (p == rank) {
            /* own slot: unused, keep zero */
            ib->local.qpn[p] = 0;
            ib->local.psn[p] = 0;
            ib->scq[p]       = NULL;
            ib->qp[p]        = NULL;
            continue;
        }

        ib->scq[p] = ibv_create_cq(ib->ctx, MAX_WR, NULL, NULL, 0);
        IB_CHECKP(ib->scq[p], "ibv_create_cq (send per-peer)");

        struct ibv_qp_init_attr qa;
        memset(&qa, 0, sizeof(qa));
        qa.send_cq          = ib->scq[p];
        qa.recv_cq          = ib->rcq;
        qa.qp_type          = IBV_QPT_RC;
        qa.cap.max_send_wr  = MAX_WR;
        qa.cap.max_recv_wr  = MAX_WR;
        qa.cap.max_send_sge = 1;
        qa.cap.max_recv_sge = 1;
        qa.sq_sig_all       = 0;

        ib->qp[p] = ibv_create_qp(ib->pd, &qa);
        IB_CHECKP(ib->qp[p], "ibv_create_qp");

        /* QP → INIT */
        struct ibv_qp_attr a;
        memset(&a, 0, sizeof(a));
        a.qp_state        = IBV_QPS_INIT;
        a.pkey_index      = 0;
        a.port_num        = ib_port;
        a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                            IBV_ACCESS_LOCAL_WRITE;
        IB_CHECK(ibv_modify_qp(ib->qp[p], &a,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS));

        ib->local.qpn[p] = ib->qp[p]->qp_num;
        ib->local.psn[p] = (uint32_t)rand() & 0xffffffu;
    }
}

/* ── QP info exchange (MPI Allgather) ───────────────────────────────────────── */
/*
 * Gather every rank's rank_info_t into all[].
 * For rank i's QP towards peer j:
 *   remote QPN = all[j].qpn[i]   (the QP peer j created in slot i)
 *   remote LID = all[j].lid
 */
static void exchange_info(ib_ctx_t      *ib,
                          rank_info_t   *all,   /* size nranks */
                          int            nranks)
{
    MPI_Allgather(&ib->local, sizeof(rank_info_t), MPI_BYTE,
                   all,        sizeof(rank_info_t), MPI_BYTE, MPI_COMM_WORLD);

    /* cache remote addresses/keys */
    for (int p = 0; p < nranks; p++) {
        ib->remote_data_raddr[p]    = all[p].data_raddr;
        ib->remote_data_rkey[p]     = all[p].data_rkey;
        ib->remote_scratch_raddr[p] = all[p].scratch_raddr;
        ib->remote_scratch_rkey[p]  = all[p].scratch_rkey;
        ib->remote_lid[p]           = all[p].lid;
    }
}

/* ── QP connection (INIT → RTR → RTS) ────────────────────────────────────────── */
static void ib_connect(ib_ctx_t          *ib,
                       const rank_info_t *all,
                       int                rank,
                       int                nranks)
{
    /* Ring AllReduce only talks to the ring neighbours (left/right), so only
     * those QPs are connected.  Trying to connect a non-neighbour peer on the
     * same node can make ibv_modify_qp(RTR) fail due to IB loopback issues. */
    int left  = (rank - 1 + nranks) % nranks;
    int right = (rank + 1) % nranks;

    for (int p = 0; p < nranks; p++) {
        if (p == rank) continue;
        if (p != left && p != right) continue;  /* connect ring neighbours only */

        /* all[p].qpn[rank]: QP number peer p created for talking to this rank */
        uint32_t remote_qpn = all[p].qpn[rank];
        uint32_t remote_psn = all[p].psn[rank];
        uint16_t remote_lid = all[p].lid;

        /* INIT → RTR */
        {
            struct ibv_qp_attr a;
            memset(&a, 0, sizeof(a));
            a.qp_state              = IBV_QPS_RTR;
            a.path_mtu              = IBV_MTU_4096;
            a.dest_qp_num           = remote_qpn;
            a.rq_psn                = remote_psn;
            a.max_dest_rd_atomic    = 1;
            a.min_rnr_timer         = 12;
            a.ah_attr.is_global     = 0;
            a.ah_attr.dlid          = remote_lid;
            a.ah_attr.sl            = 0;
            a.ah_attr.src_path_bits = 0;
            a.ah_attr.port_num      = ib->ib_port;
            IB_CHECK(ibv_modify_qp(ib->qp[p], &a,
                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER));
        }

        /* RTR → RTS */
        {
            struct ibv_qp_attr a;
            memset(&a, 0, sizeof(a));
            a.qp_state      = IBV_QPS_RTS;
            a.timeout       = 14;
            a.retry_cnt     = 7;
            a.rnr_retry     = 7;
            a.sq_psn        = ib->local.psn[p];
            a.max_rd_atomic = 1;
            IB_CHECK(ibv_modify_qp(ib->qp[p], &a,
                IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC));
        }
    }
}

/* ── recv WR pre-post (to receive RDMA_WRITE_WITH_IMM notifications) ─────────────────── */
static void post_recv(struct ibv_qp *qp)
{
    struct ibv_recv_wr rwr, *bad;
    memset(&rwr, 0, sizeof(rwr));
    rwr.sg_list = NULL;
    rwr.num_sge = 0;
    IB_CHECK(ibv_post_recv(qp, &rwr, &bad));
}

/* ── RDMA_WRITE_WITH_IMM send (asynchronous) ──────────────────────────────────── */
static void rdma_write_imm(struct ibv_qp *qp,
                            uint32_t       lkey,
                            void          *lbuf,
                            size_t         bytes,
                            uint64_t       raddr,
                            uint32_t       rkey,
                            uint32_t       imm)
{
    struct ibv_sge sge;
    sge.addr   = (uint64_t)(uintptr_t)lbuf;
    sge.length = (uint32_t)bytes;
    sge.lkey   = lkey;

    struct ibv_send_wr wr, *bad;
    memset(&wr, 0, sizeof(wr));
    wr.opcode              = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.send_flags          = IBV_SEND_SIGNALED;
    wr.imm_data            = imm;
    wr.wr.rdma.remote_addr = raddr;
    wr.wr.rdma.rkey        = rkey;
    wr.sg_list             = &sge;
    wr.num_sge             = 1;

    IB_CHECK(ibv_post_send(qp, &wr, &bad));
}

/* ── CQ polling ─────────────────────────────────────────────────────────── */
static void poll_cq(struct ibv_cq *cq, int n, const char *tag)
{
    struct ibv_wc wc;
    int done = 0;
    while (done < n) {
        int ret = ibv_poll_cq(cq, 1, &wc);
        if (ret < 0) {
            fprintf(stderr, "[ERROR] ibv_poll_cq failed (%s)\n", tag);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (ret == 0) continue;
        if (wc.status != IBV_WC_SUCCESS) {
            fprintf(stderr, "[ERROR] WC %s status=%d (%s)\n",
                    tag, wc.status, ibv_wc_status_str(wc.status));
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        done++;
    }
}

/* ── N-rank Ring AllReduce (GPUDirect RDMA) ─────────────────────────────── */
/*
 * Chunk layout:
 *   chunk c = d_data[c * cs .. (c+1) * cs),  cs = nelem / nranks (elements)
 *
 * Ring topology:
 *   right neighbour = (rank + 1) % nranks
 *   left  neighbour = (rank - 1 + nranks) % nranks
 *
 * Phase 1: ReduceScatter — N-1 steps
 *   step s (0-based):
 *     send:   my chunk send_c = (rank - s + nranks) % nranks
 *             → right's scratch buffer (size cs)
 *     recv:   left signals completion via RDMA_WRITE_WITH_IMM
 *     reduce: recv_c = (rank - s - 1 + nranks) % nranks
 *             d_data[recv_c * cs] += d_scratch[0 .. cs)  (single scratch slot)
 *
 * Phase 2: AllGather — N-1 steps
 *   step s (0-based):
 *     send:   my chunk send_c = (rank - s + 1 + nranks) % nranks
 *             → right's data buffer at offset send_c * cs
 *     recv:   chunk recv_c = (rank - s + nranks) % nranks arrives from left
 */
static void ring_allreduce_gdr(ib_ctx_t *ib,
                                float    *d_data,
                                float    *d_scratch,
                                int       rank,
                                int       nranks,
                                size_t    nelem)
{
    size_t cs        = nelem / nranks;         /* elements per chunk */
    size_t cs_bytes  = cs * sizeof(float);
    int    right     = (rank + 1) % nranks;
    int    left      = (rank - 1 + nranks) % nranks;
    int    tpb       = 256;
    int    bpg       = (int)((cs + tpb - 1) / tpb);

    /* ── Phase 1: ReduceScatter ─────────────────────────────────────────── */
    /* A single scratch slot is used.
     * RDMA_WRITE_WITH_IMM writes the data into remote GPU memory immediately,
     * even without a posted recv WR.  Therefore the k_reduce of step s must be
     * complete before left overwrites scratch[0] with step s+1 data.  The
     * MPI_Barrier forces every rank to finish the GPU work of the current step
     * before the next one starts, which prevents that race. */
    for (int s = 0; s < nranks - 1; s++) {
        int send_c = ((rank - s) % nranks + nranks) % nranks;
        int recv_c = ((rank - s - 1) % nranks + nranks) % nranks;

        /* prepare to receive the RDMA_WRITE_WITH_IMM from left */
        post_recv(ib->qp[left]);

        /* send my chunk into right's single scratch slot */
        rdma_write_imm(ib->qp[right],
                       ib->mr_data->lkey,
                       d_data + (size_t)send_c * cs,
                       cs_bytes,
                       ib->remote_scratch_raddr[right],
                       ib->remote_scratch_rkey[right],
                       (uint32_t)s);

        poll_cq(ib->scq[right], 1, "rs-send");
        poll_cq(ib->rcq,        1, "rs-recv");

        /* GPU reduce: d_data[recv_c] += scratch[0] */
        k_reduce<<<bpg, tpb>>>(d_data + (size_t)recv_c * cs,
                                d_scratch, cs);
        CUDA_CHECK(cudaDeviceSynchronize());

        /* prevent the inter-step race: every rank finishes this step before the next */
        MPI_Barrier(MPI_COMM_WORLD);
    }

    /* ── Phase 2: AllGather ─────────────────────────────────────────────── */
    for (int s = 0; s < nranks - 1; s++) {
        int send_c = ((rank - s + 1) % nranks + nranks) % nranks;

        /* prepare to receive the RDMA_WRITE_WITH_IMM from left */
        post_recv(ib->qp[left]);

        /* write directly into right's data buffer at offset send_c */
        rdma_write_imm(ib->qp[right],
                       ib->mr_data->lkey,
                       d_data + (size_t)send_c * cs,
                       cs_bytes,
                       ib->remote_data_raddr[right] + (uint64_t)send_c * cs_bytes,
                       ib->remote_data_rkey[right],
                       (uint32_t)(nranks + s));

        poll_cq(ib->scq[right], 1, "ag-send");
        poll_cq(ib->rcq,        1, "ag-recv");
    }

    CUDA_CHECK(cudaDeviceSynchronize());
}

/* ── Result verification ───────────────────────────────────────────────────────────── */
static int verify_buf(float *d_buf, size_t nelem, float expected)
{
    float *h = (float *)malloc(nelem * sizeof(float));
    if (!h) { fprintf(stderr, "[ERROR] malloc failed\n"); return 0; }
    CUDA_CHECK(cudaMemcpy(h, d_buf, nelem * sizeof(float), cudaMemcpyDeviceToHost));
    int errs = 0;
    for (size_t i = 0; i < nelem; i++) {
        if (fabsf(h[i] - expected) > 1e-3f) {
            if (errs < 5)
                fprintf(stderr, "  [FAIL] buf[%zu]=%.4f expected %.4f\n",
                        i, h[i], expected);
            errs++;
        }
    }
    free(h);
    return (errs == 0);
}

/* ── Build size_label (e.g. "16MB", "1.5GB") ──────────────────────────────── */
static void size_label(size_t bytes, char *out, size_t outlen)
{
    if (bytes >= (size_t)1 << 30)
        snprintf(out, outlen, "%.1fGB", (double)bytes / (1 << 30));
    else if (bytes >= (size_t)1 << 20)
        snprintf(out, outlen, "%.1fMB", (double)bytes / (1 << 20));
    else if (bytes >= (size_t)1 << 10)
        snprintf(out, outlen, "%.1fKB", (double)bytes / (1 << 10));
    else
        snprintf(out, outlen, "%zuB", bytes);
}

/* ── main ────────────────────────────────────────────────────────────────── */
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, nranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    if (nranks < 2 || nranks > MAX_NRANKS) {
        if (rank == 0)
            fprintf(stderr, "[ERROR] 2 <= N <= %d ranks required (got %d)\n",
                    MAX_NRANKS, nranks);
        MPI_Finalize();
        return 1;
    }

    /* ── Argument parsing ─────────────────────────────────────────────────────────── */
    size_t      nelem   = (argc > 1) ? (size_t)atol(argv[1]) : 4194304;
    int         iters   = (argc > 2) ? atoi(argv[2]) : 100;
    int         warmup  = (argc > 3) ? atoi(argv[3]) : 20;
    const char *ib_dev  = (argc > 4) ? argv[4] : "mlx5_0";
    int         ib_port = (argc > 5) ? atoi(argv[5]) : 1;

    /* nelem must be a multiple of nranks */
    nelem -= nelem % (size_t)nranks;
    if (nelem == 0) {
        if (rank == 0) fprintf(stderr, "[ERROR] nelem is too small\n");
        MPI_Finalize();
        return 1;
    }

    size_t data_bytes    = nelem * sizeof(float);
    /* scratch: a single slot of one chunk (cs floats).
     * Each step is fully synchronised as poll_cq(rcq) → k_reduce →
     * cudaDeviceSynchronize, so the current slot is consumed before the RDMA
     * write of the next step begins. */
    size_t scratch_bytes = (nelem / (size_t)nranks) * sizeof(float);

    /* ── GPU device selection (by local_rank) ─────────────────────────────────── */
    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &local_comm);
    int local_rank;
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    int ngpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ngpus));
    int gpu_id = (ngpus > 0) ? (local_rank % ngpus) : 0;
    CUDA_CHECK(cudaSetDevice(gpu_id));

    if (rank == 0) {
        printf("\n");
        printf("=== KCCL GPUDirect RDMA N-rank Ring AllReduce ===\n");
        printf("  nranks     : %d\n", nranks);
        printf("  IB device  : %s  port %d\n", ib_dev, ib_port);
        printf("  nelem      : %zu floats  (%.1f MB)\n", nelem, data_bytes / 1e6);
        printf("  iters      : %d  warmup: %d\n", iters, warmup);
        printf("  chunk_size : %zu floats  (%.1f KB)\n",
               nelem / nranks,
               (double)(nelem / nranks) * sizeof(float) / 1024.0);
        fflush(stdout);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    printf("  rank %d: GPU %d  local_rank %d\n", rank, gpu_id, local_rank);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── GPU memory allocation ───────────────────────────────────────────────────── */
    float *d_data, *d_scratch;
    CUDA_CHECK(cudaMalloc(&d_data,    data_bytes));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

    /* ── IB initialisation ─────────────────────────────────────────────────────────── */
    ib_ctx_t ib;
    ib_open(&ib, ib_dev, ib_port,
            d_data, data_bytes, d_scratch, scratch_bytes,
            rank, nranks);

    /* ── QP info exchange ─────────────────────────────────────────────────────── */
    rank_info_t *all = (rank_info_t *)malloc(nranks * sizeof(rank_info_t));
    if (!all) { fprintf(stderr, "[ERROR] malloc\n"); MPI_Abort(MPI_COMM_WORLD,1); }

    exchange_info(&ib, all, nranks);

    if (rank == 0) {
        printf("\n  QP table (peer j → QPN from rank 0):\n");
        for (int p = 0; p < nranks; p++)
            if (p != 0)
                printf("    peer %d: LID=%d QPN=%u\n",
                       p, all[p].lid, all[p].qpn[0]);
        fflush(stdout);
    }

    /* ── QP connection ────────────────────────────────────────────────────────────── */
    ib_connect(&ib, all, rank, nranks);
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Verification ──────────────────────────────────────────────────────────────── */
    {
        int bpg = (int)((nelem + 255) / 256);
        /* rank i fills with (i+1).0f → AllReduce sum = 1+2+...+N = N*(N+1)/2 */
        float fill_val = (float)(rank + 1);
        float expected = (float)(nranks * (nranks + 1) / 2);

        k_fill<<<bpg, 256>>>(d_data, nelem, fill_val);
        CUDA_CHECK(cudaDeviceSynchronize());

        ring_allreduce_gdr(&ib, d_data, d_scratch, rank, nranks, nelem);
        MPI_Barrier(MPI_COMM_WORLD);

        int ok = verify_buf(d_data, nelem, expected);
        int ok_all;
        MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (rank == 0) {
            printf("  Verify     : %s  (expected sum=%.0f for %d ranks)\n",
                   ok_all ? "[PASS]" : "[FAIL]", expected, nranks);
            fflush(stdout);
        }
        if (!ok_all) {
            free(all);
            MPI_Finalize();
            return 1;
        }
    }

    /* ── Warmup ─────────────────────────────────────────────────────────────── */
    for (int i = 0; i < warmup; i++) {
        int bpg = (int)((nelem + 255) / 256);
        k_fill<<<bpg, 256>>>(d_data, nelem, 1.0f);
        CUDA_CHECK(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);
        ring_allreduce_gdr(&ib, d_data, d_scratch, rank, nranks, nelem);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Measurement ──────────────────────────────────────────────────────────────── */
    double total_us = 0.0;
    for (int i = 0; i < iters; i++) {
        int bpg = (int)((nelem + 255) / 256);
        k_fill<<<bpg, 256>>>(d_data, nelem, 1.0f);
        CUDA_CHECK(cudaDeviceSynchronize());

        /* start the timer after all ranks are synchronised */
        MPI_Barrier(MPI_COMM_WORLD);

        struct timeval t0, t1;
        gettimeofday(&t0, NULL);

        ring_allreduce_gdr(&ib, d_data, d_scratch, rank, nranks, nelem);

        gettimeofday(&t1, NULL);
        double elapsed = (t1.tv_sec - t0.tv_sec) * 1e6
                       + (t1.tv_usec - t0.tv_usec);

        /* worst case: use the slowest rank's time */
        double max_elapsed;
        MPI_Allreduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);
        total_us += max_elapsed;
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Result output (rank 0) ─────────────────────────────────────────────────── */
    if (rank == 0) {
        double avg_us   = total_us / iters;
        double size_gb  = (double)data_bytes / 1e9;

        /* AlgoBW = message_size / time */
        double algo_gbps = size_gb / (avg_us * 1e-6);

        /* BusBW = AlgoBW × 2*(N-1)/N  (ring bus-bandwidth formula) */
        double bus_gbps  = algo_gbps * 2.0 * (nranks - 1) / nranks;

        /* pass flag (verification already passed, so 1) */
        int pass = 1;

        char label[32];
        size_label(data_bytes, label, sizeof(label));

        /* human-readable summary */
        printf("\n");
        printf("  Avg latency : %.2f us\n", avg_us);
        printf("  AlgoBW      : %.3f GB/s\n", algo_gbps);
        printf("  BusBW       : %.3f GB/s\n", bus_gbps);
        printf("\n");

        /* One CSV line (for pipe capture) — column order: size_bytes,size_label,nelem,avg_us,algo_gbps,bus_gbps,pass,mode,nranks */
        printf("%zu,%s,%zu,%.2f,%.3f,%.3f,%s,kccl-ib-GDR-nranks%d,%d\n",
               data_bytes, label, nelem,
               avg_us, algo_gbps, bus_gbps,
               pass ? "PASS" : "FAIL", nranks, nranks);
        fflush(stdout);
    }

    /* ── Cleanup ──────────────────────────────────────────────────────────────── */
    free(all);

    for (int p = 0; p < nranks; p++) {
        if (p == rank) continue;
        ibv_destroy_qp(ib.qp[p]);
        ibv_destroy_cq(ib.scq[p]);
    }
    ibv_destroy_cq(ib.rcq);
    ibv_dereg_mr(ib.mr_scratch);
    ibv_dereg_mr(ib.mr_data);
    ibv_dealloc_pd(ib.pd);
    ibv_close_device(ib.ctx);

    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_data));

    MPI_Finalize();
    return 0;
}
