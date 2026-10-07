/*
 * allreduce_ib_rdma.cu — KCCL inter-node GPUDirect RDMA AllReduce
 *
 * Uses the ibverbs API directly; with nvidia-peermem the IB NIC DMAs GPU
 * memory.  MPI is used only for the QP information exchange (control plane) —
 * the data itself moves via ibverbs RDMA_WRITE.
 *
 * Implements the "GPU DirectRDMA" transport level (L1) of the KCCL architecture.
 *
 * Prerequisites:
 *   sudo apt install -y libibverbs-dev
 *   sudo modprobe nvidia-peermem
 *   ibstat  # check for an Active port
 *
 * Usage:
 *   mpirun -np 2 --hostfile hostfile --map-by node \
 *       --mca pml ucx -x LD_LIBRARY_PATH \
 *       ./allreduce_ib_rdma <nelem> <iters> <warmup> [ib_dev] [ib_port]
 *
 *   nelem   : number of float elements (default: 4194304 = 16MB)
 *   iters   : iterations (default: 100)
 *   warmup  : warmup iterations (default: 20)
 *   ib_dev  : IB device name (default: mlx5_0)
 *   ib_port : IB port number (default: 1)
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

#define MAX_WR  128

/* ── QP exchange info ────────────────────────────────────────────────────────── */
typedef struct {
    uint16_t lid;
    uint32_t qpn;
    uint32_t psn;
    uint64_t data_raddr;     /* remote address of the GPU data buffer */
    uint32_t data_rkey;
    uint64_t scratch_raddr;  /* remote address of the GPU scratch buffer (ReduceScatter receive) */
    uint32_t scratch_rkey;
} qp_info_t;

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

/* ── IB context ─────────────────────────────────────────────────────────── */
typedef struct {
    struct ibv_context  *ctx;
    struct ibv_pd       *pd;
    struct ibv_cq       *scq;     /* send CQ */
    struct ibv_cq       *rcq;     /* recv CQ */
    struct ibv_qp       *qp;
    struct ibv_mr       *mr_data;    /* GPU data buffer MR (full size) */
    struct ibv_mr       *mr_scratch; /* GPU scratch buffer MR (half size) */
    struct ibv_port_attr port_attr;
    int                  ib_port;
    qp_info_t            local;
    qp_info_t            remote;
} ib_ctx_t;

/* ── IB initialisation ───────────────────────────────────────────────────────────── */
static void ib_open(ib_ctx_t *ib, const char *dev_name, int ib_port,
                    float *d_data,    size_t data_bytes,
                    float *d_scratch, size_t scratch_bytes,
                    int rank)
{
    memset(ib, 0, sizeof(*ib));
    ib->ib_port = ib_port;

    /* look up the device by name */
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

    ib->scq = ibv_create_cq(ib->ctx, MAX_WR, NULL, NULL, 0);
    ib->rcq = ibv_create_cq(ib->ctx, MAX_WR, NULL, NULL, 0);
    IB_CHECKP(ib->scq, "ibv_create_cq (send)");
    IB_CHECKP(ib->rcq, "ibv_create_cq (recv)");

    /*
     * Register the GPU memory MRs.
     * The nvidia-peermem kernel module must be loaded for a GPU pointer to be
     * registrable as an IB MR.
     */
    int mr_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                   IBV_ACCESS_REMOTE_READ;
    ib->mr_data = ibv_reg_mr(ib->pd, d_data, data_bytes, mr_flags);
    if (!ib->mr_data) {
        fprintf(stderr,
            "[ERROR] ibv_reg_mr failed (GPU data buffer)\n"
            "        nvidia-peermem is not loaded or GPU pointer registration is not permitted\n"
            "        Check: lsmod | grep nvidia_peermem\n"
            "        Fix:   sudo modprobe nvidia-peermem\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    ib->mr_scratch = ibv_reg_mr(ib->pd, d_scratch, scratch_bytes, mr_flags);
    if (!ib->mr_scratch) {
        fprintf(stderr, "[ERROR] ibv_reg_mr failed (GPU scratch buffer)\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* create the QP (RC type) */
    struct ibv_qp_init_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.send_cq          = ib->scq;
    qa.recv_cq          = ib->rcq;
    qa.qp_type          = IBV_QPT_RC;
    qa.cap.max_send_wr  = MAX_WR;
    qa.cap.max_recv_wr  = MAX_WR;
    qa.cap.max_send_sge = 1;
    qa.cap.max_recv_sge = 1;
    qa.sq_sig_all       = 0;
    ib->qp = ibv_create_qp(ib->pd, &qa);
    IB_CHECKP(ib->qp, "ibv_create_qp");

    /* QP → INIT */
    {
        struct ibv_qp_attr a;
        memset(&a, 0, sizeof(a));
        a.qp_state        = IBV_QPS_INIT;
        a.pkey_index      = 0;
        a.port_num        = ib_port;
        a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                            IBV_ACCESS_LOCAL_WRITE;
        IB_CHECK(ibv_modify_qp(ib->qp, &a,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS));
    }

    /* collect local QP info */
    srand((unsigned)(getpid() + rank * 1000));
    ib->local.lid          = ib->port_attr.lid;
    ib->local.qpn          = ib->qp->qp_num;
    ib->local.psn          = (uint32_t)rand() & 0xffffffu;
    ib->local.data_raddr   = (uint64_t)(uintptr_t)d_data;
    ib->local.data_rkey    = ib->mr_data->rkey;
    ib->local.scratch_raddr = (uint64_t)(uintptr_t)d_scratch;
    ib->local.scratch_rkey  = ib->mr_scratch->rkey;
}

/* ── QP info exchange (MPI; no GPU pointers are passed) ──────────────────────────── */
static void exchange_qp_info(ib_ctx_t *ib, int rank)
{
    qp_info_t all[2];
    MPI_Allgather(&ib->local, sizeof(qp_info_t), MPI_BYTE,
                   all,        sizeof(qp_info_t), MPI_BYTE, MPI_COMM_WORLD);
    ib->remote = all[1 - rank];
}

/* ── QP connection (RTR → RTS) ────────────────────────────────────────────────── */
static void ib_connect(ib_ctx_t *ib)
{
    /* INIT → RTR */
    {
        struct ibv_qp_attr a;
        memset(&a, 0, sizeof(a));
        a.qp_state              = IBV_QPS_RTR;
        a.path_mtu              = IBV_MTU_4096;
        a.dest_qp_num           = ib->remote.qpn;
        a.rq_psn                = ib->remote.psn;
        a.max_dest_rd_atomic    = 1;
        a.min_rnr_timer         = 12;
        a.ah_attr.is_global     = 0;
        a.ah_attr.dlid          = ib->remote.lid;
        a.ah_attr.sl            = 0;
        a.ah_attr.src_path_bits = 0;
        a.ah_attr.port_num      = ib->ib_port;
        IB_CHECK(ibv_modify_qp(ib->qp, &a,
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
        a.sq_psn        = ib->local.psn;
        a.max_rd_atomic = 1;
        IB_CHECK(ibv_modify_qp(ib->qp, &a,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC));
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

/* ── RDMA_WRITE_WITH_IMM send ───────────────────────────────────────────── */
static void rdma_write_imm(struct ibv_qp  *qp,
                            uint32_t        lkey,
                            void           *lbuf,
                            size_t          bytes,
                            uint64_t        raddr,
                            uint32_t        rkey,
                            uint32_t        imm)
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

/* ── CQ polling (wait for completion) ─────────────────────────────────────────────── */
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
            fprintf(stderr, "[ERROR] WC %s=%d (%s)\n",
                    tag, wc.status, ibv_wc_status_str(wc.status));
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        done++;
    }
}

/* ── Ring AllReduce (GPUDirect RDMA, N=2) ───────────────────────────────── */
/*
 * Initial state:
 *   rank 0: d_data[0..N/2)  = first half of R0
 *           d_data[N/2..N)  = second half of R0
 *   rank 1: d_data[0..N/2)  = first half of R1
 *           d_data[N/2..N)  = second half of R1
 *
 * Phase 1 (ReduceScatter):
 *   rank 0: RDMA_WRITE d_data[0..N/2)  → rank 1 scratch
 *   rank 1: RDMA_WRITE d_data[N/2..N)  → rank 0 scratch
 *   rank 0: GPU reduce d_data[N/2..N)  += scratch[0..N/2)   (adds rank 1's second half)
 *   rank 1: GPU reduce d_data[0..N/2)  += scratch[0..N/2)   (adds rank 0's first half)
 *
 * Phase 2 (AllGather):
 *   rank 0: RDMA_WRITE d_data[N/2..N)  → rank 1 data[N/2..N)  (distribute the result)
 *   rank 1: RDMA_WRITE d_data[0..N/2)  → rank 0 data[0..N/2)
 */
static void ring_allreduce_gdr(ib_ctx_t *ib,
                                float    *d_data,
                                float    *d_scratch,
                                int       rank,
                                size_t    nelem)
{
    size_t half       = nelem / 2;
    size_t half_bytes = half * sizeof(float);

    /* Phase 1: ReduceScatter ─────────────────────────────────────────────── */
    /*
     * rank 0 sends d_data[0..half)   to remote scratch
     * rank 1 sends d_data[half..N)   to remote scratch
     */
    float   *send_buf_p1 = (rank == 0) ? d_data : d_data + half;
    uint64_t remote_scratch_raddr = ib->remote.scratch_raddr;
    uint32_t remote_scratch_rkey  = ib->remote.scratch_rkey;

    post_recv(ib->qp);   /* prepare to receive the incoming RDMA_WRITE_WITH_IMM */

    rdma_write_imm(ib->qp,
                   ib->mr_data->lkey,
                   send_buf_p1, half_bytes,
                   remote_scratch_raddr, remote_scratch_rkey, 1u);

    poll_cq(ib->scq, 1, "send-p1");   /* my send completed */
    poll_cq(ib->rcq, 1, "recv-p1");   /* peer's send completion notification */

    /* GPU reduce: my second chunk += scratch */
    float *reduce_dst = (rank == 0) ? d_data + half : d_data;
    int tpb = 256;
    int bpg = (int)((half + tpb - 1) / tpb);
    k_reduce<<<bpg, tpb>>>(reduce_dst, d_scratch, half);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Phase 2: AllGather ─────────────────────────────────────────────────── */
    /*
     * rank 0: result = d_data[half..N) → rank 1 data[half..N)
     * rank 1: result = d_data[0..half) → rank 0 data[0..half)
     */
    float   *send_buf_p2;
    uint64_t remote_data_raddr;
    uint32_t remote_data_rkey = ib->remote.data_rkey;

    if (rank == 0) {
        send_buf_p2      = d_data + half;
        remote_data_raddr = ib->remote.data_raddr + half * sizeof(float);
    } else {
        send_buf_p2      = d_data;
        remote_data_raddr = ib->remote.data_raddr;
    }

    post_recv(ib->qp);

    rdma_write_imm(ib->qp,
                   ib->mr_data->lkey,
                   send_buf_p2, half_bytes,
                   remote_data_raddr, remote_data_rkey, 2u);

    poll_cq(ib->scq, 1, "send-p2");
    poll_cq(ib->rcq, 1, "recv-p2");

    CUDA_CHECK(cudaDeviceSynchronize());
}

/* ── Result verification ───────────────────────────────────────────────────────────── */
static int verify_buf(float *d_buf, size_t nelem, float expected)
{
    float *h = (float *)malloc(nelem * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h, d_buf, nelem * sizeof(float), cudaMemcpyDeviceToHost));
    int errs = 0;
    for (size_t i = 0; i < nelem; i++) {
        if (fabsf(h[i] - expected) > 1e-3f) {
            if (errs < 5)
                fprintf(stderr, "  [FAIL] buf[%zu]=%.4f expected %.4f\n", i, h[i], expected);
            errs++;
        }
    }
    free(h);
    return (errs == 0);
}

/* ── main ────────────────────────────────────────────────────────────────── */
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, nranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    if (nranks != 2) {
        if (rank == 0)
            fprintf(stderr, "[ERROR] exactly 2 ranks required (got %d)\n", nranks);
        MPI_Finalize();
        return 1;
    }

    /* ── Argument parsing ─────────────────────────────────────────────────────────── */
    size_t      nelem   = (argc > 1) ? (size_t)atol(argv[1]) : 4194304;
    int         iters   = (argc > 2) ? atoi(argv[2]) : 100;
    int         warmup  = (argc > 3) ? atoi(argv[3]) : 20;
    const char *ib_dev  = (argc > 4) ? argv[4] : "mlx5_0";
    int         ib_port = (argc > 5) ? atoi(argv[5]) : 1;

    if (nelem % 2) nelem--;   /* make it even */
    size_t data_bytes    = nelem * sizeof(float);
    size_t scratch_bytes = (nelem / 2) * sizeof(float);

    /* ── GPU device selection ─────────────────────────────────────────────────────── */
    int ngpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ngpus));
    CUDA_CHECK(cudaSetDevice(rank % ngpus));

    if (rank == 0) {
        printf("\n");
        printf("=== KCCL GPUDirect RDMA AllReduce (ibverbs direct) ===\n");
        printf("  IB device  : %s  port %d\n", ib_dev, ib_port);
        printf("  nelem      : %zu floats  (%.1f MB)\n", nelem, data_bytes / 1e6);
        printf("  iters      : %d  warmup: %d\n", iters, warmup);
    }

    /* ── GPU memory allocation ───────────────────────────────────────────────────── */
    float *d_data, *d_scratch;
    CUDA_CHECK(cudaMalloc(&d_data,    data_bytes));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

    /* ── IB initialisation ─────────────────────────────────────────────────────────── */
    ib_ctx_t ib;
    ib_open(&ib, ib_dev, ib_port, d_data, data_bytes, d_scratch, scratch_bytes, rank);

    if (rank == 0)
        printf("  LID        : %d   QPN: %u\n", ib.local.lid, ib.local.qpn);

    /* QP info exchange (MPI — CPU only, no GPU pointers) */
    exchange_qp_info(&ib, rank);

    /* QP connection */
    ib_connect(&ib);

    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Verification ──────────────────────────────────────────────────────────────── */
    {
        int bpg = (int)((nelem + 255) / 256);
        /* rank 0: 1.0, rank 1: 2.0 → AllReduce sum → 3.0 */
        k_fill<<<bpg, 256>>>(d_data, nelem, (float)(rank + 1));
        CUDA_CHECK(cudaDeviceSynchronize());

        ring_allreduce_gdr(&ib, d_data, d_scratch, rank, nelem);
        MPI_Barrier(MPI_COMM_WORLD);

        int ok = verify_buf(d_data, nelem, 3.0f);
        int ok_all;
        MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (rank == 0)
            printf("  Verify     : %s\n", ok_all ? "[PASS] 1+2=3" : "[FAIL]");
        if (!ok_all) { MPI_Finalize(); return 1; }
    }

    /* ── Warmup ─────────────────────────────────────────────────────────────── */
    for (int i = 0; i < warmup; i++) {
        int bpg = (int)((nelem + 255) / 256);
        k_fill<<<bpg, 256>>>(d_data, nelem, 1.0f);
        CUDA_CHECK(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);
        ring_allreduce_gdr(&ib, d_data, d_scratch, rank, nelem);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Measurement ──────────────────────────────────────────────────────────────── */
    double total_us = 0.0;
    for (int i = 0; i < iters; i++) {
        int bpg = (int)((nelem + 255) / 256);
        k_fill<<<bpg, 256>>>(d_data, nelem, 1.0f);
        CUDA_CHECK(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);

        struct timeval t0, t1;
        gettimeofday(&t0, NULL);

        ring_allreduce_gdr(&ib, d_data, d_scratch, rank, nelem);

        gettimeofday(&t1, NULL);
        double elapsed = (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_usec - t0.tv_usec);

        /* use the slower of the two ranks */
        double max_elapsed;
        MPI_Allreduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        total_us += max_elapsed;
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Result output (rank 0) ─────────────────────────────────────────────────── */
    if (rank == 0) {
        double avg_us = total_us / iters;
        double size_gb = (double)data_bytes / 1e9;
        /* AlgoBW = S / T */
        double algo_bw = size_gb / (avg_us * 1e-6);
        /* BusBW = AlgoBW × 2(N-1)/N,  N=2 → ×1.0 */
        double bus_bw  = algo_bw * 2.0 * (nranks - 1) / nranks;

        printf("\n");
        printf("  Avg latency : %.2f us\n", avg_us);
        printf("  AlgoBW      : %.3f GB/s\n", algo_bw);
        printf("  BusBW       : %.3f GB/s\n", bus_bw);
        printf("  IB HDR peak : 25.000 GB/s  (%.1f%% util)\n",
               bus_bw / 25.0 * 100.0);
        printf("[PASS]\n");
        fflush(stdout);
    }

    /* ── Cleanup ──────────────────────────────────────────────────────────────── */
    ibv_dereg_mr(ib.mr_scratch);
    ibv_dereg_mr(ib.mr_data);
    ibv_destroy_qp(ib.qp);
    ibv_destroy_cq(ib.rcq);
    ibv_destroy_cq(ib.scq);
    ibv_dealloc_pd(ib.pd);
    ibv_close_device(ib.ctx);
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_data));

    MPI_Finalize();
    return 0;
}
