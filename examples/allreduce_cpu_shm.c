/**
 * allreduce_cpu_shm.c — KCCL CPU plugin (POSIX shm path) vs OpenMPI
 *
 * In examples/allreduce_mpi.c the transport is handled by MPI_Isend/Irecv and
 * KCCL only performs the local reduce, so the CPU plugin's put/get/signal/wait
 * never runs and that program cannot serve as a "CPU plugin vs OpenMPI"
 * comparison.
 *
 * This benchmark performs the AllReduce across multiple processes on a node
 * **using only the CPU plugin's transport path**:
 *   - peer recvbuf : a POSIX shm segment mmapped by every rank → cpu_put is a memcpy
 *   - semaphores   : shm-backed IPC semaphores → cpu_signal/cpu_wait use C11 atomics
 *   - MPI is used only for bootstrap (name exchange) and barriers
 *
 * MPI_Allreduce is measured on the same set of processes for a like-for-like
 * comparison.  With more than one node, the inter-node step goes over MPI
 * (see the KCCL_CPU_SLICE modes below).
 *
 * Run:
 *   mpirun -np 4 ./allreduce_cpu_shm <nelem> <iters> <warmup>
 *   mpirun -np 8 -H node0:4,node1:4 ./allreduce_cpu_shm <nelem> <iters> <warmup>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <mpi.h>

#include "kccl/kccl.h"

#define MAX_RANKS 16
#define NAME_LEN  96

static int g_rank = -1;

#define KCHECK(x)                                                              \
    do { kccl_result_t _r = (x);                                               \
         if (_r != KCCL_SUCCESS) {                                             \
             fprintf(stderr, "[r%d] KCCL error %d at %s:%d\n", g_rank, _r,     \
                     __FILE__, __LINE__);                                      \
             MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

/* As KCHECK, but names the stage.
 *
 * The hierarchical path chains three calls inside one macro, so a plain KCHECK
 * reports the macro's expansion line for all of them and a failure says only
 * "something in HIER_ALLREDUCE timed out".  The intermittent KCCL_ERR_TIMEOUT at
 * 128 MB is exactly the case where knowing *which* call blocked is the whole
 * question. */
#define KCHECK_S(stage, x)                                                     \
    do { kccl_result_t _r = (x);                                               \
         if (_r != KCCL_SUCCESS) {                                             \
             fprintf(stderr, "[r%d] KCCL error %d in %s (%s:%d)\n",            \
                     g_rank, _r, (stage), __FILE__, __LINE__);                 \
             MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

/* One shm segment: this rank's recvbuf.  Peers memcpy into it directly. */
typedef struct {
    char  name[NAME_LEN];
    int   fd;
    void* ptr;
    size_t size;
} shmbuf_t;

static int shmbuf_create(shmbuf_t* s, const char* name, size_t size)
{
    snprintf(s->name, NAME_LEN, "%s", name);
    s->size = size;
    shm_unlink(name);                       /* remove leftovers from a previous run */
    s->fd = shm_open(name, O_CREAT | O_RDWR, 0666);
    if (s->fd < 0) return -1;
    if (ftruncate(s->fd, (off_t)size) < 0) return -1;
    s->ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, s->fd, 0);
    return (s->ptr == MAP_FAILED) ? -1 : 0;
}

static void* shmbuf_open(const char* name, size_t size)
{
    int fd = shm_open(name, O_RDWR, 0666);
    if (fd < 0) return NULL;
    void* p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    return (p == MAP_FAILED) ? NULL : p;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    g_rank = world_rank;

    /* ── Node decomposition ────────────────────────────────────────────────
     * The KCCL communicator consists of the ranks *within* a node only — the
     * CPU plugin's transport is POSIX shm and cannot cross nodes.  MPI handles
     * the inter-node part, and KCCL_CPU_SLICE selects which ranks share that
     * exchange (default 2 = every local rank handles its own slice in
     * parallel).  leader_comm is only used by the mode-0 control path. */
    MPI_Comm node_comm, leader_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank,
                        MPI_INFO_NULL, &node_comm);
    int rank, nranks;                      /* intra-node coordinates = KCCL communicator coordinates */
    MPI_Comm_rank(node_comm, &rank);
    MPI_Comm_size(node_comm, &nranks);

    const int is_leader = (rank == 0);
    MPI_Comm_split(MPI_COMM_WORLD, is_leader ? 0 : MPI_UNDEFINED,
                   world_rank, &leader_comm);
    int n_nodes = 1;
    if (is_leader) MPI_Comm_size(leader_comm, &n_nodes);
    MPI_Bcast(&n_nodes, 1, MPI_INT, 0, node_comm);

    /* Cross-node communicator: same local rank on every node.
     *
     * Funnelling the inter-node step through one leader per node leaves a
     * single TCP stream carrying the whole buffer, which does not fill the
     * link — the same "concurrency, not just bandwidth" effect measured on the
     * IB side.  With this communicator all local ranks exchange their own
     * 1/nranks slice simultaneously, so the node runs `nranks` streams. */
    MPI_Comm cross_comm;
    MPI_Comm_split(MPI_COMM_WORLD, rank, world_rank, &cross_comm);

    size_t nelem  = argc > 1 ? (size_t)atoll(argv[1]) : 262144;
    int    iters  = argc > 2 ? atoi(argv[2])          : 100;
    int    warmup = argc > 3 ? atoi(argv[3])          : 20;

    if (nranks > MAX_RANKS) {
        if (!rank) fprintf(stderr, "[ERROR] nranks <= %d\n", MAX_RANKS);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const size_t nbytes = nelem * sizeof(float);

    /* ── Buffers ──────────────────────────────────────────────────────────
     * Only recvbuf needs to be in shm — it is the destination of peer PUTs.
     * sendbuf can stay process-local. */
    float* sendbuf = (float*)malloc(nbytes);
    for (size_t i = 0; i < nelem; i++) sendbuf[i] = (float)(world_rank + 1);

    /* Run-unique token from rank 0.
     *
     * Names built from the local pid can repeat across runs — the OS reuses
     * pids, and a run that aborted leaves its shm objects behind, so the next
     * run can inherit a stale segment.  One token for the whole job makes every
     * name unique to this run and lets any rank clean up. */
    long token = 0;
    if (rank == 0) token = (long)getpid() ^ (long)MPI_Wtime();
    MPI_Bcast(&token, 1, MPI_LONG, 0, MPI_COMM_WORLD);

    char rbuf_name[NAME_LEN], sem_name[NAME_LEN];
    snprintf(rbuf_name, NAME_LEN, "/kccl_cpu_rbuf_%ld_r%d", token, rank);
    snprintf(sem_name,  NAME_LEN, "/kccl_cpu_sem_%ld_r%d",  token, rank);
    shm_unlink(rbuf_name);
    shm_unlink(sem_name);

    shmbuf_t mine;
    if (shmbuf_create(&mine, rbuf_name, nbytes) != 0) {
        fprintf(stderr, "[r%d] shm creation failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    memset(mine.ptr, 0, nbytes);
    float* recvbuf = (float*)mine.ptr;

    /* ── KCCL communicator ─────────────────────────────────────────────────────── */
    KCHECK(kccl_init(NULL));
    kccl_plugin_ops_t* ops = NULL;
    KCHECK(kccl_plugin_load("libkccl_plugin_cpu.so", &ops));

    kccl_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.device_type         = KCCL_DEVICE_CPU;
    cfg.device_id           = 0;
    cfg.preferred_transport = KCCL_TRANSPORT_INTRA_NODE;
    cfg.max_buffer_size     = nbytes;

    kccl_comm_t comm;
    KCHECK(kccl_comm_create(&comm, nranks, rank, ops, &cfg));

    /* replace my semaphore with an shm-backed one */
    KCHECK(kccl_comm_setup_ipc_sem(comm, sem_name));

    /* name exchange */
    typedef struct { char rbuf[NAME_LEN]; char sem[NAME_LEN]; } names_t;
    names_t mine_n, all_n[MAX_RANKS];
    snprintf(mine_n.rbuf, NAME_LEN, "%s", rbuf_name);
    snprintf(mine_n.sem,  NAME_LEN, "%s", sem_name);
    MPI_Allgather(&mine_n, sizeof(names_t), MPI_BYTE,
                  all_n,   sizeof(names_t), MPI_BYTE, node_comm);

    /* map peer recvbufs and open peer semaphores */
    void* peer_ptr[MAX_RANKS] = {0};
    for (int p = 0; p < nranks; p++) {
        if (p == rank) continue;
        void* pb = shmbuf_open(all_n[p].rbuf, nbytes);
        if (!pb) { fprintf(stderr, "[r%d] failed to map rbuf of peer %d\n", rank, p);
                   MPI_Abort(MPI_COMM_WORLD, 1); }
        peer_ptr[p] = pb;
        KCHECK(kccl_comm_register_peer_buf(comm, p, pb, nbytes));
        KCHECK(kccl_comm_open_peer_ipc_sem(comm, p, all_n[p].sem));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Hierarchical AllReduce ───────────────────────────────────────────
     *   1. intra-node AllReduce  — KCCL CPU plugin (POSIX shm)
     *   2. per-slice inter-node AllReduce — MPI, rank r handles chunk r only
     *      → nranks streams flow concurrently per node
     *   3. intra-node AllGather  — KCCL CPU plugin
     * On a single node, steps 2 and 3 disappear.
     *
     * After step 1 every local rank holds the same complete node-sum, so each
     * only needs to combine its own slice across nodes and gather again — no
     * separate ReduceScatter is required. */
    const size_t chunk_n = nelem / (size_t)nranks;
    float* xbuf = (float*)malloc(chunk_n * sizeof(float));

    /* Inter-node path selection.
     *
     * KCCL_CPU_SLICE=1  slice-parallel: rank r combines only its own chunk
     *                   across nodes, so nranks streams flow concurrently per
     *                   node.
     *
     * KCCL_CPU_SLICE=2  slice-parallel, with the intra-node steps done as a
     *                   ReduceScatter/AllGather half ring
     *                   (kccl_allreduce_ring_rs/_ag).  Mode 1 runs a full
     *                   AllReduce inside the node and each rank then uses only
     *                   1/nranks of it, moving 2(N-1)/N where (N-1)/N would
     *                   do — twice as much at N=4.
     *
     * KCCL_CPU_SLICE=0  via leader: one representative per node combines the
     *                   whole buffer over MPI and the others read it from its
     *                   shm with kccl_get.  A single stream, hence slow.
     *
     * The default is **2**, applied from 16 KiB upwards (slice_min below).
     * Compared with mode 0 (median of 3 runs, iters=20, busBW GB/s):
     *
     *      size   mode 0   mode 2
     *      1 KB    0.517    0.236   <- leader wins
     *      4 KB    0.995    0.882   <- leader
     *      8 KB    2.55     1.63    <- leader
     *     16 KB    2.37     3.02    -> half ring
     *     64 KB    4.09     8.24    -> half ring
     *    256 KB    8.21     8.39
     *      1 MB    7.45    17.01
     *      4 MB    7.80    10.49
     *     16 MB    6.53     8.51
     *     64 MB    4.58     8.48
     *    128 MB    4.57     6.94
     *
     * Modes 0 and 1 are kept as control paths. */
    static int use_slice = -1;
    if (use_slice < 0) {
        const char* e = getenv("KCCL_CPU_SLICE");
        use_slice = (e && *e) ? atoi(e) : 2;
        if (use_slice < 0 || use_slice > 2) use_slice = 2;
    }

    /* Small messages fall back to the leader path.
     *
     * Below 16 KiB the cost is the number of round trips, not bytes.  The half
     * ring takes 2(n-1) steps inside the node, whereas the intra-node step of
     * the leader path uses recursive halving-doubling below 128 KB (log2(n)
     * steps, KCCL_RING_THRESHOLD) followed by a single broadcast read.  The
     * leader therefore wins at the small end.
     *
     * The crossover lies between 8 KiB and 16 KiB, so 16 KiB is the boundary.
     * KCCL_CPU_SLICE_MIN_KIB moves it; 0 removes the boundary and forces the
     * selected mode at every size, which is what mode-comparison runs use. */
    size_t slice_min = 16u << 10;
    {
        const char* e = getenv("KCCL_CPU_SLICE_MIN_KIB");
        if (e && *e) {
            long v = atol(e);
            slice_min = (v <= 0) ? 0 : ((size_t)v << 10);
        }
    }
    /* nbytes is fixed for the run, so fold this once here. */
    const int inter_mode = (nbytes >= slice_min) ? use_slice : 0;
    if (world_rank == 0)
        printf("  inter path    : mode %d (KCCL_CPU_SLICE=%d, "
               "slice_min=%zu KiB)\n", inter_mode, use_slice, slice_min >> 10);
    /* In the half ring the chunk I end up owning is (rank+1)%nranks, not rank
     * (the last RS step of the ring leaves that piece).  It differs from the
     * rank used by mode 1, so both the inter-node exchange and the regather
     * must use this value. */
    const int rs_chunk = (rank + 1) % nranks;
    if (inter_mode == 2 && (nelem % (size_t)nranks) != 0) {
        /* The half ring's piece size is ceil(nelem/nranks); if nelem is not
         * divisible, the last piece is short and disagrees with the chunk_n
         * passed to the inter-node MPI_Allreduce.  Stop here instead of
         * silently producing wrong results. */
        if (!rank)
            fprintf(stderr, "[ERROR] KCCL_CPU_SLICE=2 requires nelem (%zu) to be "
                            "divisible by nranks (%d)\n", nelem, nranks);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    #define HIER_ALLREDUCE()                                                   \
        do {                                                                   \
            if (n_nodes > 1 && inter_mode == 2) {                              \
                /* Intra-node ReduceScatter only — just my piece is needed. */           \
                KCHECK_S("rs/intra-reducescatter",                             \
                         kccl_allreduce_ring_rs(sendbuf, recvbuf, nelem,       \
                                                KCCL_DTYPE_FLOAT32,            \
                                                KCCL_REDUCE_SUM, comm, NULL,   \
                                                NULL));                        \
                MPI_Allreduce(MPI_IN_PLACE,                                    \
                              recvbuf + (size_t)rs_chunk * chunk_n,            \
                              (int)chunk_n, MPI_FLOAT, MPI_SUM, cross_comm);   \
                KCHECK_S("rs/intra-allgather",                                 \
                         kccl_allreduce_ring_ag(recvbuf, nelem,                \
                                                KCCL_DTYPE_FLOAT32,            \
                                                comm, NULL));                  \
                MPI_Barrier(node_comm);                                        \
                break;                                                         \
            }                                                                  \
            KCHECK_S("intra-allreduce",                                        \
                     kccl_allreduce(sendbuf, recvbuf, nelem,                   \
                                    KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,       \
                                    comm, NULL));                              \
            if (n_nodes > 1 && inter_mode) {                                   \
                memcpy(xbuf, recvbuf + (size_t)rank * chunk_n,                 \
                       chunk_n * sizeof(float));                               \
                MPI_Allreduce(MPI_IN_PLACE, xbuf, (int)chunk_n,                \
                              MPI_FLOAT, MPI_SUM, cross_comm);                 \
                KCHECK_S("slice/intra-allgather",                              \
                         kccl_allgather(xbuf, recvbuf, chunk_n,                \
                                        KCCL_DTYPE_FLOAT32, comm, NULL));      \
                MPI_Barrier(node_comm);                                        \
            } else if (n_nodes > 1) {                                          \
                if (is_leader)                                                 \
                    MPI_Allreduce(MPI_IN_PLACE, recvbuf, (int)nelem,           \
                                  MPI_FLOAT, MPI_SUM, leader_comm);            \
                MPI_Barrier(node_comm);                                        \
                if (!is_leader) {                                              \
                    kccl_buffer_t lb = { recvbuf,     nbytes,                  \
                                         KCCL_DTYPE_FLOAT32, nelem, NULL };    \
                    kccl_buffer_t rb = { peer_ptr[0], nbytes,                  \
                                         KCCL_DTYPE_FLOAT32, nelem, NULL };    \
                    KCHECK(kccl_get(comm, 0, &lb, &rb, nbytes, NULL));         \
                }                                                              \
                MPI_Barrier(node_comm);                                        \
            }                                                                  \
        } while (0)

    /* ── KCCL measurement ────────────────────────────────────────────────────────── */
    for (int i = 0; i < warmup; i++) HIER_ALLREDUCE();
    MPI_Barrier(MPI_COMM_WORLD);

    double t0 = MPI_Wtime();
    for (int i = 0; i < iters; i++) HIER_ALLREDUCE();
    double kccl_us = (MPI_Wtime() - t0) * 1e6 / iters;
    double kccl_max = 0.0;
    MPI_Allreduce(&kccl_us, &kccl_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    /* correctness: 1+2+...+world_size */
    const float expected = (float)(world_size * (world_size + 1) / 2);
    int ok = 1;
    for (size_t i = 0; i < nelem; i++)
        if (fabsf(recvbuf[i] - expected) > 1e-3f) { ok = 0; break; }
    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    /* ── OpenMPI reference ─────────────────────────────────────────────────── */
    float* mpibuf = (float*)malloc(nbytes);
    for (int i = 0; i < warmup; i++)
        MPI_Allreduce(sendbuf, mpibuf, (int)nelem, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);

    t0 = MPI_Wtime();
    for (int i = 0; i < iters; i++)
        MPI_Allreduce(sendbuf, mpibuf, (int)nelem, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    double mpi_us = (MPI_Wtime() - t0) * 1e6 / iters;
    double mpi_max = 0.0;
    MPI_Allreduce(&mpi_us, &mpi_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (world_rank == 0) {
        const double f = 2.0 * (world_size - 1) / world_size;
        printf("nranks=%d (%d node x %d) nelem=%zu (%.2f MB) iters=%d\n",
               world_size, n_nodes, nranks, nelem,
               (double)nbytes / 1048576.0, iters);
        printf("  KCCL(cpu-shm) : %.3f us   BusBW %.4f GB/s\n",
               kccl_max, (double)nbytes / kccl_max / 1e3 * f);
        printf("  OpenMPI       : %.3f us   BusBW %.4f GB/s\n",
               mpi_max,  (double)nbytes / mpi_max  / 1e3 * f);
        printf("  correctness   : %s\n", all_ok ? "[PASS]" : "[FAIL]");
        fflush(stdout);
    }

    kccl_comm_destroy(comm);
    munmap(mine.ptr, nbytes);
    close(mine.fd);
    shm_unlink(rbuf_name);
    shm_unlink(sem_name);
    free(sendbuf); free(mpibuf);
    MPI_Finalize();
    return all_ok ? 0 : 1;
}
