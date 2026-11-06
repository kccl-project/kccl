/**
 * KCCL - Korean Collective Communication Library
 *
 * allreduce_hier_cpu_dpu.c - hierarchical AllReduce: CPU plugin inside a
 * host, K-DPU plugin across hosts
 *
 * The ranks of a host form a CPU-plugin communicator over POSIX shm.  Local
 * rank i of every host forms a DPU communicator with one rank per host, so
 * no DPU communicator has two ranks on the same NIC port.  kccl_allreduce_hier
 * reduce-scatters inside the host, all-reduces each slice across hosts, and
 * all-gathers inside the host again.  Every host needs the same rank count.
 *
 * Run (2 hosts x 2 ranks):
 *   mpirun -np 4 -H hostA:2,hostB:2 -x KCCL_DPU_IB_DEV=<dev> ./allreduce_hier_cpu_dpu
 *
 * Arguments: [max_bytes=67108864] [iters=20] [ranks_per_host=0]
 *
 * ranks_per_host > 0 groups consecutive ranks as hosts instead of detecting
 * them, to try this on one machine with a different port per group.
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <mpi.h>

#include "kccl/kccl.h"
#include "kccl_plugin_dpu_ext.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);   /* the DPU plugin */

#define MAX_LOCAL 16
#define NAME_LEN  96

static int g_rank;

#define CHECK(x) do { kccl_result_t _r = (x); if (_r != KCCL_SUCCESS) { \
    fprintf(stderr, "[rank %d] %s failed: %d (%s)\n", g_rank, #x, _r,    \
            kccl_result_str(_r)); MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

static kccl_result_t mpi_allgather(void* ctx, const void* local, void* all,
                                   size_t elem_size, int nranks, int rank) {
    (void)nranks; (void)rank;
    return MPI_Allgather(local, (int)elem_size, MPI_BYTE, all, (int)elem_size,
                         MPI_BYTE, *(MPI_Comm*)ctx) == MPI_SUCCESS
           ? KCCL_SUCCESS : KCCL_ERR_TRANSPORT;
}

static void* shm_map(const char* name, size_t size, int create) {
    int fd = shm_open(name, create ? O_CREAT | O_RDWR : O_RDWR, 0600);
    if (fd < 0) return NULL;
    if (create && ftruncate(fd, (off_t)size) < 0) { close(fd); return NULL; }
    void* p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    return p == MAP_FAILED ? NULL : p;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int world;
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    size_t max_bytes = argc > 1 ? strtoull(argv[1], NULL, 0) : (64u << 20);
    int    iters     = argc > 2 ? atoi(argv[2]) : 20;
    int    per_host  = argc > 3 ? atoi(argv[3]) : 0;

    MPI_Comm host_comm, cross_comm;
    int lrank, nlocal, host, nhosts;
    if (per_host > 0)
        MPI_Comm_split(MPI_COMM_WORLD, g_rank / per_host, g_rank, &host_comm);
    else
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, g_rank,
                            MPI_INFO_NULL, &host_comm);
    MPI_Comm_rank(host_comm, &lrank);
    MPI_Comm_size(host_comm, &nlocal);
    MPI_Comm_split(MPI_COMM_WORLD, lrank, g_rank, &cross_comm);
    MPI_Comm_rank(cross_comm, &host);
    MPI_Comm_size(cross_comm, &nhosts);
    int nmin = nlocal, nmax = nlocal;
    MPI_Allreduce(MPI_IN_PLACE, &nmin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &nmax, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (nmin != nmax || nlocal > MAX_LOCAL) {
        if (g_rank == 0)
            fprintf(stderr, "every host needs the same number of ranks (<= %d)\n", MAX_LOCAL);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* recvbuf is shm so that host peers can write into it; the DPU level
     * registers the same memory as its RDMA window. */
    long token = 0;
    if (g_rank == 0) token = (long)getpid() ^ (long)time(NULL);
    MPI_Bcast(&token, 1, MPI_LONG, 0, MPI_COMM_WORLD);
    typedef struct { char buf[NAME_LEN], sem[NAME_LEN]; } names_t;
    names_t mine, all[MAX_LOCAL];
    snprintf(mine.buf, NAME_LEN, "/kccl_hcd_buf_%ld_h%d_r%d", token, host, lrank);
    snprintf(mine.sem, NAME_LEN, "/kccl_hcd_sem_%ld_h%d_r%d", token, host, lrank);
    float* recvbuf = shm_map(mine.buf, max_bytes, 1);
    float* sendbuf = malloc(max_bytes);
    if (!recvbuf || !sendbuf) {
        fprintf(stderr, "[rank %d] buffer allocation failed\n", g_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    CHECK(kccl_init(NULL));
    kccl_comm_t levels[2];
    int nlevels = 0;

    kccl_comm_t cpu = NULL;
    void* peer_buf[MAX_LOCAL] = {0};
    if (nlocal > 1) {
        kccl_plugin_ops_t* cpu_ops = NULL;
        CHECK(kccl_plugin_load("libkccl_plugin_cpu.so", &cpu_ops));
        kccl_config_t cfg = { .device_type = KCCL_DEVICE_CPU,
                              .preferred_transport = KCCL_TRANSPORT_INTRA_NODE,
                              .max_buffer_size = max_bytes };
        CHECK(kccl_comm_create(&cpu, nlocal, lrank, cpu_ops, &cfg));
        CHECK(kccl_comm_setup_ipc_sem(cpu, mine.sem));
        MPI_Allgather(&mine, sizeof(mine), MPI_BYTE, all, sizeof(mine), MPI_BYTE, host_comm);
        for (int p = 0; p < nlocal; p++) {
            if (p == lrank) continue;
            peer_buf[p] = shm_map(all[p].buf, max_bytes, 0);
            if (!peer_buf[p]) {
                fprintf(stderr, "[rank %d] cannot map %s\n", g_rank, all[p].buf);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            CHECK(kccl_comm_register_peer_buf(cpu, p, peer_buf[p], max_bytes));
            CHECK(kccl_comm_open_peer_ipc_sem(cpu, p, all[p].sem));
        }
        levels[nlevels++] = cpu;
    }

    kccl_comm_t dpu = NULL;
    if (nhosts > 1) {
        CHECK(kccl_dpu_init(NULL));
        kccl_config_t cfg = { .device_type = KCCL_DEVICE_KDPU,
                              .max_buffer_size = max_bytes };
        CHECK(kccl_comm_create(&dpu, nhosts, host, kccl_plugin_register(), &cfg));
        CHECK(kccl_dpu_bootstrap(dpu, recvbuf, max_bytes, mpi_allgather, &cross_comm));
        levels[nlevels++] = dpu;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    /* Every rank has mapped its peers' segments; the names are no longer needed. */
    shm_unlink(mine.buf);

    if (nlevels == 0) {
        if (g_rank == 0) fprintf(stderr, "needs more than one rank\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (g_rank == 0)
        printf("%d hosts x %d ranks: %s%s%s\n", nhosts, nlocal,
               cpu ? "cpu level" : "", cpu && dpu ? " + " : "", dpu ? "dpu level" : "");

    /* Rank r contributes r + 1 + i % 7. */
    int fails = 0;
    for (size_t bytes = 1024; bytes <= max_bytes; bytes *= 2) {
        const size_t cnt = bytes / sizeof(float);
        for (size_t i = 0; i < cnt; i++) sendbuf[i] = (float)(g_rank + 1 + i % 7);
        memset(recvbuf, 0, bytes);
        CHECK(kccl_allreduce_hier(sendbuf, recvbuf, NULL, cnt, KCCL_DTYPE_FLOAT32,
                                  KCCL_REDUCE_SUM, levels, NULL, nlevels, NULL));
        int ok = 1;
        for (size_t i = 0; i < cnt && ok; i++)
            ok = recvbuf[i] == (float)(world * (world + 1) / 2 + world * (int)(i % 7));
        MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!ok) {
            fails++;
            if (g_rank == 0) printf("  FAIL allreduce_hier %10zu bytes\n", bytes);
        }
    }

    if (g_rank == 0)
        printf("\n%12s %10s %10s %10s\n", "bytes", "us", "algbw", "busbw");
    for (size_t bytes = 1024; bytes <= max_bytes; bytes *= 2) {
        const size_t cnt = bytes / sizeof(float);
        double t = 0;
        for (int it = -2; it < iters; it++) {
            if (it == 0) { MPI_Barrier(MPI_COMM_WORLD); t = now_us(); }
            CHECK(kccl_allreduce_hier(sendbuf, recvbuf, NULL, cnt, KCCL_DTYPE_FLOAT32,
                                      KCCL_REDUCE_SUM, levels, NULL, nlevels, NULL));
        }
        t = (now_us() - t) / iters;
        MPI_Allreduce(MPI_IN_PLACE, &t, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (g_rank == 0) {
            const double bw = bytes / t / 1e3;
            printf("%12zu %10.1f %10.2f %10.2f\n", bytes, t, bw,
                   bw * 2.0 * (world - 1) / world);
        }
    }

    if (g_rank == 0) printf("\n%s (%d ranks)\n", fails ? "FAILED" : "PASSED", world);
    if (dpu) { kccl_comm_destroy(dpu); kccl_dpu_finalize(); }
    if (cpu) {
        kccl_comm_destroy(cpu);
        shm_unlink(mine.sem);
    }
    for (int p = 0; p < nlocal; p++)
        if (peer_buf[p]) munmap(peer_buf[p], max_bytes);
    munmap(recvbuf, max_bytes);
    free(sendbuf);
    MPI_Finalize();
    return fails != 0;
}
