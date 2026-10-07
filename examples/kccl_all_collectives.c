/**
 * kccl_all_collectives.c — KCCL all-collectives CPU example
 *
 * Runs every collective in sequence using 4 pthreads as ranks:
 *   AllReduce, AllGather, ReduceScatter, Broadcast, Barrier
 *
 * Build:
 *   gcc -o kccl_all_collectives kccl_all_collectives.c \
 *       -I/usr/local/include -L/usr/local/lib/kccl \
 *       -lkccl -ldl -lpthread
 *
 * Run:
 *   export LD_LIBRARY_PATH=/usr/local/lib/kccl:$LD_LIBRARY_PATH
 *   ./kccl_all_collectives
 *
 * Expected output:
 *   [AllReduce SUM] result[0]=10  (expected: 10)
 *   [AllGather]     result[0..3]=0 1 2 3  (expected: 0 1 2 3)
 *   [ReduceScatter] result[0]=10  (expected: 10)
 *   [Broadcast]     rank0 buf[0]=1  (expected: 1)
 *   [Broadcast]     rank1 buf[0]=1  (expected: 1)
 *   [Broadcast]     rank2 buf[0]=1  (expected: 1)
 *   [Broadcast]     rank3 buf[0]=1  (expected: 1)
 *   [Barrier]       rank0 passed
 *   [Barrier]       rank1 passed
 *   [Barrier]       rank2 passed
 *   [Barrier]       rank3 passed
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "kccl/kccl.h"

#define NRANKS 4
#define N      256

/* ── Shared state for intra-process bootstrap ── */
static void*    g_recvbuf_ptrs[NRANKS];
static size_t   g_recvbuf_sizes[NRANKS];
static void*    g_own_sems[NRANKS];
static pthread_barrier_t g_boot_barrier;
static pthread_mutex_t   g_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct { int rank; int nranks; } rank_arg_t;

static kccl_comm_t bootstrap(int rank, int nranks,
                              kccl_plugin_ops_t* ops,
                              kccl_config_t* cfg,
                              float* recvbuf)
{
    kccl_comm_t comm = NULL;
    kccl_comm_create(&comm, nranks, rank, ops, cfg);

    kccl_semaphore_t own_sem = NULL;
    kccl_comm_get_own_sem(comm, &own_sem);

    pthread_mutex_lock(&g_lock);
    g_recvbuf_ptrs[rank]  = recvbuf;
    g_recvbuf_sizes[rank] = N * sizeof(float);
    g_own_sems[rank]      = (void*)(uintptr_t)own_sem;
    pthread_mutex_unlock(&g_lock);

    pthread_barrier_wait(&g_boot_barrier);

    /* Register every rank's buffer, our own included: registering ourselves
     * tells the framework where peers PUT into this rank, which Broadcast
     * and ReduceScatter need. */
    for (int peer = 0; peer < nranks; peer++) {
        kccl_comm_register_peer_buf(comm, peer,
            g_recvbuf_ptrs[peer], g_recvbuf_sizes[peer]);
        if (peer == rank) continue;
        kccl_comm_set_peer_sem(comm, peer,
            (kccl_semaphore_t)(uintptr_t)g_own_sems[peer]);
    }

    pthread_barrier_wait(&g_boot_barrier);
    return comm;
}

static void* rank_main(void* arg)
{
    rank_arg_t* ra = (rank_arg_t*)arg;
    int rank = ra->rank, nranks = ra->nranks;

    kccl_plugin_ops_t* ops = NULL;
    kccl_plugin_load("libkccl_plugin_cpu.so", &ops);

    kccl_config_t cfg = {
        .device_type     = KCCL_DEVICE_CPU,
        .max_buffer_size = 64 * 1024 * 1024,
    };
    kccl_init(&cfg);

    float* recvbuf = (float*)malloc(N * sizeof(float));
    kccl_comm_t comm = bootstrap(rank, nranks, ops, &cfg, recvbuf);

    /* ─── AllReduce ─── */
    for (int i = 0; i < N; i++) recvbuf[i] = (float)(rank + 1);
    kccl_allreduce(recvbuf, recvbuf, N,
                   KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL);
    if (rank == 0)
        printf("[AllReduce SUM] result[0]=%.0f  (expected: %d)\n",
               recvbuf[0], 1+2+3+4);

    /* ─── AllGather ─── */
    float sendbuf_ag[N/4], recvbuf_ag[N];
    for (int i = 0; i < N/4; i++) sendbuf_ag[i] = (float)(rank * 10 + i);
    memset(recvbuf_ag, 0, sizeof(recvbuf_ag));
    kccl_allgather(sendbuf_ag, recvbuf_ag, N/4,
                   KCCL_DTYPE_FLOAT32, comm, NULL);
    if (rank == 0)
        printf("[AllGather]     result[0..3]=%.0f %.0f %.0f %.0f  (expected: 0 1 2 3)\n",
               recvbuf_ag[0], recvbuf_ag[1], recvbuf_ag[2], recvbuf_ag[3]);

    /* ─── ReduceScatter ─── */
    float sendbuf_rs[N], recvbuf_rs[N/4];
    for (int i = 0; i < N; i++) sendbuf_rs[i] = (float)(rank + 1);
    memset(recvbuf_rs, 0, sizeof(recvbuf_rs));
    kccl_reducescatter(sendbuf_rs, recvbuf_rs, N/4,
                       KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL);
    if (rank == 0)
        printf("[ReduceScatter] result[0]=%.0f  (expected: 10)\n", recvbuf_rs[0]);

    /* ─── Broadcast ─── */
    float bcast_buf[16];
    if (rank == 0) for (int i = 0; i < 16; i++) bcast_buf[i] = (float)(i+1);
    else           memset(bcast_buf, 0, sizeof(bcast_buf));
    kccl_broadcast(bcast_buf, 16, KCCL_DTYPE_FLOAT32, 0, comm, NULL);
    printf("[Broadcast]     rank%d buf[0]=%.0f  (expected: 1)\n", rank, bcast_buf[0]);

    /* ─── Barrier ─── */
    kccl_barrier(comm, NULL);
    printf("[Barrier]       rank%d passed\n", rank);

    free(recvbuf);
    kccl_comm_destroy(comm);
    kccl_finalize();
    return NULL;
}

int main(void)
{
    pthread_barrier_init(&g_boot_barrier, NULL, NRANKS);

    pthread_t threads[NRANKS];
    rank_arg_t args[NRANKS];
    for (int r = 0; r < NRANKS; r++) {
        args[r].rank = r; args[r].nranks = NRANKS;
        pthread_create(&threads[r], NULL, rank_main, &args[r]);
    }
    for (int r = 0; r < NRANKS; r++) pthread_join(threads[r], NULL);
    pthread_barrier_destroy(&g_boot_barrier);
    return 0;
}
