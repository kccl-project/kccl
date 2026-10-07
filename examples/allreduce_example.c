/**
 * allreduce_example.c — KCCL AllReduce CPU example
 *
 * Runs a float32 SUM AllReduce using 4 pthreads as ranks.
 * Each rank holds a buffer initialized to (rank+1); after the AllReduce
 * every rank must observe 1+2+3+4 = 10.0.
 *
 * Build:
 *   gcc -o allreduce_example allreduce_example.c \
 *       -I/usr/local/include -L/usr/local/lib/kccl \
 *       -lkccl -ldl -lpthread
 *
 * Run:
 *   export LD_LIBRARY_PATH=/usr/local/lib/kccl:$LD_LIBRARY_PATH
 *   ./allreduce_example
 *
 * Or, from the build directory:
 *   gcc -o allreduce_example allreduce_example.c \
 *       -I../include -L. -lkccl -ldl -lpthread
 *   export LD_LIBRARY_PATH=.:$LD_LIBRARY_PATH
 *   ./allreduce_example
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "kccl/kccl.h"

#define NRANKS 4
#define N      1024

/* ── Shared state for intra-process bootstrap ── */
static void*    g_recvbuf_ptrs[NRANKS];
static size_t   g_recvbuf_sizes[NRANKS];
static void*    g_sem_ptrs[NRANKS];
static pthread_barrier_t g_barrier;
static pthread_mutex_t   g_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    int rank;
    int nranks;
} rank_arg_t;

static void* rank_main(void* arg)
{
    rank_arg_t* ra   = (rank_arg_t*)arg;
    int rank         = ra->rank;
    int nranks       = ra->nranks;

    /* 1. Load the CPU plugin */
    kccl_plugin_ops_t* ops = NULL;
    kccl_result_t rc = kccl_plugin_load("libkccl_plugin_cpu.so", &ops);
    if (rc != KCCL_SUCCESS) {
        fprintf(stderr, "[rank %d] plugin load failed: %s\n",
                rank, kccl_result_str(rc));
        return NULL;
    }

    /* 2. Configure and initialize */
    kccl_config_t cfg = {
        .device_type     = KCCL_DEVICE_CPU,
        .device_id       = 0,
        .max_buffer_size = 64 * 1024 * 1024,
    };
    kccl_init(&cfg);

    /* 3. Create the communicator */
    kccl_comm_t comm = NULL;
    kccl_comm_create(&comm, nranks, rank, ops, &cfg);

    /* 4. Allocate and initialize recvbuf: each rank fills it with (rank+1) */
    float* recvbuf = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++)
        recvbuf[i] = (float)(rank + 1);

    /* 5. Bootstrap: publish own buffer and semaphore to the shared state */
    kccl_semaphore_t own_sem = NULL;
    kccl_comm_get_own_sem(comm, &own_sem);

    pthread_mutex_lock(&g_lock);
    g_recvbuf_ptrs[rank]  = recvbuf;
    g_recvbuf_sizes[rank] = N * sizeof(float);
    g_sem_ptrs[rank]      = (void*)(uintptr_t)own_sem;
    pthread_mutex_unlock(&g_lock);

    pthread_barrier_wait(&g_barrier);   /* wait until every rank has published */

    /* 6. Register peer information */
    for (int peer = 0; peer < nranks; peer++) {
        if (peer == rank) continue;
        kccl_comm_register_peer_buf(comm, peer,
            g_recvbuf_ptrs[peer], g_recvbuf_sizes[peer]);
        kccl_comm_set_peer_sem(comm, peer,
            (kccl_semaphore_t)(uintptr_t)g_sem_ptrs[peer]);
    }

    pthread_barrier_wait(&g_barrier);   /* fence: registration complete */

    /* 7. AllReduce SUM (in-place) */
    rc = kccl_allreduce(
        recvbuf, recvbuf, N,
        KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
        comm, NULL
    );
    if (rc != KCCL_SUCCESS) {
        fprintf(stderr, "[rank %d] AllReduce failed: %s\n",
                rank, kccl_result_str(rc));
    }

    /* 8. Verify the result (4 ranks: 1+2+3+4 = 10) */
    int pass = 1;
    for (int i = 0; i < N; i++) {
        if (recvbuf[i] != 10.0f) { pass = 0; break; }
    }
    printf("[rank %d] recvbuf[0] = %.1f  (expected: 10.0)  %s\n",
           rank, recvbuf[0], pass ? "PASS" : "FAIL");

    /* 9. Cleanup */
    free(recvbuf);
    kccl_comm_destroy(comm);
    kccl_finalize();
    return NULL;
}

int main(void)
{
    pthread_barrier_init(&g_barrier, NULL, NRANKS);

    pthread_t  threads[NRANKS];
    rank_arg_t args[NRANKS];
    for (int r = 0; r < NRANKS; r++) {
        args[r].rank   = r;
        args[r].nranks = NRANKS;
        pthread_create(&threads[r], NULL, rank_main, &args[r]);
    }
    for (int r = 0; r < NRANKS; r++)
        pthread_join(threads[r], NULL);

    pthread_barrier_destroy(&g_barrier);
    return 0;
}
