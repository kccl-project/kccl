/**
 * KCCL Hello World Example
 * Demonstrates all 8 primitives and collective operations.
 * Runs single-rank (no MPI needed).
 *
 * Build: cmake && make hello_kccl
 * Run:   ./hello_kccl
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"

extern kccl_plugin_ops_t* kccl_plugin_register(void);

#define N 16

int main(void) {
    printf("\n");
    printf("╔═══════════════════════════════════════════════════╗\n");
    printf("║   KCCL v%s - Korean Collective Communication Lib  ║\n", kccl_version());
    printf("║   ETRI © 2025                                     ║\n");
    printf("╚═══════════════════════════════════════════════════╝\n\n");

    /* ── Setup ── */
    kccl_plugin_ops_t* ops = kccl_plugin_register();
    kccl_config_t cfg = {
        .device_type = KCCL_DEVICE_CPU,
        .device_id   = 0,
        .max_buffer_size = 64 * 1024 * 1024,
    };

    kccl_init(&cfg);
    kccl_comm_t   comm;
    kccl_stream_t stream;
    kccl_comm_create(&comm, 1, 0, ops, &cfg);
    kccl_stream_create(&stream, comm);

    /* Direct primitive channel */
    kccl_channel_t   ch;
    kccl_semaphore_t sem;
    ops->channel_create(&ch, comm, 0, KCCL_TRANSPORT_INTRA_NODE);
    ops->sem_create(&sem, comm);

    /* ── Buffers ── */
    float src[N], dst[N], tmp[N];
    for (int i = 0; i < N; i++) src[i] = (float)(i + 1);
    memset(dst, 0, sizeof(dst));

    kccl_buffer_t lb = { .ptr=src, .size=N*4, .dtype=KCCL_DTYPE_FLOAT32, .count=N };
    kccl_buffer_t rb = { .ptr=dst, .size=N*4, .dtype=KCCL_DTYPE_FLOAT32, .count=N };

    printf("── Primitive 1: PUT ─────────────────────────────────\n");
    ops->put(ch, 0, &lb, &rb, N*4, (kccl_stream_t)NULL);
    printf("  src[0..3] = %.0f %.0f %.0f %.0f\n",
           src[0],src[1],src[2],src[3]);
    printf("  dst[0..3] = %.0f %.0f %.0f %.0f  (after PUT)\n\n",
           dst[0],dst[1],dst[2],dst[3]);

    printf("── Primitive 2: GET ─────────────────────────────────\n");
    memset(tmp, 0, sizeof(tmp));
    kccl_buffer_t tb = { .ptr=tmp, .size=N*4, .dtype=KCCL_DTYPE_FLOAT32, .count=N };
    ops->get(ch, 0, &tb, &rb, N*4, (kccl_stream_t)NULL);
    printf("  tmp[0..3] = %.0f %.0f %.0f %.0f  (after GET from dst)\n\n",
           tmp[0],tmp[1],tmp[2],tmp[3]);

    printf("── Primitives 3+4: SIGNAL + WAIT ────────────────────\n");
    ops->signal(ch, 0, sem, (kccl_stream_t)NULL);
    ops->signal(ch, 0, sem, (kccl_stream_t)NULL);
    uint64_t v; ops->sem_get_value(sem, &v);
    printf("  Semaphore after 2 signals: %llu\n", (unsigned long long)v);
    kccl_result_t wr = ops->wait(ch, 0, sem, 2, 1000000, (kccl_stream_t)NULL);
    printf("  Wait(expected=2): %s\n\n", kccl_result_str(wr));

    printf("── Primitive 5: READ (with offset) ──────────────────\n");
    float half[N/2];
    kccl_buffer_t hb = { .ptr=half, .size=N/2*4, .dtype=KCCL_DTYPE_FLOAT32, .count=N/2 };
    ops->read(ch, 0, &hb, &rb, N/2*4 /*offset=8 elems*/, N/2*4, (kccl_stream_t)NULL);
    printf("  dst[8..11] = %.0f %.0f %.0f %.0f\n",
           dst[8],dst[9],dst[10],dst[11]);
    printf("  half[0..3] = %.0f %.0f %.0f %.0f  (READ from offset=8)\n\n",
           half[0],half[1],half[2],half[3]);

    printf("── Primitive 6: WRITE (with offset) ─────────────────\n");
    float patch[4] = {99,99,99,99};
    kccl_buffer_t pb = { .ptr=patch, .size=16, .dtype=KCCL_DTYPE_FLOAT32, .count=4 };
    ops->write(ch, 0, &pb, &rb, 0 /*offset=0*/, 16, (kccl_stream_t)NULL);
    printf("  dst[0..3] = %.0f %.0f %.0f %.0f  (after WRITE patch=99)\n\n",
           dst[0],dst[1],dst[2],dst[3]);

    printf("── Primitive 7: REDUCE (SUM) ────────────────────────\n");
    float a[4] = {1,2,3,4};
    float b[4] = {10,20,30,40};
    kccl_buffer_t ab = { .ptr=a, .size=16, .dtype=KCCL_DTYPE_FLOAT32, .count=4 };
    kccl_buffer_t bb = { .ptr=b, .size=16, .dtype=KCCL_DTYPE_FLOAT32, .count=4 };
    ops->reduce(ch, 0, &ab, &bb, 4, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
                (kccl_stream_t)NULL);
    printf("  a + b  = %.0f %.0f %.0f %.0f  (REDUCE SUM)\n\n",
           a[0],a[1],a[2],a[3]);

    printf("── Primitive 8: BROADCAST ───────────────────────────\n");
    float bcast[4] = {7,7,7,7};
    kccl_buffer_t bcb = { .ptr=bcast, .size=16, .dtype=KCCL_DTYPE_FLOAT32, .count=4 };
    ops->broadcast(ch, 0, &bcb, 4, KCCL_DTYPE_FLOAT32, (kccl_stream_t)NULL);
    printf("  broadcast buf = %.0f %.0f %.0f %.0f  (BROADCAST from root=0)\n\n",
           bcast[0],bcast[1],bcast[2],bcast[3]);

    printf("── High-level Collectives ───────────────────────────\n");
    float sr[N]; for (int i=0;i<N;i++) sr[i]=(float)(i+1);
    float rv[N] = {0};
    kccl_allreduce(sr, rv, N, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, stream);
    printf("  AllReduce SUM  rv[0..3] = %.0f %.0f %.0f %.0f\n",
           rv[0],rv[1],rv[2],rv[3]);

    float ag_send[N]; for(int i=0;i<N;i++) ag_send[i]=(float)i;
    float ag_recv[N]={0};
    kccl_allgather(ag_send, ag_recv, N, KCCL_DTYPE_FLOAT32, comm, stream);
    printf("  AllGather      ag_recv[0..3] = %.0f %.0f %.0f %.0f\n",
           ag_recv[0],ag_recv[1],ag_recv[2],ag_recv[3]);

    kccl_barrier(comm, stream);
    printf("  Barrier        OK\n\n");

    /* ── Cleanup ── */
    ops->channel_destroy(ch);
    ops->sem_destroy(sem);
    kccl_stream_destroy(stream);
    kccl_comm_destroy(comm);
    kccl_finalize();

    printf("All primitives and collectives completed successfully.\n\n");
    return 0;
}
