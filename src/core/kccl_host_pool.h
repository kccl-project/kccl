/**
 * KCCL - Korean Collective Communication Library
 *
 * kccl_host_pool.h - worker threads for host-side reduce and copy (internal)
 *
 * A pool runs one function over a range split across its threads and the
 * caller, and returns when every part is done.  A communicator owns at most
 * one, created on first use, and drives it from one thread at a time.
 */

#ifndef KCCL_HOST_POOL_H
#define KCCL_HOST_POOL_H

#include <stddef.h>

typedef struct kccl_host_pool kccl_host_pool_t;

/* Process elements [lo, hi) of the job described by arg. */
typedef void (*kccl_host_pool_fn)(void* arg, size_t lo, size_t hi);

/* Threads a pool should use, the caller included: KCCL_HOST_THREADS, else
 * `configured` if positive, else 4, and never more than the CPUs the
 * calling thread may run on. */
int kccl_host_pool_threads(int configured);

/* NULL when a single thread would do or the threads cannot be started. */
kccl_host_pool_t* kccl_host_pool_create(int nthreads);
void kccl_host_pool_destroy(kccl_host_pool_t* pool);

/* fn over [0, n) in parts aligned to `align` elements; NULL pool runs it on
 * the caller. */
void kccl_host_pool_run(kccl_host_pool_t* pool, kccl_host_pool_fn fn,
                        void* arg, size_t n, size_t align);

#endif /* KCCL_HOST_POOL_H */
