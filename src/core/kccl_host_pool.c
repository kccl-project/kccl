/**
 * KCCL - Korean Collective Communication Library
 *
 * kccl_host_pool.c - worker threads for host-side reduce and copy
 *
 * Workers spin for a while after each job, because a collective hands them
 * one per ring piece and a sleeping thread takes tens of microseconds to
 * wake, then block on a condition variable.
 */

#define _GNU_SOURCE
#include "kccl_host_pool.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define POOL_MAX_THREADS  64
#define POOL_SPIN_ROUNDS  (1 << 16)

struct kccl_host_pool {
    int               nworkers;
    pthread_t         threads[POOL_MAX_THREADS];
    pthread_mutex_t   lock;
    pthread_cond_t    wake;
    atomic_uint_fast64_t gen;      /* bumped once per job */
    atomic_int        pending;     /* workers still on the current job */
    atomic_int        stop;

    kccl_host_pool_fn fn;
    void*             arg;
    size_t            n, align;
};

typedef struct { kccl_host_pool_t* pool; int part; } worker_arg_t;

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

/* Part `part` of `parts` over [0, n), on `align`-element boundaries. */
static void run_part(kccl_host_pool_t* p, int part, int parts) {
    const size_t blocks = p->n / p->align + (p->n % p->align != 0);
    const size_t q = blocks / (size_t)parts, r = blocks % (size_t)parts;
    const size_t b0 = q * (size_t)part + ((size_t)part < r ? (size_t)part : r);
    const size_t b1 = b0 + q + ((size_t)part < r);
    const size_t lo = b0 * p->align;
    const size_t hi = b1 >= blocks ? p->n : b1 * p->align;
    if (b0 < b1) p->fn(p->arg, lo, hi);
}

static void* worker_main(void* a) {
    kccl_host_pool_t* p = ((worker_arg_t*)a)->pool;
    const int part = ((worker_arg_t*)a)->part;
    free(a);
    uint64_t seen = 0;
    for (;;) {
        uint64_t g;
        int spins = 0;
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == seen) {
            if (++spins < POOL_SPIN_ROUNDS) { cpu_relax(); continue; }
            pthread_mutex_lock(&p->lock);
            while (atomic_load(&p->gen) == seen) pthread_cond_wait(&p->wake, &p->lock);
            pthread_mutex_unlock(&p->lock);
        }
        seen = g;
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
        run_part(p, part, p->nworkers + 1);
        atomic_fetch_sub_explicit(&p->pending, 1, memory_order_release);
    }
}

int kccl_host_pool_threads(int configured) {
    int want = configured > 0 ? configured : 4;
    const char* e = getenv("KCCL_HOST_THREADS");
    if (e && *e) want = atoi(e);
    if (want < 1) want = 1;
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0 && CPU_COUNT(&set) < want)
        want = CPU_COUNT(&set);
    return want > POOL_MAX_THREADS ? POOL_MAX_THREADS : want;
}

static void pool_stop(kccl_host_pool_t* p, int started) {
    pthread_mutex_lock(&p->lock);
    atomic_store(&p->stop, 1);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->lock);
    for (int i = 0; i < started; i++) pthread_join(p->threads[i], NULL);
    pthread_cond_destroy(&p->wake);
    pthread_mutex_destroy(&p->lock);
    free(p);
}

kccl_host_pool_t* kccl_host_pool_create(int nthreads) {
    if (nthreads < 2) return NULL;
    if (nthreads > POOL_MAX_THREADS) nthreads = POOL_MAX_THREADS;
    kccl_host_pool_t* p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->wake, NULL);
    atomic_init(&p->gen, 0);
    atomic_init(&p->pending, 0);
    atomic_init(&p->stop, 0);
    p->nworkers = nthreads - 1;
    for (int i = 0; i < p->nworkers; i++) {
        worker_arg_t* a = malloc(sizeof(*a));
        if (a) *a = (worker_arg_t){ p, i + 1 };
        if (!a || pthread_create(&p->threads[i], NULL, worker_main, a) != 0) {
            free(a);
            fprintf(stderr, "[KCCL] host pool: cannot start worker threads; "
                            "reducing on one thread\n");
            pool_stop(p, i);
            return NULL;
        }
    }
    return p;
}

void kccl_host_pool_destroy(kccl_host_pool_t* p) {
    if (p) pool_stop(p, p->nworkers);
}

void kccl_host_pool_run(kccl_host_pool_t* p, kccl_host_pool_fn fn,
                        void* arg, size_t n, size_t align) {
    if (!p) { fn(arg, 0, n); return; }
    p->fn = fn;
    p->arg = arg;
    p->n = n;
    p->align = align ? align : 1;
    atomic_store_explicit(&p->pending, p->nworkers, memory_order_relaxed);
    pthread_mutex_lock(&p->lock);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->lock);
    run_part(p, 0, p->nworkers + 1);
    while (atomic_load_explicit(&p->pending, memory_order_acquire) > 0) cpu_relax();
}
