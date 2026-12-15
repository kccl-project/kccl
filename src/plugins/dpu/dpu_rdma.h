/**
 * KCCL - Korean Collective Communication Library
 *
 * dpu_rdma.h - RDMA transport of the K-DPU plugin (internal)
 *
 * The common layer (kccl_plugin_dpu.c) keeps the KCCL contract; this
 * transport keeps the following:
 *  - Memory is host memory registered with dpu_rdma_mem_reg().
 *  - put() may complete asynchronously.  Its source may be reused once the
 *    next signal() or flush() to the same peer, or quiesce(), has returned.
 *  - signal() adds one to the peer's count of signals received from this
 *    rank, visible only after every earlier put() to that peer has landed.
 *  - get() returns with the data in place.
 *  - Calls that can block drive receive progress and give up with
 *    KCCL_ERR_TIMEOUT.  Calls on different communicators may run
 *    concurrently.
 *
 * Built without libibverbs, every entry reports KCCL_ERR_NOT_SUPPORTED and
 * the plugin stays on its CPU fallback.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "kccl/kccl.h"

/* KCCL_DPU_HUGE_PAGES=0 leaves buffers on the pages the caller gave them. */
static inline int dpu_huge_pages_enabled(void) {
    const char* e = getenv("KCCL_DPU_HUGE_PAGES");
    return !(e && *e == '0');
}

/* The writes posted to one peer up to some point, per rail. */
#define DPU_RDMA_MAX_RAILS 4
typedef struct { uint64_t posted[DPU_RDMA_MAX_RAILS]; } dpu_rdma_mark_t;

#ifdef KCCL_DPU_HAVE_RDMA

#define DPU_RDMA_API __attribute__((visibility("hidden")))

/* options: "dev=<name>[:<port>][+<name>[:<port>]...],gid=<n>"; NULL or
 * missing keys fall back to KCCL_DPU_IB_DEV and KCCL_DPU_GID_INDEX.  Several
 * devices are used together as rails. */
DPU_RDMA_API kccl_result_t dpu_rdma_open(const char* options, void** vctx);
DPU_RDMA_API void          dpu_rdma_close(void* vctx);

DPU_RDMA_API kccl_result_t dpu_rdma_mem_reg(void* vctx, void* ptr, size_t size, void** mh);
DPU_RDMA_API void          dpu_rdma_mem_dereg(void* vctx, void* mh);

/* Collective: connect the ranks, exchanging what is needed via allgather. */
DPU_RDMA_API kccl_result_t dpu_rdma_comm_open(void* vctx, int nranks, int rank,
                                                kccl_bootstrap_allgather_fn allgather,
                                                void* allgather_ctx, void** vcomm);
DPU_RDMA_API void          dpu_rdma_comm_close(void* vcomm);

/* Collective: [ptr, ptr + size), registered as mh, becomes the window peers
 * put into and get from. */
DPU_RDMA_API kccl_result_t dpu_rdma_expose(void* vcomm, void* ptr, size_t size, void* mh,
                                             kccl_bootstrap_allgather_fn allgather,
                                             void* allgather_ctx);

/* src (put) or dst (get) lies in registered memory; the remote address lies
 * in the peer's window. */
DPU_RDMA_API kccl_result_t dpu_rdma_put(void* vcomm, int peer, const void* src,
                                          void* dst, size_t size);
/* As put(), for the part at offset off of a larger put: every byte takes
 * the rail it would take in one put() of the whole, so a later write to the
 * same address uses the same rail and lands after this one. */
DPU_RDMA_API kccl_result_t dpu_rdma_put_part(void* vcomm, int peer, const void* src,
                                             void* dst, size_t size, size_t off);
DPU_RDMA_API kccl_result_t dpu_rdma_get(void* vcomm, int peer, void* dst,
                                          const void* src, size_t size);
DPU_RDMA_API kccl_result_t dpu_rdma_signal(void* vcomm, int peer);
/* As signal(), but returns once posted; flush() waits for everything sent
 * to peer, after which put() sources may be reused. */
DPU_RDMA_API kccl_result_t dpu_rdma_signal_post(void* vcomm, int peer);
DPU_RDMA_API kccl_result_t dpu_rdma_flush(void* vcomm, int peer);
DPU_RDMA_API kccl_result_t dpu_rdma_signal_count(void* vcomm, int peer, uint64_t* count);
DPU_RDMA_API kccl_result_t dpu_rdma_quiesce(void* vcomm);
/* mark() records the writes posted to peer so far; wait_mark() returns once
 * they have completed, so their source may be reused.  A zero entry waits
 * for nothing on that rail. */
DPU_RDMA_API void          dpu_rdma_mark(void* vcomm, int peer, dpu_rdma_mark_t* mark);
DPU_RDMA_API kccl_result_t dpu_rdma_wait_mark(void* vcomm, int peer,
                                              const dpu_rdma_mark_t* mark);
DPU_RDMA_API void          dpu_rdma_dump(void* vcomm, int peer);

#else

static inline kccl_result_t dpu_rdma_open(const char* o, void** v) {
    (void)o; (void)v; return KCCL_ERR_NOT_SUPPORTED;
}
static inline void dpu_rdma_close(void* v) { (void)v; }
static inline kccl_result_t dpu_rdma_mem_reg(void* v, void* p, size_t s, void** mh) {
    (void)v; (void)p; (void)s; (void)mh; return KCCL_ERR_NOT_SUPPORTED;
}
static inline void dpu_rdma_mem_dereg(void* v, void* mh) { (void)v; (void)mh; }
static inline kccl_result_t dpu_rdma_comm_open(void* v, int n, int r,
                                                kccl_bootstrap_allgather_fn a,
                                                void* ac, void** c) {
    (void)v; (void)n; (void)r; (void)a; (void)ac; (void)c; return KCCL_ERR_NOT_SUPPORTED;
}
static inline void dpu_rdma_comm_close(void* c) { (void)c; }
static inline kccl_result_t dpu_rdma_expose(void* c, void* p, size_t s, void* mh,
                                             kccl_bootstrap_allgather_fn a, void* ac) {
    (void)c; (void)p; (void)s; (void)mh; (void)a; (void)ac; return KCCL_ERR_NOT_SUPPORTED;
}
static inline kccl_result_t dpu_rdma_put(void* c, int p, const void* s, void* d, size_t n) {
    (void)c; (void)p; (void)s; (void)d; (void)n; return KCCL_ERR_NOT_SUPPORTED;
}
static inline kccl_result_t dpu_rdma_put_part(void* c, int p, const void* s, void* d,
                                              size_t n, size_t off) {
    (void)c; (void)p; (void)s; (void)d; (void)n; (void)off; return KCCL_ERR_NOT_SUPPORTED;
}
static inline kccl_result_t dpu_rdma_get(void* c, int p, void* d, const void* s, size_t n) {
    (void)c; (void)p; (void)d; (void)s; (void)n; return KCCL_ERR_NOT_SUPPORTED;
}
static inline kccl_result_t dpu_rdma_signal(void* c, int p) {
    (void)c; (void)p; return KCCL_ERR_NOT_SUPPORTED;
}
static inline kccl_result_t dpu_rdma_signal_post(void* c, int p) {
    (void)c; (void)p; return KCCL_ERR_NOT_SUPPORTED;
}
static inline kccl_result_t dpu_rdma_flush(void* c, int p) {
    (void)c; (void)p; return KCCL_ERR_NOT_SUPPORTED;
}
static inline kccl_result_t dpu_rdma_signal_count(void* c, int p, uint64_t* n) {
    (void)c; (void)p; (void)n; return KCCL_ERR_NOT_SUPPORTED;
}
static inline void dpu_rdma_dump(void* c, int p) { (void)c; (void)p; }
static inline kccl_result_t dpu_rdma_quiesce(void* c) {
    (void)c; return KCCL_ERR_NOT_SUPPORTED;
}
static inline void dpu_rdma_mark(void* c, int p, dpu_rdma_mark_t* m) {
    (void)c; (void)p;
    for (int i = 0; i < DPU_RDMA_MAX_RAILS; i++) m->posted[i] = 0;
}
static inline kccl_result_t dpu_rdma_wait_mark(void* c, int p, const dpu_rdma_mark_t* m) {
    (void)c; (void)p; (void)m; return KCCL_ERR_NOT_SUPPORTED;
}

#endif
