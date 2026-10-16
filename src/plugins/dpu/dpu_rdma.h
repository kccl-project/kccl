/**
 * KCCL - Korean Collective Communication Library
 *
 * dpu_rdma.h - RDMA transport of the K-DPU plugin (internal)
 *
 * Opens the RDMA device and registers host memory with it.
 *
 * Built without libibverbs, every entry reports KCCL_ERR_NOT_SUPPORTED and
 * the plugin stays on its CPU fallback.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "kccl/kccl.h"

#ifdef KCCL_DPU_HAVE_RDMA

#define DPU_RDMA_API __attribute__((visibility("hidden")))

/* options: "dev=<name>[:<port>],gid=<n>"; NULL or missing keys fall back to
 * KCCL_DPU_IB_DEV and KCCL_DPU_GID_INDEX. */
DPU_RDMA_API kccl_result_t dpu_rdma_open(const char* options, void** vctx);
DPU_RDMA_API void          dpu_rdma_close(void* vctx);

DPU_RDMA_API kccl_result_t dpu_rdma_mem_reg(void* vctx, void* ptr, size_t size, void** mh);
DPU_RDMA_API void          dpu_rdma_mem_dereg(void* vctx, void* mh);

#else

static inline kccl_result_t dpu_rdma_open(const char* o, void** v) {
    (void)o; (void)v; return KCCL_ERR_NOT_SUPPORTED;
}
static inline void dpu_rdma_close(void* v) { (void)v; }
static inline kccl_result_t dpu_rdma_mem_reg(void* v, void* p, size_t s, void** mh) {
    (void)v; (void)p; (void)s; (void)mh; return KCCL_ERR_NOT_SUPPORTED;
}
static inline void dpu_rdma_mem_dereg(void* v, void* mh) { (void)v; (void)mh; }

#endif
