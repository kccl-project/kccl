/**
 * kccl_plugin_lpu_ext.h - public API of the HyperAccel LPU plugin (over HART).
 * Buffers are interleaved HART allocations, allocated or registered through
 * KCCL; sizes are multiples of 512 bytes.  See src/plugins/lpu/README.md.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "kccl/kccl.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The plugin's entry point.  Pass this table itself to kccl_comm_create():
 * the framework finds the plugin's extensions through it. */
kccl_plugin_ops_t* kccl_plugin_register(void);

/* Bootstrap for ranks that are threads of one process: exchanges receive
 * buffers and semaphores through `allgather`, checks that `recvbuf` is an LPU
 * buffer on this rank's device, and creates the peer channels.  Every rank
 * calls it on its own thread after kccl_comm_create(). */
kccl_result_t kccl_lpu_bootstrap(kccl_comm_t comm, void* recvbuf, size_t size,
                                 kccl_bootstrap_allgather_fn allgather, void* ctx);

/* Synchronous copy of logical bytes [off, off + len) of an LPU buffer from or
 * to contiguous host memory, in the interleaved order; off and len are
 * multiples of 512.  Lets an application fill and read buffers without HART. */
kccl_result_t kccl_lpu_memcpy_h2d(void* dev, size_t off, const void* host, size_t len);
kccl_result_t kccl_lpu_memcpy_d2h(void* host, const void* dev, size_t off, size_t len);

/* Device address of logical byte `off` of `dev`; NULL unless off is a
 * multiple of 512. */
void* kccl_lpu_ptr(void* dev, size_t off);

/* How the plugin runs; valid once a communicator exists. */
typedef struct {
    const char* backend;     /* "host" (HART host-mock), "sim" or "hw" */
    const char* reduce;      /* "kernel", "host" or "staged" */
    const char* p2p;         /* "relay" or "direct" */
    int         hw_contract; /* 1: reduce accepts only what the LPU kernels do */
    int         devices;     /* HaGetDeviceCount() */
    uint32_t    num_ch;      /* DRAM channels per device */
    uint64_t    ch_stride;   /* bytes between channel images */
} kccl_lpu_info_t;
kccl_result_t kccl_lpu_get_info(kccl_lpu_info_t* out);

/* Work the plugin did since the last reset, for tests and tuning. */
typedef struct {
    long copy_local;     /* same-device copies */
    long copy_relay;     /* cross-device copies relayed through host memory */
    long copy_direct;    /* cross-device copies HART ran itself */
    long reduce;         /* reduce() calls */
    long launches;       /* reduce kernel launches */
} kccl_lpu_counts_t;
void kccl_lpu_get_counts(kccl_lpu_counts_t* out);
void kccl_lpu_reset_counts(void);

#ifdef __cplusplus
}
#endif
