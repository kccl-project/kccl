/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI (Electronics and Telecommunications Research Institute)
 *
 * kccl_types.h - Core type definitions for KCCL
 *
 * KCCL provides a vendor-neutral, high-performance collective communication
 * framework supporting heterogeneous AI accelerators.
 *
 * Architecture:
 *   AI Framework  : PyTorch, vLLM, user applications
 *   L4 CCL API    : the collectives (kccl.h)
 *   L3 CCL Algorithm : hardware-agnostic algorithms (kccl_collectives.c)
 *   L2 CCL Abstraction Framework : the 8 primitives (kccl_primitives.h)
 *   L1 CCL Plugin : one implementation of the 8 primitives per device type
 *   Vendor SDK / Hardware : CUDA, libibverbs, accelerator SDKs; CPU, GPU, NPU, DPU ...
 */

#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Version
 * ========================================================================= */
#define KCCL_MAJOR_VERSION  1
#define KCCL_MINOR_VERSION  0
#define KCCL_PATCH_VERSION  0
#define KCCL_VERSION_STRING "1.0.0"

/* =========================================================================
 * Return codes
 * ========================================================================= */
typedef enum {
    KCCL_SUCCESS              = 0,
    KCCL_ERR_INVALID_ARGUMENT = 1,
    KCCL_ERR_NOT_INITIALIZED  = 2,
    KCCL_ERR_OUT_OF_MEMORY    = 3,
    KCCL_ERR_NOT_SUPPORTED    = 4,
    KCCL_ERR_TRANSPORT        = 5,
    KCCL_ERR_TIMEOUT          = 6,
    KCCL_ERR_PLUGIN_LOAD      = 7,
    KCCL_ERR_INTERNAL         = 8,
} kccl_result_t;

/* =========================================================================
 * Device types  (L1 Plugin targets)
 * ========================================================================= */
typedef enum {
    KCCL_DEVICE_CPU     = 0,   /**< CPU (reference plugin)         */
    KCCL_DEVICE_GPU     = 1,   /**< NVIDIA GPU via CUDA            */
    KCCL_DEVICE_KNPU    = 2,   /**< K-NPU plugin (HyperAccel)      */
    KCCL_DEVICE_KDPU    = 3,   /**< K-DPU plugin (MangoBoost)      */
    KCCL_DEVICE_UNKNOWN = 255,
} kccl_device_type_t;

/* =========================================================================
 * Data types
 * ========================================================================= */
typedef enum {
    KCCL_DTYPE_INT8    = 0,
    KCCL_DTYPE_INT32   = 1,
    KCCL_DTYPE_INT64   = 2,
    KCCL_DTYPE_FLOAT16 = 3,
    KCCL_DTYPE_BFLOAT16= 4,
    KCCL_DTYPE_FLOAT32 = 5,
    KCCL_DTYPE_FLOAT64 = 6,
} kccl_dtype_t;

/* =========================================================================
 * Reduction operations
 * ========================================================================= */
typedef enum {
    KCCL_REDUCE_SUM  = 0,
    KCCL_REDUCE_PROD = 1,
    KCCL_REDUCE_MAX  = 2,
    KCCL_REDUCE_MIN  = 3,
    KCCL_REDUCE_AVG  = 4,
} kccl_reduce_op_t;

/* =========================================================================
 * Memory flags
 * ========================================================================= */
typedef enum {
    KCCL_MEM_HOST          = 0x01,  /**< Pinned host memory         */
    KCCL_MEM_DEVICE        = 0x02,  /**< Device memory              */
    KCCL_MEM_PEER_READABLE = 0x04,  /**< Accessible by peer devices */
    KCCL_MEM_PEER_WRITABLE = 0x08,  /**< Writable by peer devices   */
} kccl_mem_flags_t;

/* =========================================================================
 * Transport types
 * ========================================================================= */
typedef enum {
    KCCL_TRANSPORT_INTRA_NODE = 0,  /**< NVLink / PCIe P2P         */
    KCCL_TRANSPORT_INTER_NODE = 1,  /**< InfiniBand / Ethernet     */
    KCCL_TRANSPORT_AUTO       = 2,  /**< Auto-select               */
} kccl_transport_t;

/* =========================================================================
 * Opaque handles
 * ========================================================================= */
typedef struct kccl_context_s*     kccl_context_t;
typedef struct kccl_comm_s*        kccl_comm_t;
typedef struct kccl_channel_s*     kccl_channel_t;
typedef struct kccl_memory_s*      kccl_memory_t;
typedef struct kccl_stream_s*      kccl_stream_t;   /**< Abstracted stream/queue */
typedef struct kccl_semaphore_s*   kccl_semaphore_t;

/* =========================================================================
 * Configuration
 * ========================================================================= */
typedef struct {
    kccl_device_type_t device_type;
    int                device_id;
    kccl_transport_t   preferred_transport;
    size_t             max_buffer_size;     /**< Max scratch buffer (bytes) */
    int                num_threads;         /**< Worker threads (0=auto)    */
    const char*        plugin_path;         /**< Override plugin search path */
} kccl_config_t;

/* =========================================================================
 * Communicator info
 * ========================================================================= */
typedef struct {
    int rank;
    int nranks;
    int local_rank;
    int local_nranks;
    kccl_device_type_t device_type;
} kccl_comm_info_t;

/* =========================================================================
 * Buffer descriptor  (passed to primitives)
 * ========================================================================= */
typedef struct {
    void*          ptr;          /**< Device / host pointer         */
    size_t         size;         /**< Buffer size in bytes          */
    kccl_dtype_t   dtype;        /**< Element data type             */
    size_t         count;        /**< Number of elements            */
    kccl_memory_t  mem_handle;   /**< Registered memory handle      */
} kccl_buffer_t;

/* =========================================================================
 * Utility macros
 * ========================================================================= */
#define KCCL_CHECK(expr)                                           \
    do {                                                           \
        kccl_result_t _r = (expr);                                 \
        if (_r != KCCL_SUCCESS) {                                  \
            fprintf(stderr, "[KCCL] Error %d at %s:%d\n",         \
                    _r, __FILE__, __LINE__);                       \
            return _r;                                             \
        }                                                          \
    } while (0)

static inline size_t kccl_dtype_size(kccl_dtype_t dt) {
    switch (dt) {
        case KCCL_DTYPE_INT8:     return 1;
        case KCCL_DTYPE_INT32:    return 4;
        case KCCL_DTYPE_INT64:    return 8;
        case KCCL_DTYPE_FLOAT16:  return 2;
        case KCCL_DTYPE_BFLOAT16: return 2;
        case KCCL_DTYPE_FLOAT32:  return 4;
        case KCCL_DTYPE_FLOAT64:  return 8;
        default:                  return 0;
    }
}

#ifdef __cplusplus
}
#endif
