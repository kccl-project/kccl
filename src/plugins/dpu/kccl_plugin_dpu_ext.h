/**
 * KCCL - Korean Collective Communication Library
 *
 * kccl_plugin_dpu_ext.h - K-DPU plugin extension API
 *
 * kccl_dpu_init() opens an RDMA (RoCE v2) device for the DPU communicators
 * of this process; the primitives still run the in-process CPU fallback.
 *
 *   1. kccl_dpu_init()            before creating any DPU communicator
 *   2. kccl_comm_create(...)      with the DPU plugin ops
 *   3. ... collectives ...
 *   4. kccl_comm_destroy(...)
 *   5. kccl_dpu_finalize()
 */

#pragma once

#include "kccl/kccl_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Open the RDMA device used by every DPU communicator in this process.
 *
 * @param options  "dev=<name>[:<port>],gid=<n>", or NULL for KCCL_DPU_OPTS.
 *                 Keys left out come from KCCL_DPU_IB_DEV and
 *                 KCCL_DPU_GID_INDEX, else the first device with an active
 *                 RoCE port and its first RoCE v2 IPv4 GID.
 *
 * Fails with KCCL_ERR_NOT_SUPPORTED if the plugin was built without
 * libibverbs or no usable device is found, and with
 * KCCL_ERR_INVALID_ARGUMENT if it was already called or a DPU communicator
 * already exists.
 */
kccl_result_t kccl_dpu_init(const char* options);

/**
 * Drop the reference taken by kccl_dpu_init().  The device closes once the
 * last communicator using it is destroyed.
 */
kccl_result_t kccl_dpu_finalize(void);

#ifdef __cplusplus
}
#endif
