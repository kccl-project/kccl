/**
 * KCCL - Korean Collective Communication Library
 *
 * kccl_plugin_dpu_ext.h - K-DPU plugin extension API
 *
 * Without these calls the plugin runs its in-process CPU fallback.  With
 * them it moves data between hosts over RDMA (RoCE v2):
 *
 *   1. kccl_dpu_init()            before creating any DPU communicator
 *   2. kccl_comm_create(...)      with the DPU plugin ops
 *   3. kccl_dpu_bootstrap(...)    on every rank
 *   4. ... collectives ...
 *   5. kccl_comm_destroy(...)
 *   6. kccl_dpu_finalize()
 */

#pragma once

#include "kccl/kccl.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Open the RDMA devices used by every DPU communicator in this process.
 *
 * @param options  "dev=<name>[:<port>][+<name>[:<port>]...],gid=<n>", or NULL
 *                 for KCCL_DPU_OPTS.  Several devices are used together.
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
 * Connect a DPU communicator.  Call on every rank right after
 * kccl_comm_create(), instead of kccl_comm_exchange_peer_info() and
 * kccl_comm_setup_p2p_channels(), which it runs as well.
 *
 * @param recvbuf    The window peers write into.  Collectives must use it as
 *                   their receive buffer (AllGather and AllToAll need
 *                   nranks * count elements); ReduceScatter needs a separate
 *                   output buffer.
 * @param allgather  Bootstrap allgather (e.g. MPI_Allgather wrapper).
 *
 * After kccl_dpu_init() the primitives move data over RDMA from then on;
 * without it, this only performs the KCCL peer exchange for the CPU
 * fallback.
 */
kccl_result_t kccl_dpu_bootstrap(kccl_comm_t comm, void* recvbuf, size_t size,
                                 kccl_bootstrap_allgather_fn allgather,
                                 void* allgather_ctx);

/**
 * Drop the reference taken by kccl_dpu_init().  The device closes once the
 * last communicator using it is destroyed.
 */
kccl_result_t kccl_dpu_finalize(void);

#ifdef __cplusplus
}
#endif
