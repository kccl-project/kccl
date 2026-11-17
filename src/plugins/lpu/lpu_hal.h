/**
 * lpu_hal.h - HART layer of the LPU plugin; every HART call goes through it.
 * Pointers are device addresses of interleaved buffers, already advanced with
 * hal_ptr_add(); lengths are logical bytes.
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include "kccl/kccl_types.h"

namespace kccl_lpu {

/* Bytes of one row: 8 channels x 64-byte words.  The plugin's align_bytes;
 * hal_init() refuses a device whose geometry gives another value. */
constexpr size_t kRow = 512;

enum class Backend { Host, Sim, Hw };
enum class ReduceMode { Kernel, Host, Staged };
enum class P2pMode { Relay, Direct };

struct Config {
    Backend    backend;
    ReduceMode reduce;
    P2pMode    p2p;
    bool       hw_contract;   // reduce takes only what the LPU kernels take
    uint32_t   max_rows;      // rows per kernel launch
    size_t     stage_bytes;   // host staging per relay or staged-reduce step
    int        devices;
    uint32_t   num_ch;
    uint64_t   ch_stride;
    int        version;       // HaDeviceVersion of every device in use
};

// Bind the calling thread to `device` and, on the first call, resolve the
// configuration.  Called from every init(); counted.
kccl_result_t hal_init(int device);
void hal_finalize();
// Valid once hal_init() succeeded.
const Config& hal_config();
// Device the calling thread was bound to by hal_init(), or -1.
int hal_thread_device();

// Allocate on the calling thread's LPU (its last hal_init()).
kccl_result_t hal_alloc(size_t size, uint64_t* da);
// Leaves the table entry, and so the handle, in place when HART fails.
kccl_result_t hal_free(uint64_t da);
// Each registration is an entry of its own, released by its id.
kccl_result_t hal_register(uint64_t da, size_t size, uint64_t* id);
void hal_deregister(uint64_t id);
// Device a known buffer lives on, or -1.
int hal_device_of(uint64_t da);

uint64_t hal_ptr_add(uint64_t base, size_t off);

kccl_result_t hal_copy(uint64_t dst, uint64_t src, size_t len);
kccl_result_t hal_reduce(uint64_t dst, uint64_t src, size_t len,
                         kccl_dtype_t dtype, kccl_reduce_op_t op);
// Same answer on every rank of a communicator: it depends only on the
// configuration and on the chip, which hal_init() requires to be uniform.
kccl_result_t hal_reduce_supported(kccl_dtype_t dtype, kccl_reduce_op_t op);
kccl_result_t hal_h2d(uint64_t dst, const void* host, size_t len);
kccl_result_t hal_d2h(void* host, uint64_t src, size_t len);
kccl_result_t hal_sync();

struct Counts { long copy_local, copy_relay, copy_direct, reduce, launches; };
Counts hal_counts();
void hal_reset_counts();

const char* backend_name(Backend b);
const char* reduce_name(ReduceMode m);
const char* p2p_name(P2pMode m);

}  // namespace kccl_lpu
