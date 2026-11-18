/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_primitives.h - The 8 Core Primitive APIs (L2 CCL Abstraction Framework)
 *
 * Design principle of the 8 primitives:
 *   Every collective operation on a PCIe-attached accelerator can be
 *   expressed in terms of the eight primitives below.  KCCL adopts this
 *   principle and provides an independent implementation that does not
 *   depend on any external communication library.
 *
 * Plugin authors (for accelerator vendors' devices, NICs, etc.) implement
 * kccl_plugin_ops_t to provide device-specific implementations of these
 * 8 primitives, which are then used by L3 algorithms automatically.
 */

#pragma once

#include "kccl_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Forward declarations
 * ========================================================================= */
typedef struct kccl_plugin_ops_s  kccl_plugin_ops_t;
typedef struct kccl_channel_ops_s kccl_channel_ops_t;

/* =========================================================================
 * ─────────────────────────────────────────────────────────────────────────
 *  L2 CCL Abstraction Framework  –  8 Primitive Function Pointer Table
 *  Plugin (L1) must fill all 8 entries.
 * ─────────────────────────────────────────────────────────────────────────
 * ========================================================================= */

/**
 * Primitive 1: PUT
 *
 * Write local_buf to the remote peer's remote_buf.
 * Actively transfers data from the local device to the remote device (push).
 *
 * @param channel   Channel handle
 * @param dst_rank  Target rank
 * @param local_buf Source buffer on local device
 * @param remote_buf Destination buffer on remote device (registered)
 * @param size      Bytes to transfer
 * @param stream    Execution stream / command queue
 */
typedef kccl_result_t (*kccl_put_fn)(
    kccl_channel_t  channel,
    int             dst_rank,
    kccl_buffer_t*  local_buf,
    kccl_buffer_t*  remote_buf,
    size_t          size,
    kccl_stream_t   stream
);

/**
 * Primitive 2: GET
 *
 * Read from remote peer's remote_buf into local_buf.
 * Actively reads data from the remote device into the local device (pull).
 *
 * @param channel   Channel handle
 * @param src_rank  Source rank
 * @param local_buf Destination buffer on local device
 * @param remote_buf Source buffer on remote device (registered)
 * @param size      Bytes to transfer
 * @param stream    Execution stream / command queue
 */
typedef kccl_result_t (*kccl_get_fn)(
    kccl_channel_t  channel,
    int             src_rank,
    kccl_buffer_t*  local_buf,
    kccl_buffer_t*  remote_buf,
    size_t          size,
    kccl_stream_t   stream
);

/**
 * Primitive 3: SIGNAL
 *
 * Send a completion notification to a remote peer's semaphore
 * (a "data is ready" signal).
 *
 * @param channel   Channel handle
 * @param dst_rank  Target rank to signal
 * @param sem       Semaphore to increment on remote side
 * @param stream    Execution stream
 */
typedef kccl_result_t (*kccl_signal_fn)(
    kccl_channel_t   channel,
    int              dst_rank,
    kccl_semaphore_t sem,
    kccl_stream_t    stream
);

/**
 * Primitive 4: WAIT
 *
 * Block until the local semaphore reaches the expected value.
 *
 * @param channel   Channel handle
 * @param src_rank  Rank we expect signal from (informational)
 * @param sem       Local semaphore to poll
 * @param expected  Expected semaphore value
 * @param timeout_us Timeout in microseconds (0 = infinite)
 * @param stream    Execution stream
 */
typedef kccl_result_t (*kccl_wait_fn)(
    kccl_channel_t   channel,
    int              src_rank,
    kccl_semaphore_t sem,
    uint64_t         expected,
    uint64_t         timeout_us,
    kccl_stream_t    stream
);

/**
 * Primitive 5: READ
 *
 * Byte-offset read from a registered remote memory region.
 * Used for parameter-server style access, scratchpad access, etc.
 *
 * @param channel   Channel handle
 * @param src_rank  Source rank
 * @param local_buf Destination buffer
 * @param remote_buf Source memory region
 * @param offset    Byte offset into remote buffer
 * @param size      Bytes to read
 * @param stream    Execution stream
 */
typedef kccl_result_t (*kccl_read_fn)(
    kccl_channel_t  channel,
    int             src_rank,
    kccl_buffer_t*  local_buf,
    kccl_buffer_t*  remote_buf,
    size_t          offset,
    size_t          size,
    kccl_stream_t   stream
);

/**
 * Primitive 6: WRITE
 *
 * Byte-offset write into a registered remote memory region.
 * Used for parameter-server style access, scratchpad access, etc.
 *
 * @param channel   Channel handle
 * @param dst_rank  Destination rank
 * @param local_buf Source buffer
 * @param remote_buf Destination memory region
 * @param offset    Byte offset into remote buffer
 * @param size      Bytes to write
 * @param stream    Execution stream
 */
typedef kccl_result_t (*kccl_write_fn)(
    kccl_channel_t  channel,
    int             dst_rank,
    kccl_buffer_t*  local_buf,
    kccl_buffer_t*  remote_buf,
    size_t          offset,
    size_t          size,
    kccl_stream_t   stream
);

/**
 * Primitive 7: REDUCE
 *
 * Reduce (element-wise) local_buf into dst_buf using op.
 * For inter-device reduce: dst_rank specifies the result location.
 * For local reduce: dst_rank == comm->rank.
 *
 * @param channel   Channel handle (NULL for local reduce)
 * @param dst_rank  Rank to accumulate result (-1 = all-reduce)
 * @param dst_buf   Output buffer
 * @param src_buf   Input buffer
 * @param count     Number of elements
 * @param dtype     Data type
 * @param op        Reduction operation
 * @param stream    Execution stream
 */
typedef kccl_result_t (*kccl_reduce_fn)(
    kccl_channel_t   channel,
    int              dst_rank,
    kccl_buffer_t*   dst_buf,
    kccl_buffer_t*   src_buf,
    size_t           count,
    kccl_dtype_t     dtype,
    kccl_reduce_op_t op,
    kccl_stream_t    stream
);

/**
 * Primitive 8: BROADCAST
 *
 * Broadcast src_buf from root_rank to all other ranks.
 *
 * @param channel   Channel handle
 * @param root_rank Source rank
 * @param buf       Buffer (data on root, receive buffer on others)
 * @param count     Number of elements
 * @param dtype     Data type
 * @param stream    Execution stream
 */
typedef kccl_result_t (*kccl_broadcast_fn)(
    kccl_channel_t  channel,
    int             root_rank,
    kccl_buffer_t*  buf,
    size_t          count,
    kccl_dtype_t    dtype,
    kccl_stream_t   stream
);

/* =========================================================================
 * Plugin operation table  (L1 → L2 interface)
 *
 * Every L1 plugin MUST export a symbol named:
 *   kccl_plugin_ops_t kccl_plugin_register(void)
 *
 * The framework calls this function at plugin load time to obtain
 * the function pointers above plus lifecycle hooks.
 * ========================================================================= */

typedef struct kccl_plugin_ops_s {
    /* Metadata */
    const char*         name;           /**< e.g. "cpu", "gpu", "gpu_ib" */
    const char*         version;
    kccl_device_type_t  device_type;

    /* Lifecycle */
    kccl_result_t (*init)(kccl_config_t* cfg);
    kccl_result_t (*finalize)(void);

    /* Memory management */
    kccl_result_t (*mem_alloc)(kccl_memory_t* handle, size_t size,
                               kccl_mem_flags_t flags);
    kccl_result_t (*mem_free)(kccl_memory_t handle);
    kccl_result_t (*mem_register)(kccl_memory_t* handle, void* ptr,
                                  size_t size, kccl_mem_flags_t flags);
    kccl_result_t (*mem_deregister)(kccl_memory_t handle);

    /* Channel management */
    kccl_result_t (*channel_create)(kccl_channel_t* ch,
                                    kccl_comm_t comm,
                                    int peer_rank,
                                    kccl_transport_t transport);
    kccl_result_t (*channel_destroy)(kccl_channel_t ch);

    /* ── The 8 Primitives ── */
    kccl_put_fn       put;
    kccl_get_fn       get;
    kccl_signal_fn    signal;
    kccl_wait_fn      wait;
    kccl_read_fn      read;
    kccl_write_fn     write;
    kccl_reduce_fn    reduce;
    kccl_broadcast_fn broadcast;

    /* Device-aware memory copy (NULL = not provided; caller uses memcpy fallback)
     * For GPU: cudaMemcpy(dst, src, size, cudaMemcpyDefault)
     * For CPU: memcpy(dst, src, size) */
    kccl_result_t (*mem_copy)(void* dst, const void* src, size_t size);

    /* Synchronization */
    kccl_result_t (*stream_sync)(kccl_stream_t stream);

    /* Semaphore management */
    kccl_result_t (*sem_create)(kccl_semaphore_t* sem, kccl_comm_t comm);
    kccl_result_t (*sem_destroy)(kccl_semaphore_t sem);
    kccl_result_t (*sem_get_value)(kccl_semaphore_t sem, uint64_t* val);

    /* ── Optional: IPC memory sharing (inter-process GPU) ── NULL if unsupported */
    /* Export device ptr as 64-byte opaque handle for other processes */
    kccl_result_t (*mem_ipc_export)(void* dev_ptr, uint8_t handle[64]);
    /* Import peer handle → mapped device ptr in our address space */
    kccl_result_t (*mem_ipc_import)(const uint8_t handle[64], void** mapped_ptr);
    /* Close an IPC-opened device mapping */
    kccl_result_t (*mem_ipc_close)(void* mapped_ptr);

    /* ── Optional: IPC semaphore (POSIX shm backed, for inter-process sync) ── */
    /* Creator: allocates /dev/shm/<shm_name> and returns handle */
    kccl_result_t (*sem_create_ipc)(kccl_semaphore_t* sem,
                                     const char* shm_name,
                                     kccl_comm_t comm);
    /* Opener: maps existing shm created by sem_create_ipc */
    kccl_result_t (*sem_open_ipc)(kccl_semaphore_t* sem,
                                   const char* shm_name,
                                   kccl_comm_t comm);

    /* ── Optional: quiesce this plugin's asynchronous work ── NULL if none ──
     *
     * Block until every operation this plugin has issued on the calling thread
     * has completed, so that a *different* plugin may safely read or write the
     * buffers it touched.  Called by the framework at a plugin hand-off — where
     * one level of a hierarchical collective ends and the next, served by
     * another plugin, begins.
     *
     * stream_sync() cannot serve this purpose.  It takes a stream handle, so it
     * can only flush work the caller named, and it is wired into the ring's
     * per-step signal path — a plugin whose signal already carries ordering
     * leaves it NULL for performance and thereby loses the hand-off flush too.
     * This hook is called once per level boundary, so it may be as coarse as
     * the plugin needs, and unlike stream_sync it must also cover work the
     * plugin issued on streams the framework never sees — a GPU plugin's
     * internal op stream when the caller passed no stream of its own. */
    kccl_result_t (*device_sync)(kccl_stream_t stream);

    /* ── Optional capability: are signal()/wait() stream-ordered? ──────────
     *
     * 0 (default) means they are *host-blocking*: signal() does not return
     * until the data it advertises has actually landed, and wait() spins on
     * the CPU until the peer's counter arrives.  A collective built on them
     * must therefore flush the stream before every signal, because the
     * enqueued transfer would otherwise still be in flight.
     *
     * Non-zero means they are *enqueued* on the stream and return
     * immediately, ordering the transfer against the peer's progress on the
     * device (CUDA stream memory operations, an NPU doorbell, …).  A
     * collective must then NOT flush per step — that would reinstate exactly
     * the host round trip this exists to remove — and must instead
     * synchronise once, at the end, before returning to the caller.
     *
     * The ring AllReduce honours this.  The GPU plugin's KCCL_GPU_DEVICE_SYNC
     * is currently the only implementation and is experimental — read the
     * measurement in that comment before enabling it; the ordering contract
     * here is sound but that implementation's flag placement is not yet. */
    int stream_ordered_sync;

    /* ── Optional: adopt a stream the caller already owns ── NULL if none ──
     *
     * Wrap a native queue handle — a cudaStream_t, a SYCL queue, an NPU
     * command list — as a kccl_stream_t that can be passed to any collective.
     * Ownership stays with the caller: stream_release() frees only the
     * wrapper, never the queue.
     *
     * The framework cannot do this itself.  kccl_stream_t is opaque precisely
     * because its representation belongs to the plugin, so only the plugin can
     * build one around a foreign handle.
     *
     * Why it matters.  Without it every collective runs on a stream the plugin
     * chose, and a caller that has its own — a framework whose tensors are
     * produced and consumed on a compute stream — has to bridge the two ends
     * with host synchronisation: drain its stream before the collective so the
     * operand is real, drain the plugin's after it so the result is.  That is
     * two full host round trips per call, which at decode message sizes is the
     * same order as the collective itself.  Handing the plugin the caller's
     * own stream removes both: the operand is ordered ahead of the transfer
     * and the result ahead of whatever the caller enqueues next, by stream
     * order alone.
     *
     * A collective given an adopted stream is *not* quiesced before it
     * returns — see the note on kccl_allreduce in kccl.h.  Naming a stream is
     * the caller saying it will order against that stream itself. */
    kccl_result_t (*stream_adopt)(kccl_stream_t* out, void* native_handle);
    kccl_result_t (*stream_release)(kccl_stream_t stream);
} kccl_plugin_ops_t;

/* =========================================================================
 * Optional extensions, found by symbol rather than in the ops table
 *
 * A plugin built before an extension existed has a shorter ops table, so new
 * hooks cannot be appended to it.  A plugin that has extensions exports
 * KCCL_PLUGIN_EXT_SYMBOL from the library that holds its ops table; `size`
 * says how much of the struct it filled.
 * ========================================================================= */
typedef struct kccl_plugin_ext_s {
    size_t size;   /* sizeof(kccl_plugin_ext_t) the plugin was built with */

    /* signal_post() orders like signal() — the peer sees it only after every
     * earlier put to dst_rank has landed — but returns once it is issued.
     * The sources of those puts stay in use until flush() on the same
     * channel returns.  A host-blocking signal() empties the transport's
     * queue on every call; posting lets a collective keep several pieces on
     * the wire.  Both or neither. */
    kccl_result_t (*signal_post)(kccl_channel_t channel, int dst_rank,
                                 kccl_semaphore_t sem, kccl_stream_t stream);
    kccl_result_t (*flush)(kccl_channel_t channel, int dst_rank);

    /* v2 fields are read only when `size` covers them (KCCL_PLUGIN_EXT_HAS).
     * CAP_DEVICE_MEM: the host must not touch the buffers, so data moves only
     * through put/mem_copy/reduce, and AVG, kccl_reduce and the hierarchical
     * AllReduce return KCCL_ERR_NOT_SUPPORTED.  Requires mem_copy; mem_alloc
     * must refuse KCCL_MEM_HOST, so an older core fails kccl_comm_create. */
    uint64_t caps;   /* KCCL_PLUGIN_CAP_* */

    /* Granule in bytes of copies and reductions; 0 or 1 means none.  Offsets
     * and lengths the framework passes are multiples of it, and a collective
     * that cannot meet it returns KCCL_ERR_NOT_SUPPORTED.  A multiple of 8;
     * requires CAP_DEVICE_MEM and a non-GPU device type. */
    size_t align_bytes;

    /* Address of logical byte `off` of the buffer at `base`, local or peer;
     * NULL means base + off.  Must compose (ptr_add(ptr_add(b, x), y) ==
     * ptr_add(b, x + y)), be monotonic in `off` and be exact at multiples of
     * align_bytes.  Same requirements as align_bytes. */
    void* (*ptr_add)(kccl_comm_t comm, void* base, size_t off);

    /* Can reduce() combine `dtype` with `op`?  Returns KCCL_SUCCESS or
     * KCCL_ERR_NOT_SUPPORTED, the same on every rank; asked before any signal
     * so all ranks refuse together.  NULL means every pair.  Not consulted for
     * a GPU plugin. */
    kccl_result_t (*reduce_supported)(kccl_dtype_t dtype, kccl_reduce_op_t op);
} kccl_plugin_ext_t;

/* Buffers are device memory — see kccl_plugin_ext_t::caps. */
#define KCCL_PLUGIN_CAP_DEVICE_MEM 0x1u

/* Does a plugin's ext struct, `size` bytes long, include `field`? */
#define KCCL_PLUGIN_EXT_HAS(ext, field)                                     \
    ((ext)->size >= offsetof(kccl_plugin_ext_t, field) + sizeof((ext)->field))

typedef const kccl_plugin_ext_t* (*kccl_plugin_ext_fn)(void);
#define KCCL_PLUGIN_EXT_SYMBOL "kccl_plugin_ext"

/* =========================================================================
 * Framework queries available to plugins (L2 → L1 direction)
 *
 * These are *capability lookups*, not data-movement primitives — the eight
 * primitives above remain the complete data-path contract.
 * ========================================================================= */

/**
 * Device id that @p rank of @p comm runs on, or -1 if comm/rank is invalid.
 *
 * Plugins must use this instead of assuming rank == device id.  That identity
 * only holds for a flat communicator spanning every local accelerator; a
 * topology sub-communicator grouping global ranks {0, 2} is created with local
 * ranks {0, 1}, so local rank 1 lives on device 2.
 */
int kccl_comm_get_rank_device(kccl_comm_t comm, int rank);

/**
 * This process's rank in @p comm, or -1 if @p comm is invalid.
 *
 * signal() must credit the *sender's* slot in the receiver's semaphore, but the
 * primitive is only handed the destination.  Plugins therefore record their own
 * rank on the channel at creation time and index with it.
 */
int kccl_comm_get_rank(kccl_comm_t comm);

/* =========================================================================
 * Plugin entry-point symbol that every shared-library plugin must export
 * ========================================================================= */
typedef kccl_plugin_ops_t* (*kccl_plugin_register_fn)(void);
#define KCCL_PLUGIN_ENTRY_SYMBOL "kccl_plugin_register"

#ifdef __cplusplus
}
#endif
