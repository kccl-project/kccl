/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_plugin_gpu.cpp — GPU Plugin (L1), CUDA implementation
 *
 * ── Transport mapping ──────────────────────────────────────────────────────
 *  intra-node NVLink       →  P2P DMA (cudaMemcpyPeerAsync) + cudaEvent cross-device sync
 *  intra-node PCIe P2P     →  cudaMemcpyPeerAsync (Copy Engine, L2 invalidation)
 *  GPU compute             →  CUDA kernels (reduce, broadcast)
 *  signal / wait           →  CPU atomic counters + cudaStreamWaitEvent (GPU ordering),
 *                             or CUDA stream memory operations (device-ordered mode)
 *
 * ── Design principles ──────────────────────────────────────────────────────
 *  - The KCCL GPU plugin depends on CUDA only.
 *  - Inter-node transfers are not this plugin's responsibility (IB plugin / MPI layer).
 *  - channel = NULL is allowed: single-GPU self-loopback operation.
 *
 * ── Build ──────────────────────────────────────────────────────────────────
 *  cmake -DKCCL_BUILD_GPU_PLUGIN=ON (CUDA is detected automatically)
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <mutex>
#include <vector>
#include <time.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#ifdef KCCL_HAVE_CUDA
#  include <cuda_runtime.h>
#  include <cuda.h>
#  include <cuda_fp16.h>     /* __half            (FP16, KCCL_DTYPE_FLOAT16)  */
#  include <cuda_bf16.h>     /* __nv_bfloat16     (BF16, KCCL_DTYPE_BFLOAT16) */
#  define CUDA_CHECK(expr)                                                    \
     do {                                                                     \
         cudaError_t _e = (expr);                                             \
         if (_e != cudaSuccess) {                                             \
             fprintf(stderr, "[KCCL:gpu] CUDA %s at %s:%d\n",               \
                     cudaGetErrorString(_e), __FILE__, __LINE__);            \
             return KCCL_ERR_INTERNAL;                                       \
         }                                                                    \
     } while (0)
#  define CUDA_CHECK_V(expr)                                                  \
     do {                                                                     \
         cudaError_t _e = (expr);                                             \
         if (_e != cudaSuccess) {                                             \
             fprintf(stderr, "[KCCL:gpu] CUDA %s at %s:%d\n",               \
                     cudaGetErrorString(_e), __FILE__, __LINE__);            \
         }                                                                    \
     } while (0)
#else
#  define CUDA_CHECK(expr)   (void)(expr)
#  define CUDA_CHECK_V(expr) (void)(expr)
#endif

extern "C" {
#  include "kccl/kccl_primitives.h"
#  include "kccl/kccl_types.h"
}

/* =========================================================================
 * CUDA reduce kernels
 * =========================================================================
 *
 * NVLink L2 coherency: on RTX A5000 workstation NVLink, cudaMemcpyPeerAsync
 * writes data to the receiver's DRAM but bypasses L2 for large (>1 MB)
 * transfers.  The receiver's L2 may cache stale values from a prior iteration.
 * On Ampere (SM 8.6), PTX ld.global.cv maps to ld.global.cg (L1-bypass only),
 * so device-code cannot invalidate L2 lines for incoming NVLink DMA writes.
 *
 * Fix: insert a cudaMemcpyAsync D2D (same device, same stream) before each
 * reduce kernel call (in launch_reduce via ensure_staging).  The Copy Engine
 * reads src from DRAM directly — bypassing stale L2 — then writes staging
 * via write-allocate, populating staging L2 with the correct values.  The
 * reduce kernel reads staging from L2 and sees the correct DMA-written data.
 *
 * Ordering: gpu_wait enqueues cudaStreamWaitEvent on the NULL stream, then
 * launch_reduce enqueues D2D copy then kernel on the same stream.  The GPU
 * executes: [DMA event] → D2D copy → reduce kernel. */

#ifdef KCCL_HAVE_CUDA

template<typename T>
__global__ void reduce_sum_kernel(T* __restrict__ dst,
                                   const T* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

template<typename T>
__global__ void reduce_prod_kernel(T* __restrict__ dst,
                                    const T* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= src[i];
}

template<typename T>
__global__ void reduce_max_kernel(T* __restrict__ dst,
                                   const T* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = max(dst[i], src[i]);
}

template<typename T>
__global__ void reduce_min_kernel(T* __restrict__ dst,
                                   const T* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = min(dst[i], src[i]);
}

/* The max()/min() templates do not work for __half / __nv_bfloat16, so the
 * __hmax/__hmin intrinsics from cuda_fp16.h / cuda_bf16.h are used directly. */
__global__ void reduce_max_fp16_kernel(__half* __restrict__ dst,
                                        const __half* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __hmax(dst[i], src[i]);
}
__global__ void reduce_min_fp16_kernel(__half* __restrict__ dst,
                                        const __half* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __hmin(dst[i], src[i]);
}
__global__ void reduce_max_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                        const __nv_bfloat16* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __hmax(dst[i], src[i]);
}
__global__ void reduce_min_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                        const __nv_bfloat16* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __hmin(dst[i], src[i]);
}

/* Per-thread staging buffer for NVLink L2 coherency.
 *
 * Root cause: cudaMemcpyPeerAsync (NVLink DMA PUSH) writes to receiver DRAM
 * but bypasses receiver L2 for large transfers on RTX A5000 workstation NVLink.
 * The receiver's L2 retains stale data from the previous reduce kernel
 * iteration.  On Ampere (SM 8.6) there is no PTX instruction to invalidate L2
 * cache lines from device code (ld.global.cv = ld.global.cg = L1-bypass only).
 *
 * Fix: before each reduce kernel, copy src → staging via cudaMemcpyAsync D2D
 * (same device, same stream).  The CUDA Copy Engine reads src from DRAM
 * directly (bypassing stale L2), then writes staging via write-allocate
 * (populating staging L2 with the correct DMA-written values).  The reduce
 * kernel then reads staging from L2 and sees correct data.
 *
 * This is ordered by the stream: cudaStreamWaitEvent (gpu_wait) → D2D copy →
 * reduce kernel.  No extra CPU synchronization is needed. */
static thread_local void*  tl_staging     = nullptr;
static thread_local size_t tl_staging_cap = 0;
static thread_local int    tl_staging_dev = -1;

static void* ensure_staging(size_t nbytes) {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    if (tl_staging_dev != dev) {
        if (tl_staging) { cudaFree(tl_staging); tl_staging = nullptr; tl_staging_cap = 0; }
        tl_staging_dev = dev;
    }
    if (tl_staging_cap < nbytes) {
        if (tl_staging) { cudaFree(tl_staging); tl_staging = nullptr; }
        if (cudaMalloc(&tl_staging, nbytes) == cudaSuccess)
            tl_staging_cap = nbytes;
    }
    return tl_staging;
}

static kccl_result_t launch_reduce(void* dst, const void* src,
                                    size_t count, kccl_dtype_t dtype,
                                    kccl_reduce_op_t op,
                                    cudaStream_t stream) {
    const int THREADS = 256;
    const int BLOCKS  = (int)((count + THREADS - 1) / THREADS);

#define DISPATCH(T, KERN)                                              \
    KERN<T><<<BLOCKS, THREADS, 0, stream>>>(                          \
        (T*)dst, (const T*)src, count); break

    switch (op) {
    case KCCL_REDUCE_SUM:
        switch (dtype) {
        case KCCL_DTYPE_FLOAT16:  DISPATCH(__half,          reduce_sum_kernel);
        case KCCL_DTYPE_BFLOAT16: DISPATCH(__nv_bfloat16,   reduce_sum_kernel);
        case KCCL_DTYPE_FLOAT32:  DISPATCH(float,            reduce_sum_kernel);
        case KCCL_DTYPE_FLOAT64:  DISPATCH(double,           reduce_sum_kernel);
        case KCCL_DTYPE_INT32:    DISPATCH(int,              reduce_sum_kernel);
        case KCCL_DTYPE_INT64:    DISPATCH(long long,        reduce_sum_kernel);
        default: return KCCL_ERR_NOT_SUPPORTED;
        } break;
    case KCCL_REDUCE_PROD:
        switch (dtype) {
        case KCCL_DTYPE_FLOAT16:  DISPATCH(__half,          reduce_prod_kernel);
        case KCCL_DTYPE_BFLOAT16: DISPATCH(__nv_bfloat16,   reduce_prod_kernel);
        case KCCL_DTYPE_FLOAT32:  DISPATCH(float,            reduce_prod_kernel);
        case KCCL_DTYPE_FLOAT64:  DISPATCH(double,           reduce_prod_kernel);
        case KCCL_DTYPE_INT32:    DISPATCH(int,              reduce_prod_kernel);
        default: return KCCL_ERR_NOT_SUPPORTED;
        } break;
    case KCCL_REDUCE_MAX:
        switch (dtype) {
        case KCCL_DTYPE_FLOAT16:  reduce_max_fp16_kernel<<<BLOCKS,THREADS,0,stream>>>(
                                      (__half*)dst, (const __half*)src, count); break;
        case KCCL_DTYPE_BFLOAT16: reduce_max_bf16_kernel<<<BLOCKS,THREADS,0,stream>>>(
                                      (__nv_bfloat16*)dst, (const __nv_bfloat16*)src, count); break;
        case KCCL_DTYPE_FLOAT32:  DISPATCH(float,  reduce_max_kernel);
        case KCCL_DTYPE_FLOAT64:  DISPATCH(double, reduce_max_kernel);
        case KCCL_DTYPE_INT32:    DISPATCH(int,    reduce_max_kernel);
        default: return KCCL_ERR_NOT_SUPPORTED;
        } break;
    case KCCL_REDUCE_MIN:
        switch (dtype) {
        case KCCL_DTYPE_FLOAT16:  reduce_min_fp16_kernel<<<BLOCKS,THREADS,0,stream>>>(
                                      (__half*)dst, (const __half*)src, count); break;
        case KCCL_DTYPE_BFLOAT16: reduce_min_bf16_kernel<<<BLOCKS,THREADS,0,stream>>>(
                                      (__nv_bfloat16*)dst, (const __nv_bfloat16*)src, count); break;
        case KCCL_DTYPE_FLOAT32:  DISPATCH(float,  reduce_min_kernel);
        case KCCL_DTYPE_FLOAT64:  DISPATCH(double, reduce_min_kernel);
        case KCCL_DTYPE_INT32:    DISPATCH(int,    reduce_min_kernel);
        default: return KCCL_ERR_NOT_SUPPORTED;
        } break;
    default:
        return KCCL_ERR_NOT_SUPPORTED;
    }
#undef DISPATCH

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[KCCL:gpu] kernel launch error: %s\n",
                cudaGetErrorString(err));
        return KCCL_ERR_INTERNAL;
    }
    return KCCL_SUCCESS;
}
#endif /* KCCL_HAVE_CUDA */

/* =========================================================================
 * Internal structures
 * ========================================================================= */

struct gpu_memory_t {
    void*   ptr           = nullptr;
    size_t  size          = 0;
    bool    is_device     = false;
    bool    is_registered = false;
#ifdef KCCL_HAVE_CUDA
    cudaIpcMemHandle_t ipc_handle;
    bool               ipc_exported = false;
#endif
};

/* Channel: peer device information + P2P state */
struct gpu_channel_t {
    int  peer_rank    = -1;
    int  local_rank   = 0;    /* our rank — signal() credits our slot in the peer's sem */
    int  peer_dev     = -1;   /* CUDA device id that peer_rank runs on */
    bool is_intranode = true;
    bool p2p_enabled  = false;
    bool nvlink       = false; /* true: NVLink SM P2P, false: PCIe P2P */
    /* Device-ordered signal writes an absolute value rather than incrementing:
     * only this channel ever writes the peer's slot for our rank, so a plain
     * monotonic counter kept here is race-free and needs no atomic. */
    uint64_t signal_count = 0;
#ifdef KCCL_HAVE_CUDA
    cudaStream_t channel_stream  = nullptr; /* non-blocking stream for async P2P DMA */
    cudaEvent_t  put_event       = nullptr; /* recorded after each DMA PUT */
    cudaEvent_t  src_ready       = nullptr; /* recorded on the op stream before a PUT so
                                             * channel_stream waits for the reduce kernel
                                             * that produced this chunk */
    cudaEvent_t  sync_ready      = nullptr; /* device-ordered signal(): op-stream work
                                             * the credit must not overtake */
    cudaEvent_t  join_event      = nullptr; /* async completion: this channel's DMA
                                             * folded into the caller's stream */
#endif
};

#ifdef KCCL_HAVE_CUDA
/* Every live channel this plugin created.
 *
 * gpu_device_sync() gets only a stream, but the async-completion path has to
 * fold *every* channel stream into the caller's — those streams are the ones
 * the framework never sees, and a PUT still reading sendbuf when the collective
 * returns is exactly what the host quiesce otherwise hides.  Kept plugin-local
 * so this needs no new entry in kccl_plugin_ops_t (adding one would change the
 * struct every already-built plugin .so was compiled against). */
static std::mutex                    g_live_ch_mu;
static std::vector<gpu_channel_t*>   g_live_ch;
#endif

/* Semaphore: CPU atomic counters (intra-process) or POSIX shm atomics (inter-process IPC) */
/* One counter per source rank — a single counter cannot tell two peers apart,
 * and within one collective a rank is signalled by several (ring pre-barrier
 * uses XOR peers, ring steps use the neighbour). */
#define GPU_SEM_MAX_RANKS 64
#define GPU_SEM_BYTES     (GPU_SEM_MAX_RANKS * sizeof(std::atomic<uint64_t>))

#ifdef KCCL_HAVE_CUDA
/* Layout of the POSIX shm segment backing an IPC semaphore.
 *
 * The counters come first and at offset 0, so every mapping that predates the
 * device-resident flags (below) still sees exactly the array it saw before.
 * The tail carries the CUDA IPC handle for the VRAM counter region, which is
 * how the device-resident flags avoid needing a second bootstrap channel: the
 * segment is already named, exchanged and opened by the framework, so the
 * handle rides along. */
struct gpu_sem_shm_t {
    std::atomic<uint64_t> count[GPU_SEM_MAX_RANKS];
    cudaIpcMemHandle_t    vram_handle;
    std::atomic<uint32_t> vram_ready;      /* 0 until vram_handle is valid */
};
#define GPU_SEM_SHM_BYTES (sizeof(gpu_sem_shm_t))
#else
#define GPU_SEM_SHM_BYTES GPU_SEM_BYTES
#endif

struct gpu_semaphore_t {
    std::atomic<uint64_t>*  value_ptr      = nullptr;  /* → count[GPU_SEM_MAX_RANKS] */
    bool                    is_shm         = false;
#ifdef KCCL_HAVE_CUDA
    /* Sender writes this before fetch_add(release); receiver reads after load(acquire).
     * The release-acquire pair guarantees visibility without a separate atomic. */
    cudaEvent_t             last_put_event  = nullptr;
    /* Device-ordered mode (KCCL_GPU_DEVICE_SYNC=1): the same counters, reached
     * from the device.  The backing pages are page-locked and mapped, so
     * cuStreamWriteValue64 / cuStreamWaitValue64 can drive them from a stream
     * instead of from the host.  dev_ptr is the device-side alias of
     * value_ptr; registered records whether we own the cudaHostRegister. */
    CUdeviceptr             dev_ptr        = 0;
    bool                    dev_ops        = false;
    bool                    registered     = false;
    /* Device-resident flags.  The counters above are host pages; a device
     * alias of them makes every poke and poll cross PCIe, which is what makes
     * the host-mapped device-ordered path slower than the host path.  These
     * live in VRAM instead and are reached peer-to-peer, so a signal is a P2P
     * store and a wait is a local VRAM poll.  When vram_ptr is set it
     * supersedes dev_ptr; the host counters stay allocated but unused, so any
     * fallback path and gpu_sem_get_value keep working unchanged. */
    CUdeviceptr             vram_ptr       = 0;
    void*                   vram_base      = nullptr;  /* for free/close */
    bool                    vram_owner     = false;    /* true → cudaFree, false → IpcClose */
#endif
    int                     shm_fd     = -1;
    char                    shm_name[128] = {};
    void*                   shm_base   = nullptr;
    std::atomic<uint64_t>   _heap_value[GPU_SEM_MAX_RANKS];  /* used when is_shm=false */
};

struct gpu_stream_t {
#ifdef KCCL_HAVE_CUDA
    cudaStream_t stream = nullptr;
    bool         owned  = false;
    /* Set by gpu_stream_adopt().  Needed because the legacy default stream is
     * the null handle: without this flag an adopted stream 0 is
     * indistinguishable from "caller named no stream", and get_stream() would
     * silently substitute the plugin's own op stream — defeating the adoption
     * at the one place it matters most, since a framework that never opens a
     * stream context is exactly the caller running on stream 0. */
    bool         adopted = false;
#endif
};

/* ── Plugin state ───────────────────────────────────────────────────────── */
struct GpuPluginState {
    int        device_id   = 0;
    std::mutex mtx;
};

static GpuPluginState g_gpu;

#ifdef KCCL_HAVE_CUDA
/* ── Device-ordered synchronisation (KCCL_GPU_DEVICE_SYNC=1) ───────────────
 *
 * EXPERIMENTAL AND OFF BY DEFAULT.  With the flags in host-mapped memory this
 * path is *slower* than the host path it is meant to replace — see the
 * measurement below before enabling it.  Default (0) keeps the host-blocking
 * signal/wait.
 *
 * The problem it targets.  Host-blocking signal/wait puts a floor under every
 * collective that no amount of link bandwidth removes: gpu_signal() waits on
 * the host for its own DMA to retire before it may credit the peer, and
 * gpu_wait() spins on the host until that credit appears — two host/device
 * round trips per ring step.  Measured on an A5000 pair that floor is ~26 us
 * against NCCL's ~10 us, and it is *flat*: the same at 8 KB as at 1 MB.  LLM
 * decode cannot afford it, reducing only 8-256 KB per layer, 64x per token.
 *
 * The approach.  CUDA stream memory operations put both halves on the stream
 * instead of the host: signal enqueues cuStreamWriteValue64 behind the DMA on
 * the channel stream, wait enqueues cuStreamWaitValue64 ahead of the reduce on
 * the op stream.  Stream memops are also capture-safe, so this is the only
 * route to putting a KCCL collective inside a CUDA graph.
 *
 * Why the host-mapped placement does not pay off (A5000 pair, TP=2 shapes):
 *
 *     8 KB    host 26.9 us   device-ordered 48.0 us
 *     256 KB  host 34.2 us   device-ordered 51.9 us
 *     64 MB   host 1694 us   device-ordered 1708 us
 *
 * Two reasons:
 *
 *   1. The counters live in the pages the existing bootstrap already shares —
 *      heap for threads, POSIX shm for processes — which are *host* memory.
 *      Page-locking and mapping them lets the device reach the same words, but
 *      every poke and every poll then crosses PCIe.  Device-side flags belong
 *      in VRAM, reached peer-to-peer over NVLink, which is what NCCL does and
 *      what the device-resident flags below (KCCL_GPU_VRAM_FLAGS) provide.
 *   2. At N=2 the ring has only ~3 signal/wait pairs, so there is little
 *      per-step host cost to recover, while the extra event record +
 *      cudaStreamWaitEvent per signal and the end-of-collective quiesce are
 *      paid unconditionally.  The larger N is, the better this trades.
 *
 * The ordering work (the stream_ordered_sync contract, the pre-barrier
 * fold-in, the single end-of-collective quiesce) is correct — verified
 * numerically exact at every shape; the flag placement is what decides the
 * performance. */
static int  g_dev_sync_mode = -1;   /* -1 = not yet probed */

static bool dev_sync_supported(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int ok64 = 0;
    /* 64-bit stream memops are a device attribute; on anything that lacks
     * them we must stay on the host path. */
    if (cuDeviceGetAttribute(&ok64,
            CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS,
            (CUdevice)dev) != CUDA_SUCCESS)
        return false;
    return ok64 != 0;
}

static bool dev_sync_enabled(void) {
    if (g_dev_sync_mode < 0) {
        const char* e = getenv("KCCL_GPU_DEVICE_SYNC");
        int want = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
        if (want && !dev_sync_supported()) {
            fprintf(stderr, "[KCCL:gpu] KCCL_GPU_DEVICE_SYNC=1 but this device "
                            "lacks 64-bit stream memory operations — staying on "
                            "the host-synchronised path\n");
            want = 0;
        }
        g_dev_sync_mode = want;
        if (want)
            fprintf(stderr, "[KCCL:gpu] device-ordered signal/wait enabled "
                            "(stream memory operations)\n");
    }
    return g_dev_sync_mode == 1;
}

/* Page-lock the counter pages and take their device alias, so the same words
 * the host path uses can be driven from a stream.  Failure is not fatal: the
 * semaphore simply stays host-only and that peer keeps the old path. */
static void sem_enable_dev_ops(gpu_semaphore_t* s) {
    if (!s || s->dev_ops || !dev_sync_enabled()) return;

    void* base = s->is_shm ? s->shm_base : (void*)s->_heap_value;
    if (!base) return;

    cudaError_t e = cudaHostRegister(base, GPU_SEM_BYTES,
                                     cudaHostRegisterMapped |
                                     cudaHostRegisterPortable);
    if (e == cudaSuccess) {
        s->registered = true;
    } else if (e != cudaErrorHostMemoryAlreadyRegistered) {
        fprintf(stderr, "[KCCL:gpu] cudaHostRegister(semaphore) failed: %s — "
                        "falling back to host sync for this peer\n",
                cudaGetErrorString(e));
        cudaGetLastError();
        return;
    }

    void* dptr = nullptr;
    if (cudaHostGetDevicePointer(&dptr, base, 0) != cudaSuccess || !dptr) {
        fprintf(stderr, "[KCCL:gpu] cudaHostGetDevicePointer(semaphore) failed "
                        "— falling back to host sync for this peer\n");
        cudaGetLastError();
        if (s->registered) { cudaHostUnregister(base); s->registered = false; }
        return;
    }
    s->dev_ptr = (CUdeviceptr)dptr;
    s->dev_ops = true;

    static std::atomic<int> announced{0};
    if (announced.fetch_add(1) == 0)
        fprintf(stderr, "[KCCL:gpu] synchronisation flags in pinned host memory "
                        "(device alias; every poke and poll crosses PCIe)\n");
}

/* ── Device-resident flags ─────────────────────────────────────────────────
 *
 * sem_enable_dev_ops() above gives the device a *view* of host counters.  That
 * is enough to make signal/wait stream-ordered but not enough to make them
 * cheap: the flag words stay in host memory, so the write half of a signal
 * and every poll of a wait traverse PCIe.  Measured at N=4 / 8 KB, that path
 * costs 46.5 us against the host path's 31.3 us — the ordering is right and
 * the placement is wrong.
 *
 * These functions put the counters where NCCL puts them: in VRAM, reached from
 * a peer over the P2P link.  A signal becomes a device-side store into the
 * peer's memory; a wait becomes a poll of memory local to the polling GPU.
 * Neither touches the host or the PCIe root complex.
 *
 * Enabled only when device-ordered sync is on.  KCCL_GPU_VRAM_FLAGS=0 forces
 * the old host-mapped placement so the two can be compared in one build. */
static bool vram_flags_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char* e = getenv("KCCL_GPU_VRAM_FLAGS");
        mode = (e && *e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return mode == 1 && dev_sync_enabled();
}

/* Allocate this rank's counter array in VRAM and, for the IPC case, publish its
 * handle through the shm segment the framework already exchanges. */
static void sem_alloc_vram(gpu_semaphore_t* s, gpu_sem_shm_t* shm) {
    if (!s || !vram_flags_enabled()) return;

    void* p = nullptr;
    if (cudaMalloc(&p, GPU_SEM_BYTES) != cudaSuccess || !p) {
        cudaGetLastError();
        fprintf(stderr, "[KCCL:gpu] cudaMalloc(device flags) failed — keeping "
                        "host-mapped counters\n");
        return;
    }
    if (cudaMemset(p, 0, GPU_SEM_BYTES) != cudaSuccess) {
        cudaGetLastError(); cudaFree(p);
        return;
    }
    /* The peer's stores must be visible to our polls without a kernel launch in
     * between, so make sure the zeroing has actually retired before anyone can
     * observe the handle. */
    if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); }

    if (shm) {
        cudaIpcMemHandle_t h;
        if (cudaIpcGetMemHandle(&h, p) != cudaSuccess) {
            cudaGetLastError(); cudaFree(p);
            fprintf(stderr, "[KCCL:gpu] cudaIpcGetMemHandle(device flags) failed "
                            "— keeping host-mapped counters\n");
            return;
        }
        memcpy(&shm->vram_handle, &h, sizeof(h));
        shm->vram_ready.store(1, std::memory_order_release);
    }

    s->vram_base  = p;
    s->vram_ptr   = (CUdeviceptr)p;
    s->vram_owner = true;

    /* Say where the flags ended up.  Without this an A/B between placements can
     * silently compare a configuration against itself. */
    static std::atomic<int> announced{0};
    if (announced.fetch_add(1) == 0) {
        int dev = -1; cudaGetDevice(&dev);
        fprintf(stderr, "[KCCL:gpu] synchronisation flags in VRAM "
                        "(device %d, %zu B)%s\n",
                dev, (size_t)GPU_SEM_BYTES, shm ? ", IPC handle published" : "");
    }
}

/* Map a peer's VRAM counter array through the handle it published.
 *
 * Returns false only when the peer advertised device-resident flags and we
 * failed to map them.  That case must not fall back quietly: signal writes the
 * peer's counters and wait polls our own, so a rank polling VRAM while its peer
 * credits the host words would hang with no diagnostic.  Better to fail the
 * bootstrap and say why. */
static bool sem_open_vram(gpu_semaphore_t* s, gpu_sem_shm_t* shm) {
    if (!s || !shm || !vram_flags_enabled()) return true;

    /* The creator writes the handle before the framework exchanges segment
     * names, so this is normally already set.  Spin briefly rather than assume
     * it — a peer that is merely slow to start must not silently demote the
     * whole job to the host-mapped path. */
    for (int spin = 0; spin < 100000; spin++) {
        if (shm->vram_ready.load(std::memory_order_acquire)) break;
        sched_yield();
    }
    if (!shm->vram_ready.load(std::memory_order_acquire)) {
        /* The peer never got VRAM either, so both ends stay on the host words
         * and the placement is still consistent. */
        return true;
    }

    void* p = nullptr;
    cudaIpcMemHandle_t h;
    memcpy(&h, &shm->vram_handle, sizeof(h));
    cudaError_t e = cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess);
    if (e != cudaSuccess || !p) {
        cudaGetLastError();
        fprintf(stderr, "[KCCL:gpu] cudaIpcOpenMemHandle(device flags) failed: "
                        "%s — the peer credits VRAM this rank cannot reach.  "
                        "Set KCCL_GPU_VRAM_FLAGS=0 on every rank to use the "
                        "host-mapped counters instead.\n",
                cudaGetErrorString(e));
        return false;
    }
    s->vram_base  = p;
    s->vram_ptr   = (CUdeviceptr)p;
    s->vram_owner = false;
    return true;
}
#endif /* KCCL_HAVE_CUDA */

/* =========================================================================
 * Lifecycle
 * ========================================================================= */

/* Defined at the bottom of the file; gpu_init() publishes the
 * stream_ordered_sync capability on it once a device is current. */
extern kccl_plugin_ops_t gpu_plugin_ops;

static kccl_result_t gpu_init(kccl_config_t* cfg) {
    /* Use thread-local flag: each rank thread initializes its own CUDA context. */
    static thread_local bool tl_initialized = false;
    if (tl_initialized) return KCCL_SUCCESS;

    int device_id = cfg->device_id;

#ifdef KCCL_HAVE_CUDA
    CUDA_CHECK(cudaSetDevice(device_id));
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    fprintf(stderr, "[KCCL:gpu] initialized device %d: %s\n",
            device_id, prop.name);

    /* Publish the capability now that a device is current — the probe needs
     * one, and the framework only reads this before the first collective.
     * Doing it in kccl_plugin_register() would force a CUDA context on
     * device 0 in every process just to answer the question. */
    gpu_plugin_ops.stream_ordered_sync = dev_sync_enabled() ? 1 : 0;
#endif

    tl_initialized = true;
    return KCCL_SUCCESS;
}

static kccl_result_t gpu_finalize(void) {
    return KCCL_SUCCESS;
}

#ifdef KCCL_HAVE_CUDA
static cudaStream_t default_op_stream(void);   /* fwd decl — defined with the primitives */
#endif

static kccl_result_t gpu_mem_copy(void* dst, const void* src, size_t size) {
#ifdef KCCL_HAVE_CUDA
    /* Must run on the same stream as the collective's kernels, not on the legacy
     * null stream.  The per-thread op stream is created non-blocking, so the null
     * stream does *not* implicitly wait for it — a plain cudaMemcpy here would be
     * free to run before the reduce kernel that produced `src` had finished.
     * Enqueue on the op stream and then sync, keeping the call synchronous to the
     * caller while preserving program order within the stream. */
    cudaStream_t s = default_op_stream();
    CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyDefault, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
#else
    memcpy(dst, src, size);
#endif
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Memory management
 * ========================================================================= */

static kccl_result_t gpu_mem_alloc(kccl_memory_t* handle_out,
                                    size_t size,
                                    kccl_mem_flags_t flags) {
    auto* m = new gpu_memory_t();
    m->size      = size;
    m->is_device = (flags & KCCL_MEM_DEVICE) != 0;

#ifdef KCCL_HAVE_CUDA
    if (m->is_device) {
        if (cudaMalloc(&m->ptr, size) != cudaSuccess) {
            delete m; return KCCL_ERR_OUT_OF_MEMORY;
        }
        cudaMemset(m->ptr, 0, size);
        if (flags & KCCL_MEM_PEER_READABLE) {
            if (cudaIpcGetMemHandle(&m->ipc_handle, m->ptr) == cudaSuccess)
                m->ipc_exported = true;
        }
    } else {
        if (cudaMallocHost(&m->ptr, size) != cudaSuccess) {
            delete m; return KCCL_ERR_OUT_OF_MEMORY;
        }
        memset(m->ptr, 0, size);
    }
#else
    m->ptr = calloc(1, size);
    if (!m->ptr) { delete m; return KCCL_ERR_OUT_OF_MEMORY; }
#endif

    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t gpu_mem_free(kccl_memory_t handle) {
    auto* m = (gpu_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
    if (!m->is_registered && m->ptr) {
#ifdef KCCL_HAVE_CUDA
        if (m->is_device) cudaFree(m->ptr);
        else              cudaFreeHost(m->ptr);
#else
        free(m->ptr);
#endif
    }
    delete m;
    return KCCL_SUCCESS;
}

static kccl_result_t gpu_mem_register(kccl_memory_t* handle_out,
                                       void* ptr, size_t size,
                                       kccl_mem_flags_t flags) {
    (void)flags;
    auto* m = new gpu_memory_t();
    m->ptr           = ptr;
    m->size          = size;
    m->is_registered = true;
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t gpu_mem_deregister(kccl_memory_t handle) {
    delete (gpu_memory_t*)handle;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Channel management
 *
 * intra-node: the peer device comes from the communicator's rank→device map
 *             (multiple GPUs within one node).  NVLink/PCIe P2P is enabled
 *             with cudaDeviceEnablePeerAccess.
 * inter-node: this plugin does not support inter-node transfers; those are
 *             handled by the IB plugin or an MPI layer.
 * ========================================================================= */

static kccl_result_t gpu_channel_create(kccl_channel_t*  ch_out,
                                          kccl_comm_t      comm_h,
                                          int              peer_rank,
                                          kccl_transport_t transport) {
    auto* ch = new gpu_channel_t();
    ch->peer_rank    = peer_rank;
    /* -1 when the channel was created without a communicator (direct
     * primitive use): signal() then credits slot 0 and wait() sums every
     * slot, i.e. the semaphore degrades to one shared counter. */
    ch->local_rank   = kccl_comm_get_rank(comm_h);
    if (ch->local_rank >= GPU_SEM_MAX_RANKS) ch->local_rank = 0;
    /* Ask the communicator which device this peer runs on.  Assuming
     * rank == device id is only valid for a flat communicator over every local
     * accelerator; a topology sub-communicator grouping global ranks {0,2} has
     * local ranks {0,1} with local rank 1 on device 2. */
    ch->peer_dev     = kccl_comm_get_rank_device(comm_h, peer_rank);
    if (ch->peer_dev < 0) ch->peer_dev = peer_rank;   /* pre-map fallback */
    ch->is_intranode = (transport != KCCL_TRANSPORT_INTER_NODE);

#ifdef KCCL_HAVE_CUDA
    if (ch->is_intranode && peer_rank >= 0) {
        int src_dev = -1;
        cudaGetDevice(&src_dev);
        if (src_dev != ch->peer_dev) {
            int can_access = 0;
            cudaDeviceCanAccessPeer(&can_access, src_dev, ch->peer_dev);
            if (can_access) {
                cudaError_t e = cudaDeviceEnablePeerAccess(ch->peer_dev, 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) {
                    /* Already enabled by another thread/caller: clear the
                     * non-fatal error so it doesn't poison later cudaGetLastError()
                     * calls (e.g. the post-kernel check in launch_reduce). */
                    cudaGetLastError();
                    e = cudaSuccess;
                }
                if (e == cudaSuccess) {
                    ch->p2p_enabled = true;
                    /* Distinguish NVLink (native atomic) from PCIe P2P.
                     * cudaDevP2PAttrNativeAtomicSupported returns 1 for NVLink. */
                    int native_atomic = 0;
                    cudaDeviceGetP2PAttribute(&native_atomic,
                                             cudaDevP2PAttrNativeAtomicSupported,
                                             src_dev, ch->peer_dev);
                    ch->nvlink = (native_atomic == 1);

                    /* Per-channel stream + event for EVERY P2P channel, not just
                     * NVLink ones.
                     *
                     * On a topology whose cross-clique links are PCIe P2P (SYS) —
                     * e.g. RTX A5000 ×4 with NVLink only on {0,1} and {2,3} —
                     * a PCIe channel without its own stream would leave
                     * channel_stream == nullptr, and gpu_signal() would fall
                     * through to cudaDeviceSynchronize().  That is a full-device
                     * barrier executed on every ring step by every channel
                     * thread, which serialises all other channels on the same
                     * GPU and collapses multi-channel throughput.
                     *
                     * A non-blocking per-channel stream keeps synchronisation scoped
                     * to the one channel and lets independent channels overlap. */
                    cudaStreamCreateWithFlags(&ch->channel_stream,
                                             cudaStreamNonBlocking);
                    /* Pre-initialize put_event to an already-completed state.
                     * The pre-barrier RING_SYNC signals without a preceding PUT;
                     * receiver calls cudaStreamWaitEvent on this event — it must
                     * be valid and done so the wait is a harmless no-op. */
                    cudaEventCreateWithFlags(&ch->put_event,
                                            cudaEventDisableTiming);
                    cudaEventRecord(ch->put_event, 0); /* record on default stream */
                    cudaEventSynchronize(ch->put_event); /* mark done immediately */
                    cudaEventCreateWithFlags(&ch->src_ready,
                                            cudaEventDisableTiming);
                    /* Device-ordered signal(): folds op-stream progress into
                     * the channel stream before publishing the credit. */
                    cudaEventCreateWithFlags(&ch->sync_ready,
                                            cudaEventDisableTiming);
                    /* Async completion: folds this channel's DMA back into the
                     * caller's stream.  Its own event, because sync_ready is
                     * recorded on the op stream and this one on the channel
                     * stream — sharing would have each overwrite the other. */
                    cudaEventCreateWithFlags(&ch->join_event,
                                            cudaEventDisableTiming);
                    {
                        std::lock_guard<std::mutex> lk(g_live_ch_mu);
                        g_live_ch.push_back(ch);
                    }
                }
            }
        }
    }
#endif

    if (ch->is_intranode && peer_rank >= 0) {
        const char* p2p_tag = ch->nvlink ? "(NVLink P2P)"
                            : ch->p2p_enabled ? "(PCIe P2P)"
                            : "(P2P unavailable)";
        fprintf(stderr, "[KCCL:gpu] channel %d→%d %s\n",
#ifdef KCCL_HAVE_CUDA
                ({int d=-1; cudaGetDevice(&d); d;}),
#else
                -1,
#endif
                ch->peer_dev, p2p_tag);
    }

    *ch_out = (kccl_channel_t)ch;
    return KCCL_SUCCESS;
}

static kccl_result_t gpu_channel_destroy(kccl_channel_t ch) {
    auto* c = (gpu_channel_t*)ch;
#ifdef KCCL_HAVE_CUDA
    if (c) {
        std::lock_guard<std::mutex> lk(g_live_ch_mu);
        for (size_t i = 0; i < g_live_ch.size(); ++i) {
            if (g_live_ch[i] == c) {
                g_live_ch[i] = g_live_ch.back();
                g_live_ch.pop_back();
                break;
            }
        }
    }
    if (c && c->put_event)      cudaEventDestroy(c->put_event);
    if (c && c->src_ready)      cudaEventDestroy(c->src_ready);
    if (c && c->sync_ready)     cudaEventDestroy(c->sync_ready);
    if (c && c->join_event)     cudaEventDestroy(c->join_event);
    if (c && c->channel_stream) cudaStreamDestroy(c->channel_stream);
#endif
    delete c;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Semaphore management
 * ========================================================================= */

static kccl_result_t gpu_sem_create(kccl_semaphore_t* sem_out,
                                     kccl_comm_t comm_h) {
    (void)comm_h;
    auto* s = new gpu_semaphore_t();
    s->is_shm    = false;
    s->value_ptr = s->_heap_value;      /* array decays to its first element */
#ifdef KCCL_HAVE_CUDA
    /* Single-process (thread-per-rank) bootstrap: peers hold this very object,
     * so a device pointer needs no IPC handle to be shared — pass no shm. */
    sem_alloc_vram(s, nullptr);
    if (!s->vram_ptr)
        sem_enable_dev_ops(s);
    else
        s->dev_ops = true;
#endif
    *sem_out = (kccl_semaphore_t)s;
    return KCCL_SUCCESS;
}

static kccl_result_t gpu_sem_destroy(kccl_semaphore_t sem) {
    auto* s = (gpu_semaphore_t*)sem;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_CUDA
    /* Release the device-resident flags before the shm mapping carrying their
     * handle goes away.  The owner frees; an importer only closes its mapping,
     * since the allocation belongs to the peer that created it. */
    if (s->vram_base) {
        if (s->vram_owner) cudaFree(s->vram_base);
        else               cudaIpcCloseMemHandle(s->vram_base);
        cudaGetLastError();
        s->vram_base = nullptr;
        s->vram_ptr  = 0;
    }
    /* Unpin before the mapping goes away, or the driver keeps a reference to
     * pages we are about to munmap. */
    if (s->registered) {
        cudaHostUnregister(s->is_shm ? s->shm_base : (void*)s->_heap_value);
        cudaGetLastError();
        s->registered = false;
    }
    s->dev_ops = false;
#endif
    if (s->is_shm && s->shm_base) {
        munmap(s->shm_base, GPU_SEM_SHM_BYTES);
        if (s->shm_fd >= 0) close(s->shm_fd);
        if (s->shm_name[0]) shm_unlink(s->shm_name);  /* only creator unlinks */
    }
    delete s;
    return KCCL_SUCCESS;
}

static kccl_result_t gpu_sem_get_value(kccl_semaphore_t sem, uint64_t* val) {
    auto* s = (gpu_semaphore_t*)sem;
    if (!s || !val) return KCCL_ERR_INVALID_ARGUMENT;
    /* Counters are per-source now, so report the total across all sources. */
    uint64_t sum = 0;
    for (int i = 0; i < GPU_SEM_MAX_RANKS; i++)
        sum += s->value_ptr[i].load(std::memory_order_acquire);
    *val = sum;
    return KCCL_SUCCESS;
}

/* IPC semaphore: creator allocates POSIX shm */
static kccl_result_t gpu_sem_create_ipc(kccl_semaphore_t* sem_out,
                                          const char* shm_name,
                                          kccl_comm_t comm_h) {
    (void)comm_h;
    auto* s = new gpu_semaphore_t();
    s->is_shm = true;
    snprintf(s->shm_name, sizeof(s->shm_name), "%s", shm_name);

    s->shm_fd = shm_open(shm_name, O_CREAT | O_RDWR, 0666);
    if (s->shm_fd < 0) { delete s; return KCCL_ERR_INTERNAL; }
    if (ftruncate(s->shm_fd, (off_t)GPU_SEM_SHM_BYTES) < 0) {
        close(s->shm_fd); shm_unlink(shm_name); delete s;
        return KCCL_ERR_INTERNAL;
    }
    s->shm_base = mmap(NULL, GPU_SEM_SHM_BYTES,
                       PROT_READ | PROT_WRITE, MAP_SHARED, s->shm_fd, 0);
    if (s->shm_base == MAP_FAILED) {
        close(s->shm_fd); shm_unlink(shm_name); delete s;
        return KCCL_ERR_INTERNAL;
    }
    s->value_ptr = reinterpret_cast<std::atomic<uint64_t>*>(s->shm_base);
    for (int i = 0; i < GPU_SEM_MAX_RANKS; i++)
        new (&s->value_ptr[i]) std::atomic<uint64_t>(0);
#ifdef KCCL_HAVE_CUDA
    {
        auto* shm = reinterpret_cast<gpu_sem_shm_t*>(s->shm_base);
        new (&shm->vram_ready) std::atomic<uint32_t>(0);
        /* Device-resident first; the host-mapped alias is the fallback and is
         * only worth setting up if the VRAM placement did not take. */
        sem_alloc_vram(s, shm);
        if (!s->vram_ptr)
            sem_enable_dev_ops(s);   /* our own counters — the device waits on these */
        else
            s->dev_ops = true;
    }
#endif
    *sem_out = (kccl_semaphore_t)s;
    return KCCL_SUCCESS;
}

/* IPC semaphore: opener maps existing shm created by another process */
static kccl_result_t gpu_sem_open_ipc(kccl_semaphore_t* sem_out,
                                        const char* shm_name,
                                        kccl_comm_t comm_h) {
    (void)comm_h;
    auto* s = new gpu_semaphore_t();
    s->is_shm      = true;
    s->shm_name[0] = '\0';  /* opener does NOT unlink */

    s->shm_fd = shm_open(shm_name, O_RDWR, 0666);
    if (s->shm_fd < 0) { delete s; return KCCL_ERR_INTERNAL; }
    s->shm_base = mmap(NULL, GPU_SEM_SHM_BYTES,
                       PROT_READ | PROT_WRITE, MAP_SHARED, s->shm_fd, 0);
    if (s->shm_base == MAP_FAILED) {
        close(s->shm_fd); delete s; return KCCL_ERR_INTERNAL;
    }
    s->value_ptr = reinterpret_cast<std::atomic<uint64_t>*>(s->shm_base);
#ifdef KCCL_HAVE_CUDA
    /* A peer's counters, mapped here — the device writes these from a stream.
     * Prefer the peer's VRAM array over the shared host pages: this is the
     * write half of a signal, and it is the half that would otherwise cross PCIe. */
    if (!sem_open_vram(s, reinterpret_cast<gpu_sem_shm_t*>(s->shm_base))) {
        munmap(s->shm_base, GPU_SEM_SHM_BYTES);
        close(s->shm_fd);
        delete s;
        return KCCL_ERR_INTERNAL;
    }
    if (!s->vram_ptr)
        sem_enable_dev_ops(s);
    else
        s->dev_ops = true;
#endif
    *sem_out = (kccl_semaphore_t)s;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Stream management
 * ========================================================================= */

static cudaStream_t default_op_stream(void);   /* fwd decl */

/* Flush this plugin's outstanding work.
 *
 * With no explicit stream this syncs the caller thread's op stream — the one
 * reduce kernels are launched on — rather than the whole device.  That matters
 * at a plugin boundary: a hierarchical collective hands off from the GPU plugin
 * to the IB plugin, and without this the IB plugin has no way to wait for our
 * kernels short of cudaDeviceSynchronize() on every put. */
static kccl_result_t gpu_stream_sync(kccl_stream_t stream) {
#ifdef KCCL_HAVE_CUDA
    auto* s = (gpu_stream_t*)stream;
    CUDA_CHECK(cudaStreamSynchronize((s && s->stream) ? s->stream
                                                      : default_op_stream()));
#else
    (void)stream;
#endif
    return KCCL_SUCCESS;
}

/* =========================================================================
 * ── 8 Primitive Implementations ──
 * ========================================================================= */

/* helper: cuda stream from kccl_stream_t
 *
 * When the caller passes no stream (the common case — kccl_allreduce(..., NULL)),
 * we must NOT fall back to cudaStreamDefault.  That is the *legacy null stream*,
 * which implicitly synchronises with every other blocking stream on the device.
 * With one pthread per (rank, channel) every channel's reduce kernels and
 * stream-waits then land on the same null stream and serialise against each
 * other — measured as a monotonic slowdown with channel count
 * (N=4 @128MB: 11.9 GB/s at 1 channel → 10.0 GB/s at 4).
 *
 * Instead give each calling thread its own non-blocking stream, so independent
 * channels genuinely overlap.  The stream is created lazily and re-created if
 * the thread switches device. */
#ifdef KCCL_HAVE_CUDA
static thread_local cudaStream_t tl_op_stream = nullptr;
static thread_local int          tl_op_dev    = -1;

static cudaStream_t default_op_stream(void) {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return cudaStreamDefault;
    if (tl_op_stream && tl_op_dev == dev) return tl_op_stream;
    if (tl_op_stream) {
        cudaStreamDestroy(tl_op_stream);
        tl_op_stream = nullptr;
    }
    if (cudaStreamCreateWithFlags(&tl_op_stream, cudaStreamNonBlocking) != cudaSuccess) {
        tl_op_stream = nullptr;
        return cudaStreamDefault;
    }
    tl_op_dev = dev;
    return tl_op_stream;
}

static inline cudaStream_t get_stream(kccl_stream_t s) {
    auto* st = (gpu_stream_t*)s;
    if (st && (st->stream || st->adopted)) return st->stream;
    return default_op_stream();
}
#endif

/* ── Adopt / release a caller-owned stream ────────────────────────────────
 *
 * Wrapper only.  The queue belongs to the caller and outlives this handle;
 * release frees the four bytes of bookkeeping and nothing else. */
static kccl_result_t gpu_stream_adopt(kccl_stream_t* out, void* native) {
    if (!out) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_CUDA
    auto* s    = new gpu_stream_t();
    s->stream  = (cudaStream_t)native;
    s->owned   = false;
    s->adopted = true;
    *out = (kccl_stream_t)s;
    return KCCL_SUCCESS;
#else
    (void)native;
    return KCCL_ERR_NOT_SUPPORTED;
#endif
}

static kccl_result_t gpu_stream_release(kccl_stream_t stream) {
    delete (gpu_stream_t*)stream;
    return KCCL_SUCCESS;
}

/* SM P2P kernels — kept for reference but not used in gpu_put().
 * The async DMA path (cudaMemcpyPeerAsync) replaced them. */
#ifdef KCCL_HAVE_CUDA
__global__ static void nvlink_put_f4_kernel(float4* __restrict__ dst,
                                             const float4* __restrict__ src,
                                             size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) dst[i] = src[i];
}
__global__ static void nvlink_put_tail_kernel(uint8_t* __restrict__ dst,
                                               const uint8_t* __restrict__ src,
                                               size_t tail_bytes) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tail_bytes) dst[i] = src[i];
}
#endif /* KCCL_HAVE_CUDA */

/* ── PUT ─────────────────────────────────────────────────────────────────── */
static kccl_result_t gpu_put(kccl_channel_t channel,
                               int dst_rank,
                               kccl_buffer_t* local_buf,
                               kccl_buffer_t* remote_buf,
                               size_t size,
                               kccl_stream_t stream) {
    (void)dst_rank;
    if (!local_buf || !local_buf->ptr || size == 0)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (!remote_buf || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (local_buf->ptr == remote_buf->ptr)
        return KCCL_SUCCESS;

    auto* ch = (gpu_channel_t*)channel;

#ifdef KCCL_HAVE_CUDA
    cudaStream_t cs = get_stream(stream);

    if (ch && ch->p2p_enabled && ch->peer_dev >= 0 && ch->channel_stream) {
        int src_dev = -1;
        cudaGetDevice(&src_dev);

        /* Asynchronous P2P DMA on this channel's own stream.
         *
         * The *synchronous* cudaMemcpyPeer is deliberately not used here: it
         * blocks the calling thread and takes a device-wide lock in the
         * driver, which makes every ring step strictly serial — transfer,
         * then reduce, then transfer — and costs ~26.6 us of fixed overhead
         * per step (N=4, 1 KB: 160 us over 6 steps).
         *
         * Ordering is expressed to the GPU instead of to the CPU:
         *   1. record src_ready on the op stream — the reduce kernel that
         *      produced this chunk is enqueued there,
         *   2. make channel_stream wait for it, so the DMA cannot read the
         *      chunk before it is written,
         *   3. issue the DMA, and record put_event for gpu_signal to wait on.
         * The CPU is released immediately and only blocks in gpu_signal, on
         * this one channel's stream rather than on the whole device. */
        cudaStream_t ops = get_stream(stream);
        CUDA_CHECK(cudaEventRecord(ch->src_ready, ops));
        CUDA_CHECK(cudaStreamWaitEvent(ch->channel_stream, ch->src_ready, 0));
        CUDA_CHECK(cudaMemcpyPeerAsync(remote_buf->ptr, ch->peer_dev,
                                       local_buf->ptr, src_dev, size,
                                       ch->channel_stream));
        if (ch->put_event)
            CUDA_CHECK(cudaEventRecord(ch->put_event, ch->channel_stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(remote_buf->ptr, local_buf->ptr,
                                   size, cudaMemcpyDefault, cs));
    }
#else
    (void)ch; (void)stream;
    memcpy(remote_buf->ptr, local_buf->ptr, size);
#endif
    return KCCL_SUCCESS;
}

/* ── GET ─────────────────────────────────────────────────────────────────── */
static kccl_result_t gpu_get(kccl_channel_t channel,
                               int src_rank,
                               kccl_buffer_t* local_buf,
                               kccl_buffer_t* remote_buf,
                               size_t size,
                               kccl_stream_t stream) {
    (void)src_rank;
    if (!local_buf || !local_buf->ptr || !remote_buf || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (local_buf->ptr == remote_buf->ptr)
        return KCCL_SUCCESS;

    auto* ch = (gpu_channel_t*)channel;

#ifdef KCCL_HAVE_CUDA
    cudaStream_t cs = get_stream(stream);

    if (ch && ch->p2p_enabled && ch->peer_dev >= 0) {
        int dst_dev = -1;
        cudaGetDevice(&dst_dev);
        CUDA_CHECK(cudaMemcpyPeerAsync(local_buf->ptr,  dst_dev,
                                       remote_buf->ptr, ch->peer_dev,
                                       size, cs));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(local_buf->ptr, remote_buf->ptr,
                                   size, cudaMemcpyDefault, cs));
    }
#else
    (void)ch; (void)stream;
    memcpy(local_buf->ptr, remote_buf->ptr, size);
#endif
    return KCCL_SUCCESS;
}

/* ── SIGNAL ──────────────────────────────────────────────────────────────── */
static kccl_result_t gpu_signal(kccl_channel_t channel,
                                  int dst_rank,
                                  kccl_semaphore_t sem,
                                  kccl_stream_t stream) {
    (void)dst_rank;
    auto* ch = (gpu_channel_t*)channel;
    auto* s  = (gpu_semaphore_t*)sem;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_CUDA
    /* ── Device-ordered path ───────────────────────────────────────────────
     * Enqueue the credit behind our own DMA on the *same* stream, so stream
     * order alone guarantees the data has landed before the peer can observe
     * the counter.  The host neither waits nor writes.
     *
     * An absolute write, not an increment: stream memops cannot add, but they
     * do not need to — this channel is the only writer of the peer's slot for
     * our rank, so a monotonic counter of our own is equivalent and race-free.
     * It has to track the receiver's expectation exactly, which it does
     * because the framework raises recv_counters[src] once per signal. */
    if (s->dev_ops) {
        cudaStream_t st = (ch && ch->channel_stream) ? ch->channel_stream
                                                     : get_stream(stream);
        /* The credit must not overtake work on the *op* stream either.  A ring
         * step's data arrives by DMA on the channel stream, so same-stream
         * order covers it — but the pre-barrier publishes readiness of the
         * accumulator copy, and the reduce kernels run on the op stream, with
         * no DMA in between to carry that order.  Fold the op stream in.
         *
         * Without this the in-place pre-barrier is a no-op: a peer could be
         * told our accumulator is ready while the copy filling it is still
         * queued, which is precisely the race the barrier exists to prevent. */
        /* DIAGNOSTIC ONLY — KCCL_GPU_SKIP_SYNC_READY=1 drops the fold-in to
         * price it.  It is not safe to run with: without it the in-place
         * pre-barrier stops ordering the accumulator copy against the peer's
         * view, which is the race the barrier exists to prevent.  Kept because
         * the alternative is guessing which half of the device-ordered path
         * costs what. */
        static const bool skip_sync_ready = [] {
            const char* e = getenv("KCCL_GPU_SKIP_SYNC_READY");
            return e && *e && strcmp(e, "0") != 0;
        }();
        if (!skip_sync_ready && ch && ch->sync_ready && st != get_stream(stream)) {
            cudaStream_t ops_st = get_stream(stream);
            CUDA_CHECK(cudaEventRecord(ch->sync_ready, ops_st));
            CUDA_CHECK(cudaStreamWaitEvent(st, ch->sync_ready, 0));
        }
        const int slot = (ch && ch->local_rank >= 0) ? ch->local_rank : 0;
        if (slot >= GPU_SEM_MAX_RANKS) return KCCL_ERR_INVALID_ARGUMENT;
        const uint64_t v = ch ? ++ch->signal_count
                              : s->value_ptr[0].load(std::memory_order_relaxed) + 1;
        /* VRAM placement when the device-resident flags are set up, host-mapped alias otherwise. */
        const CUdeviceptr base = s->vram_ptr ? s->vram_ptr : s->dev_ptr;
        CUresult cr = cuStreamWriteValue64(
            (CUstream)st,
            base + (CUdeviceptr)(slot * sizeof(std::atomic<uint64_t>)),
            (cuuint64_t)v,
            0 /* default: publish with a memory barrier */);
        if (cr != CUDA_SUCCESS) {
            const char* n = nullptr; cuGetErrorName(cr, &n);
            fprintf(stderr, "[KCCL:gpu] cuStreamWriteValue64 failed: %s\n",
                    n ? n : "?");
            return KCCL_ERR_INTERNAL;
        }
        return KCCL_SUCCESS;
    }

    if (ch && ch->p2p_enabled && ch->put_event) {
        /* Any P2P path (NVLink or PCIe): wait for *this channel's* DMA only.
         *
         * The semaphore the receiver polls is a plain CPU atomic, so the data
         * must be in the peer's memory before we increment it.  gpu_put()
         * issues the copy asynchronously, so we block here — but on a single
         * event, not on the whole device.
         *
         * Two alternatives are wrong for this topology:
         *   - testing ch->nvlink sent PCIe P2P channels to the
         *     cudaDeviceSynchronize() fallback below, a full-device barrier run
         *     on every ring step by every channel thread;
         *   - publishing put_event for the receiver to cudaStreamWaitEvent on
         *     races with event reuse — the sender can re-record put_event for
         *     step k+1 before the receiver has consumed step k's.
         * Waiting on the event here is race-free and keeps the cost scoped to
         * one channel. */
        CUDA_CHECK(cudaEventSynchronize(ch->put_event));
    } else if (ch && ch->channel_stream) {
        /* Channel has a stream but no P2P (host-staged fallback path):
         * flush just this channel's stream, never the whole device. */
        CUDA_CHECK(cudaStreamSynchronize(ch->channel_stream));
    } else {
        /* Non-P2P or CPU path: sync all device ops on the current device. */
        CUDA_CHECK(cudaDeviceSynchronize());
    }
#endif

    /* Credit our own slot so the receiver can distinguish this signal from one
     * sent by a different peer in the same collective. */
    s->value_ptr[(ch && ch->local_rank >= 0) ? ch->local_rank : 0]
        .fetch_add(1, std::memory_order_release);
    return KCCL_SUCCESS;
}

/* ── WAIT ────────────────────────────────────────────────────────────────── */
static kccl_result_t gpu_wait(kccl_channel_t channel,
                                int src_rank,
                                kccl_semaphore_t sem,
                                uint64_t expected,
                                uint64_t timeout_us,
                                kccl_stream_t stream) {
    auto* s = (gpu_semaphore_t*)sem;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;

    /* Only count signals from the peer we are actually waiting on.  A caller
     * without a communicator-bound channel (direct primitive use) has no rank
     * to credit, so its signals land in slot 0 and its waits read slot 0. */
    auto* wch = (gpu_channel_t*)channel;
    const bool per_source = (wch != nullptr && wch->local_rank >= 0);
    const int src = !per_source ? 0
                  : (src_rank >= 0 && src_rank < GPU_SEM_MAX_RANKS) ? src_rank : 0;

#ifdef KCCL_HAVE_CUDA
    /* ── Device-ordered path ───────────────────────────────────────────────
     * Enqueue the wait ahead of whatever the caller runs next on this stream
     * (the reduce kernel), so the device blocks instead of the host.
     *
     * GEQ, not EQ: a peer may already be several steps ahead by the time this
     * is evaluated, and the counter never decreases.
     *
     * No cudaStreamWaitEvent afterwards.  In this mode the peer's credit is
     * itself stream-ordered behind its DMA, so arriving at the counter already
     * implies the data landed — which is exactly the event dependency the host
     * path had to reconstruct.  L2 coherency is still handled where it always
     * was, by the staging copy in launch_reduce on this same stream.
     *
     * timeout_us cannot be honoured here: the wait is evaluated on the device,
     * long after this call returns.  A hang therefore surfaces as a stuck
     * stream rather than KCCL_ERR_TIMEOUT — the price of taking the host out
     * of the loop, and the reason this mode is opt-in. */
    if (s->dev_ops) {
        (void)timeout_us;
        const CUdeviceptr base = s->vram_ptr ? s->vram_ptr : s->dev_ptr;
        CUresult cr = cuStreamWaitValue64(
            (CUstream)get_stream(stream),
            base + (CUdeviceptr)(src * sizeof(std::atomic<uint64_t>)),
            (cuuint64_t)expected,
            CU_STREAM_WAIT_VALUE_GEQ);
        if (cr != CUDA_SUCCESS) {
            const char* n = nullptr; cuGetErrorName(cr, &n);
            fprintf(stderr, "[KCCL:gpu] cuStreamWaitValue64 failed: %s\n",
                    n ? n : "?");
            return KCCL_ERR_INTERNAL;
        }
        return KCCL_SUCCESS;
    }
#endif

    struct timespec ts0, ts;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    while (s->value_ptr[src].load(std::memory_order_acquire) < expected) {
        if (timeout_us > 0) {
            clock_gettime(CLOCK_MONOTONIC, &ts);
            /* Use signed arithmetic to handle tv_nsec wrap-around correctly.
             * If ts.tv_nsec < ts0.tv_nsec (sec carried), the subtraction is
             * negative; casting to uint64_t would produce a huge value and
             * trigger an immediate false timeout. */
            int64_t elapsed_ns = (int64_t)(ts.tv_sec - ts0.tv_sec) * 1000000000LL
                               + (int64_t)ts.tv_nsec - (int64_t)ts0.tv_nsec;
            if (elapsed_ns < 0) elapsed_ns = 0;
            if ((uint64_t)(elapsed_ns / 1000LL) >= timeout_us) return KCCL_ERR_TIMEOUT;
        }
        sched_yield();
    }
    /* GPU-level ordering for the async DMA path.
     *
     * After load(acquire) unblocks, s->last_put_event holds the sender's
     * cudaEvent_t (written before fetch_add(release) in gpu_signal, visible
     * here via the release-acquire pair).
     *
     * cudaStreamWaitEvent — GPU-level ordering:
     *   Enqueues a dependency on the NULL stream so no subsequent work on
     *   this stream starts until put_event fires (= DMA completed on sender).
     *
     * L2 coherency is handled in launch_reduce, NOT here:
     *   RTX A5000 workstation NVLink bypasses the receiver's L2 for large
     *   (>1 MB) DMA transfers.  cudaStreamWaitEvent guarantees ordering (DMA
     *   done before the next NULL-stream op starts), but does not invalidate
     *   stale L2 lines.  launch_reduce inserts a D2D staging copy (same
     *   stream, after this event dependency) — the Copy Engine reads src from
     *   DRAM (bypassing stale L2) and writes staging via write-allocate so
     *   the reduce kernel reads correct data from staging L2. */
#ifdef KCCL_HAVE_CUDA
    if (s->last_put_event) {
        CUDA_CHECK(cudaStreamWaitEvent(0 /* NULL/default stream */,
                                       s->last_put_event, 0));
    }
#endif
    return KCCL_SUCCESS;
}

/* ── READ ────────────────────────────────────────────────────────────────── */
static kccl_result_t gpu_read(kccl_channel_t channel,
                                int src_rank,
                                kccl_buffer_t* local_buf,
                                kccl_buffer_t* remote_buf,
                                size_t offset, size_t size,
                                kccl_stream_t stream) {
    (void)channel; (void)src_rank;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size)
        return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_CUDA
    CUDA_CHECK(cudaMemcpyAsync(local_buf->ptr,
                               (char*)remote_buf->ptr + offset,
                               size, cudaMemcpyDefault, get_stream(stream)));
#else
    (void)stream;
    memcpy(local_buf->ptr, (char*)remote_buf->ptr + offset, size);
#endif
    return KCCL_SUCCESS;
}

/* ── WRITE ───────────────────────────────────────────────────────────────── */
static kccl_result_t gpu_write(kccl_channel_t channel,
                                 int dst_rank,
                                 kccl_buffer_t* local_buf,
                                 kccl_buffer_t* remote_buf,
                                 size_t offset, size_t size,
                                 kccl_stream_t stream) {
    (void)channel; (void)dst_rank;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size)
        return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_CUDA
    CUDA_CHECK(cudaMemcpyAsync((char*)remote_buf->ptr + offset,
                               local_buf->ptr,
                               size, cudaMemcpyDefault, get_stream(stream)));
#else
    (void)stream;
    memcpy((char*)remote_buf->ptr + offset, local_buf->ptr, size);
#endif
    return KCCL_SUCCESS;
}

/* ── REDUCE ──────────────────────────────────────────────────────────────── */
static kccl_result_t gpu_reduce(kccl_channel_t channel,
                                  int dst_rank,
                                  kccl_buffer_t* dst_buf,
                                  kccl_buffer_t* src_buf,
                                  size_t count,
                                  kccl_dtype_t dtype,
                                  kccl_reduce_op_t op,
                                  kccl_stream_t stream) {
    (void)channel; (void)dst_rank;
    if (!dst_buf || !src_buf || !dst_buf->ptr || !src_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_CUDA
    /* CUDA kernel for device pointers, CPU fallback otherwise */
    cudaPointerAttributes attr;
    bool gpu_ptr = (cudaPointerGetAttributes(&attr, dst_buf->ptr) == cudaSuccess
                    && attr.type == cudaMemoryTypeDevice);
    if (gpu_ptr)
        return launch_reduce(dst_buf->ptr, src_buf->ptr,
                             count, dtype, op, get_stream(stream));
#else
    (void)stream;
#endif

#define _CPU_RED(T)                                                            \
    do {                                                                       \
        T* d = (T*)dst_buf->ptr; const T* s = (const T*)src_buf->ptr;        \
        switch (op) {                                                          \
        case KCCL_REDUCE_SUM:  for(size_t i=0;i<count;i++) d[i]+=s[i]; break;\
        case KCCL_REDUCE_PROD: for(size_t i=0;i<count;i++) d[i]*=s[i]; break;\
        case KCCL_REDUCE_MAX:  for(size_t i=0;i<count;i++) if(s[i]>d[i]) d[i]=s[i]; break;\
        case KCCL_REDUCE_MIN:  for(size_t i=0;i<count;i++) if(s[i]<d[i]) d[i]=s[i]; break;\
        case KCCL_REDUCE_AVG:  for(size_t i=0;i<count;i++) d[i]+=s[i]; break;\
        default: return KCCL_ERR_NOT_SUPPORTED;                                \
        }                                                                      \
    } while(0)

    switch (dtype) {
#ifdef KCCL_HAVE_CUDA
    case KCCL_DTYPE_FLOAT16:  _CPU_RED(__half);         break;
    case KCCL_DTYPE_BFLOAT16: _CPU_RED(__nv_bfloat16);  break;
#endif
    case KCCL_DTYPE_FLOAT32:  _CPU_RED(float);           break;
    case KCCL_DTYPE_FLOAT64:  _CPU_RED(double);          break;
    case KCCL_DTYPE_INT32:    _CPU_RED(int32_t);         break;
    case KCCL_DTYPE_INT64:    _CPU_RED(int64_t);         break;
    case KCCL_DTYPE_INT8:     _CPU_RED(int8_t);          break;
    default: return KCCL_ERR_NOT_SUPPORTED;
    }
#undef _CPU_RED
    return KCCL_SUCCESS;
}

/* ── BROADCAST ───────────────────────────────────────────────────────────── */
static kccl_result_t gpu_broadcast(kccl_channel_t channel,
                                     int root_rank,
                                     kccl_buffer_t* buf,
                                     size_t count,
                                     kccl_dtype_t dtype,
                                     kccl_stream_t stream) {
    (void)root_rank;
    if (!buf || !buf->ptr) return KCCL_ERR_INVALID_ARGUMENT;
    size_t nbytes = count * kccl_dtype_size(dtype);
    kccl_buffer_t src = *buf, dst = *buf;
    return gpu_put(channel, -1, &src, &dst, nbytes, stream);
}

/* =========================================================================
 * IPC memory helpers (inter-process GPU pointer sharing)
 * ========================================================================= */

static kccl_result_t gpu_mem_ipc_export(void* dev_ptr, uint8_t handle[64]) {
#ifdef KCCL_HAVE_CUDA
    static_assert(sizeof(cudaIpcMemHandle_t) == 64,
                  "cudaIpcMemHandle_t must be 64 bytes");
    CUDA_CHECK(cudaIpcGetMemHandle((cudaIpcMemHandle_t*)handle, dev_ptr));
    return KCCL_SUCCESS;
#else
    (void)dev_ptr; (void)handle;
    return KCCL_ERR_NOT_SUPPORTED;
#endif
}

static kccl_result_t gpu_mem_ipc_import(const uint8_t handle[64], void** mapped_ptr) {
#ifdef KCCL_HAVE_CUDA
    CUDA_CHECK(cudaIpcOpenMemHandle(mapped_ptr,
               *(const cudaIpcMemHandle_t*)handle,
               cudaIpcMemLazyEnablePeerAccess));
    return KCCL_SUCCESS;
#else
    (void)handle; (void)mapped_ptr;
    return KCCL_ERR_NOT_SUPPORTED;
#endif
}

static kccl_result_t gpu_mem_ipc_close(void* mapped_ptr) {
#ifdef KCCL_HAVE_CUDA
    CUDA_CHECK(cudaIpcCloseMemHandle(mapped_ptr));
    return KCCL_SUCCESS;
#else
    (void)mapped_ptr;
    return KCCL_ERR_NOT_SUPPORTED;
#endif
}

/* =========================================================================
 * Hand-off flush
 * ========================================================================= */

/* Quiesce the work this plugin issued, so the next level's plugin can read the
 * buffers we wrote.  Called by the framework once per plugin boundary.
 *
 * What has to be waited for is the *reduce*: it is enqueued on the op stream
 * (thread-local and non-blocking when the caller passed no stream), and it
 * writes the accumulator that an inter-node transport is about to DMA-read.
 * Nothing else ordered it — the IB level's semaphores live in host memory and
 * say nothing about our CUDA streams.
 *
 * Deliberately *not* cudaDeviceSynchronize().  The channel streams carry P2P
 * DMAs, and gpu_signal() already waits on each channel's put_event before it
 * releases the peer, so at a level boundary those are done anyway — while under
 * the pipelined schedule a *later* slice's intra-node DMA is legitimately still
 * running, and waiting for it here would serialise exactly what the pipeline
 * exists to overlap. */
/* ── Async completion (KCCL_GPU_ASYNC_COMPLETE=1) ──────────────────────────
 *
 * The quiesce above is a host block, and it is the last one left in the
 * device-ordered path: signal and wait are already stream memops, so a decode
 * step's 65 collectives cost 65 host stalls rather than 520 — but 65 stalls
 * still pin the host at every call site, so it can never run ahead and issue
 * the kernels that follow.  That is the whole of what NCCL does differently:
 * ncclAllReduce enqueues and returns, and the launch cost of everything around
 * it hides behind GPU execution.  It is also why CUDA graphs buy NCCL only
 * 0.2-3.2% — its eager path already hides what capture removes.
 *
 * So: replace the block with a stream-ordered join.  Every channel stream is
 * folded into the caller's stream with an event, and the call returns having
 * only *enqueued* the collective.  The caller's own stream still sees a
 * completed AllReduce in stream order, which is exactly NCCL's contract.
 *
 * Why this is only safe device-ordered.  kccl_collectives.c (oneshot_quiesce)
 * spells out what the host block was buying: the next call's entry barrier
 * establishes that every peer has left the previous call *on the host*, and
 * only the flush makes that also mean the reduction has executed.  With
 * host-polling signal/wait, removing it leaves two hosts ordered and two
 * devices racing.  Device-ordered signal is itself stream-ordered — the credit
 * is a cuStreamWriteValue64 behind the op-stream fold-in — so the barrier
 * already means "this device reached here", which is the stronger statement
 * the flush was manufacturing.  Hence the gate below: never without dev_ops.
 *
 * Opt-in because it changes a documented API contract (kccl_allreduce returns
 * on completion).  Callers that read the result from the host, or from a
 * different stream, must keep it off. */
static bool async_complete_enabled() {
#ifdef KCCL_HAVE_CUDA
    static const bool on = [] {
        const char* e = getenv("KCCL_GPU_ASYNC_COMPLETE");
        bool want = e && *e && strcmp(e, "0") != 0;
        if (want && !dev_sync_enabled()) {
            fprintf(stderr,
                    "[KCCL:gpu] KCCL_GPU_ASYNC_COMPLETE=1 ignored: it requires "
                    "device-ordered signal/wait (KCCL_GPU_DEVICE_SYNC=1). With "
                    "host-polling synchronisation the end-of-collective flush "
                    "is what makes the next entry barrier mean anything.\n");
            return false;
        }
        if (want)
            fprintf(stderr, "[KCCL:gpu] async completion enabled — collectives "
                            "return once enqueued (stream-ordered contract)\n");
        return want;
    }();
    return on;
#else
    return false;
#endif
}

static kccl_result_t gpu_device_sync(kccl_stream_t stream) {
#ifdef KCCL_HAVE_CUDA
    if (async_complete_enabled()) {
        cudaStream_t caller = get_stream(stream);
        std::lock_guard<std::mutex> lk(g_live_ch_mu);
        for (gpu_channel_t* c : g_live_ch) {
            if (!c->channel_stream || !c->join_event) continue;
            if (c->channel_stream == caller) continue;   /* already ordered */
            /* Record-then-wait back to back on this thread: cudaStreamWaitEvent
             * captures the event as of the call, so re-recording it on the next
             * collective cannot retroactively weaken this wait. */
            CUDA_CHECK(cudaEventRecord(c->join_event, c->channel_stream));
            CUDA_CHECK(cudaStreamWaitEvent(caller, c->join_event, 0));
        }
        return KCCL_SUCCESS;
    }
    CUDA_CHECK(cudaStreamSynchronize(get_stream(stream)));
#else
    (void)stream;
#endif
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Plugin registration
 * ========================================================================= */

/* Not static: gpu_init() sets stream_ordered_sync on it, and that runs long
 * before this definition in translation order (see the forward declaration
 * above the lifecycle section). */
kccl_plugin_ops_t gpu_plugin_ops = {
    /* Metadata */
    "gpu",
    KCCL_VERSION_STRING,
    KCCL_DEVICE_GPU,

    /* Lifecycle */
    gpu_init,
    gpu_finalize,

    /* Memory */
    gpu_mem_alloc,
    gpu_mem_free,
    gpu_mem_register,
    gpu_mem_deregister,

    /* Channel */
    gpu_channel_create,
    gpu_channel_destroy,

    /* 8 Primitives */
    gpu_put,
    gpu_get,
    gpu_signal,
    gpu_wait,
    gpu_read,
    gpu_write,
    gpu_reduce,
    gpu_broadcast,

    /* Device-aware mem copy */
    gpu_mem_copy,

    /* Stream sync — deliberately NULL.
     *
     * Exposing it wires this into RING_SYNC, which then flushes the op stream
     * before every signal on every level.  Measured: inter-node 128 MB went
     * 13.20 → 9.38 GB/s (L2 AllGather 3.3 → 10.5 ms).  Within a level that
     * flush buys nothing anyway: ordering is already carried by gpu_put's
     * src_ready event and gpu_signal's event wait.
     *
     * A NULL here must not disable the framework's *plugin hand-off* flush as
     * well, which is a different guarantee and a load-bearing one — that is
     * what the separate device_sync hook below is for; without it the
     * inter-node hierarchy silently produces wrong sums (see
     * level_handoff_flush() in kccl_collectives.c).  gpu_stream_sync() stays
     * available for callers that pass a stream. */
    NULL,

    /* Semaphores */
    gpu_sem_create,
    gpu_sem_destroy,
    gpu_sem_get_value,

    /* IPC memory */
    gpu_mem_ipc_export,
    gpu_mem_ipc_import,
    gpu_mem_ipc_close,

    /* IPC semaphores */
    gpu_sem_create_ipc,
    gpu_sem_open_ipc,

    /* Plugin hand-off flush — see gpu_device_sync() */
    gpu_device_sync,

    /* stream_ordered_sync — gpu_init() overwrites this from
     * KCCL_GPU_DEVICE_SYNC once a device is current. */
    0,

    /* Caller-owned stream adoption */
    gpu_stream_adopt,
    gpu_stream_release,
};

extern "C" kccl_plugin_ops_t* kccl_plugin_register(void) {
    return &gpu_plugin_ops;
}
