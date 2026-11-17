// kccl_plugin_lpu.cpp - KCCL L1 plugin for HyperAccel LPUs
//
// Ops table, handles and the public API (kccl_plugin_lpu_ext.h); every HART
// call is in lpu_hal.cpp.  signal/wait are host atomics, since every rank is
// a thread of this process.

#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "kccl/kccl.h"
#include "kccl/kccl_primitives.h"
#include "kccl_plugin_lpu_ext.h"
#include "lpu_hal.h"

using namespace kccl_lpu;

namespace {

// Ranks a semaphore can tell apart.  channel_create refuses larger
// communicators rather than folding senders into one slot.
constexpr int kMaxRanks = 64;

}  // namespace

struct kccl_memory_s {
    void*    ptr;      // first field: the framework reads it
    size_t   size;
    bool     owned;
    uint64_t reg_id;   // registration id when not owned
};

struct kccl_channel_s {
    int peer_rank;
    int local_rank;
    int peer_dev;
    int local_dev;
};

struct kccl_semaphore_s {
    std::atomic<uint64_t> count[kMaxRanks];   // per sending rank
};

namespace {

uint64_t da(const void* p) { return reinterpret_cast<uint64_t>(p); }

// C++ exceptions must not cross into the C framework.
template <typename F>
kccl_result_t guarded(F&& f) {
    try {
        return f();
    } catch (const std::bad_alloc&) {
        return KCCL_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return KCCL_ERR_INTERNAL;
    }
}

kccl_result_t lpu_init(kccl_config_t* cfg) {
    if (!cfg) return KCCL_ERR_INVALID_ARGUMENT;
    return guarded([&] { return hal_init(cfg->device_id); });
}

kccl_result_t lpu_finalize() {
    hal_finalize();
    return KCCL_SUCCESS;
}

// Host memory would be taken for device memory by every collective.  Refusing
// it is also what makes a core that ignored KCCL_PLUGIN_CAP_DEVICE_MEM fail
// kccl_comm_create, since such a core asks for host scratch.
kccl_result_t refuse_host(kccl_mem_flags_t flags) {
    if (!(flags & KCCL_MEM_HOST)) return KCCL_SUCCESS;
    std::fprintf(stderr, "[KCCL:lpu] KCCL_MEM_HOST buffers are not supported\n");
    return KCCL_ERR_NOT_SUPPORTED;
}

kccl_result_t lpu_mem_alloc(kccl_memory_t* out, size_t size, kccl_mem_flags_t flags) {
    if (!out || size == 0) return KCCL_ERR_INVALID_ARGUMENT;
    kccl_result_t r = refuse_host(flags);
    if (r != KCCL_SUCCESS) return r;
    return guarded([&] {
        std::unique_ptr<kccl_memory_s> m(new kccl_memory_s{nullptr, size, true, 0});
        uint64_t p = 0;
        kccl_result_t ar = hal_alloc(size, &p);
        if (ar != KCCL_SUCCESS) return ar;
        m->ptr = reinterpret_cast<void*>(p);
        *out = m.release();
        return KCCL_SUCCESS;
    });
}

// A handle whose memory HART failed to free stays valid, so the caller can
// try again (for example from a thread bound to an LPU).
kccl_result_t lpu_mem_free(kccl_memory_t m) {
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
    kccl_result_t r = guarded([&] {
        if (m->owned) return hal_free(da(m->ptr));
        hal_deregister(m->reg_id);
        return KCCL_SUCCESS;
    });
    if (r == KCCL_SUCCESS) delete m;
    return r;
}

kccl_result_t lpu_mem_register(kccl_memory_t* out, void* ptr, size_t size, kccl_mem_flags_t flags) {
    if (!out || !ptr || size == 0) return KCCL_ERR_INVALID_ARGUMENT;
    kccl_result_t r = refuse_host(flags);
    if (r != KCCL_SUCCESS) return r;
    return guarded([&] {
        std::unique_ptr<kccl_memory_s> m(new kccl_memory_s{ptr, size, false, 0});
        kccl_result_t rr = hal_register(da(ptr), size, &m->reg_id);
        if (rr != KCCL_SUCCESS) return rr;
        *out = m.release();
        return KCCL_SUCCESS;
    });
}

kccl_result_t lpu_mem_deregister(kccl_memory_t m) { return lpu_mem_free(m); }

kccl_result_t lpu_channel_create(kccl_channel_t* out, kccl_comm_t comm, int peer,
                                 kccl_transport_t transport) {
    (void)transport;
    kccl_comm_info_t info;
    if (!out || kccl_comm_get_info(comm, &info) != KCCL_SUCCESS) return KCCL_ERR_INVALID_ARGUMENT;
    if (info.nranks > kMaxRanks) {
        std::fprintf(stderr, "[KCCL:lpu] %d ranks; this plugin tells %d apart\n",
                     info.nranks, kMaxRanks);
        return KCCL_ERR_NOT_SUPPORTED;
    }
    const int me = kccl_comm_get_rank(comm);
    const int my_dev = kccl_comm_get_rank_device(comm, me);
    const int peer_dev = kccl_comm_get_rank_device(comm, peer);
    if (me < 0 || my_dev < 0 || peer_dev < 0) return KCCL_ERR_INVALID_ARGUMENT;
    // Allocations and kernel launches go to the thread's device, so the rank's
    // own device must be the one this thread was bound to.
    if (my_dev != hal_thread_device()) {
        std::fprintf(stderr, "[KCCL:lpu] rank %d lives on device %d but this thread is bound "
                     "to device %d\n", me, my_dev, hal_thread_device());
        return KCCL_ERR_INVALID_ARGUMENT;
    }
    *out = new (std::nothrow) kccl_channel_s{peer, me, peer_dev, my_dev};
    return *out ? KCCL_SUCCESS : KCCL_ERR_OUT_OF_MEMORY;
}

kccl_result_t lpu_channel_destroy(kccl_channel_t ch) {
    delete ch;
    return KCCL_SUCCESS;
}

kccl_result_t lpu_put(kccl_channel_t ch, int dst, kccl_buffer_t* lb, kccl_buffer_t* rb,
                      size_t size, kccl_stream_t st) {
    (void)ch; (void)dst; (void)st;
    if (!lb || !rb) return KCCL_ERR_INVALID_ARGUMENT;
    return guarded([&] { return hal_copy(da(rb->ptr), da(lb->ptr), size); });
}

kccl_result_t lpu_get(kccl_channel_t ch, int src, kccl_buffer_t* lb, kccl_buffer_t* rb,
                      size_t size, kccl_stream_t st) {
    (void)ch; (void)src; (void)st;
    if (!lb || !rb) return KCCL_ERR_INVALID_ARGUMENT;
    return guarded([&] { return hal_copy(da(lb->ptr), da(rb->ptr), size); });
}

kccl_result_t lpu_read(kccl_channel_t ch, int src, kccl_buffer_t* lb, kccl_buffer_t* rb,
                       size_t offset, size_t size, kccl_stream_t st) {
    (void)ch; (void)src; (void)st;
    if (!lb || !rb || offset % kRow) return KCCL_ERR_INVALID_ARGUMENT;
    return guarded([&] { return hal_copy(da(lb->ptr), hal_ptr_add(da(rb->ptr), offset), size); });
}

kccl_result_t lpu_write(kccl_channel_t ch, int dst, kccl_buffer_t* lb, kccl_buffer_t* rb,
                        size_t offset, size_t size, kccl_stream_t st) {
    (void)ch; (void)dst; (void)st;
    if (!lb || !rb || offset % kRow) return KCCL_ERR_INVALID_ARGUMENT;
    return guarded([&] { return hal_copy(hal_ptr_add(da(rb->ptr), offset), da(lb->ptr), size); });
}

// Every put before this one has completed (HART copies are synchronous), so a
// release increment is enough to order the data ahead of the credit.  Without
// a channel there is no sender rank to credit.
kccl_result_t lpu_signal(kccl_channel_t ch, int dst, kccl_semaphore_t sem, kccl_stream_t st) {
    (void)dst; (void)st;
    if (!ch) return KCCL_ERR_NOT_INITIALIZED;
    if (!sem) return KCCL_ERR_INVALID_ARGUMENT;
    sem->count[ch->local_rank].fetch_add(1, std::memory_order_release);
    return KCCL_SUCCESS;
}

kccl_result_t lpu_wait(kccl_channel_t ch, int src, kccl_semaphore_t sem, uint64_t expected,
                       uint64_t timeout_us, kccl_stream_t st) {
    (void)ch; (void)st;
    if (!sem || src < 0 || src >= kMaxRanks) return KCCL_ERR_INVALID_ARGUMENT;
    timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (unsigned spins = 0;; spins++) {
        const uint64_t cur = sem->count[src].load(std::memory_order_acquire);
        if (cur >= expected) return KCCL_SUCCESS;
        if (timeout_us) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            // Signed: tv_nsec goes backwards across a second boundary.
            int64_t ns = int64_t(now.tv_sec - t0.tv_sec) * 1000000000LL +
                         int64_t(now.tv_nsec) - int64_t(t0.tv_nsec);
            if (ns < 0) ns = 0;
            if (uint64_t(ns / 1000) >= timeout_us) {
                std::fprintf(stderr, "[KCCL:lpu] wait timeout after %.1f s: src=%d expected=%llu "
                             "got=%llu\n", double(ns) / 1e9, src, (unsigned long long)expected,
                             (unsigned long long)cur);
                return KCCL_ERR_TIMEOUT;
            }
        }
        // Rank threads spin next to HART's stream threads; back off after a while.
        if (spins < 1024) {
            sched_yield();
        } else {
            const timespec nap = {0, 20000};
            nanosleep(&nap, nullptr);
        }
    }
}

kccl_result_t lpu_reduce(kccl_channel_t ch, int dst_rank, kccl_buffer_t* db, kccl_buffer_t* sb,
                         size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op, kccl_stream_t st) {
    (void)ch; (void)dst_rank; (void)st;
    if (!db || !sb) return KCCL_ERR_INVALID_ARGUMENT;
    return guarded([&] {
        return hal_reduce(da(db->ptr), da(sb->ptr), count * kccl_dtype_size(dtype), dtype, op);
    });
}

// The framework fans a broadcast out with put/signal itself.
kccl_result_t lpu_broadcast(kccl_channel_t, int, kccl_buffer_t*, size_t, kccl_dtype_t,
                            kccl_stream_t) {
    return KCCL_ERR_NOT_SUPPORTED;
}

kccl_result_t lpu_mem_copy(void* dst, const void* src, size_t size) {
    return guarded([&] { return hal_copy(da(dst), da(src), size); });
}

kccl_result_t lpu_device_sync(kccl_stream_t st) {
    (void)st;
    return guarded([&] { return hal_sync(); });
}

kccl_result_t lpu_sem_create(kccl_semaphore_t* out, kccl_comm_t comm) {
    (void)comm;
    if (!out) return KCCL_ERR_INVALID_ARGUMENT;
    *out = new (std::nothrow) kccl_semaphore_s();
    return *out ? KCCL_SUCCESS : KCCL_ERR_OUT_OF_MEMORY;
}

kccl_result_t lpu_sem_destroy(kccl_semaphore_t sem) {
    delete sem;
    return KCCL_SUCCESS;
}

kccl_result_t lpu_sem_get_value(kccl_semaphore_t sem, uint64_t* val) {
    if (!sem || !val) return KCCL_ERR_INVALID_ARGUMENT;
    uint64_t sum = 0;
    for (const auto& c : sem->count) sum += c.load(std::memory_order_acquire);
    *val = sum;
    return KCCL_SUCCESS;
}

void* lpu_ptr_add(kccl_comm_t comm, void* base, size_t off) {
    (void)comm;
    return reinterpret_cast<void*>(hal_ptr_add(da(base), off));
}

kccl_result_t lpu_reduce_supported(kccl_dtype_t dtype, kccl_reduce_op_t op) {
    return hal_reduce_supported(dtype, op);
}

kccl_plugin_ops_t make_ops() {
    kccl_plugin_ops_t o{};
    o.name            = "lpu";
    o.version         = KCCL_VERSION_STRING;
    o.device_type     = KCCL_DEVICE_KNPU;
    o.init            = lpu_init;
    o.finalize        = lpu_finalize;
    o.mem_alloc       = lpu_mem_alloc;
    o.mem_free        = lpu_mem_free;
    o.mem_register    = lpu_mem_register;
    o.mem_deregister  = lpu_mem_deregister;
    o.channel_create  = lpu_channel_create;
    o.channel_destroy = lpu_channel_destroy;
    o.put             = lpu_put;
    o.get             = lpu_get;
    o.signal          = lpu_signal;
    o.wait            = lpu_wait;
    o.read            = lpu_read;
    o.write           = lpu_write;
    o.reduce          = lpu_reduce;
    o.broadcast       = lpu_broadcast;
    o.mem_copy        = lpu_mem_copy;
    // Left NULL: every primitive is synchronous, and a non-NULL stream_sync
    // would be called on every ring step.
    o.stream_sync     = nullptr;
    o.sem_create      = lpu_sem_create;
    o.sem_destroy     = lpu_sem_destroy;
    o.sem_get_value   = lpu_sem_get_value;
    o.device_sync     = lpu_device_sync;
    return o;
}

kccl_plugin_ops_t g_ops = make_ops();

kccl_plugin_ext_t make_ext() {
    kccl_plugin_ext_t e{};
    e.size             = sizeof(e);
    e.caps             = KCCL_PLUGIN_CAP_DEVICE_MEM;
    e.align_bytes      = kRow;
    e.ptr_add          = lpu_ptr_add;
    e.reduce_supported = lpu_reduce_supported;
    return e;
}

const kccl_plugin_ext_t g_ext = make_ext();

}  // namespace

extern "C" {

kccl_plugin_ops_t* kccl_plugin_register(void) { return &g_ops; }

// Read before init(): nothing here may depend on HART.
const kccl_plugin_ext_t* kccl_plugin_ext(void) { return &g_ext; }

kccl_result_t kccl_lpu_bootstrap(kccl_comm_t comm, void* recvbuf, size_t size,
                                 kccl_bootstrap_allgather_fn allgather, void* ctx) {
    kccl_comm_info_t info;
    if (!comm || !allgather || kccl_comm_get_info(comm, &info) != KCCL_SUCCESS)
        return KCCL_ERR_INVALID_ARGUMENT;
    return guarded([&] {
        // Every rank reports its process and whether it is ready — its buffer
        // an LPU buffer on its device, its thread bound to that device (which
        // channel_create checks) — and all of them decide on the same data, so
        // they fail together instead of leaving a peer waiting.
        struct Report { int64_t pid; int32_t ready, pad; };
        const int my_dev = kccl_comm_get_rank_device(comm, info.rank);
        const bool ready = recvbuf && size > 0 && my_dev >= 0 &&
                           hal_device_of(da(recvbuf)) == my_dev &&
                           hal_thread_device() == my_dev;
        const Report mine = {int64_t(getpid()), ready, 0};
        std::vector<Report> all(size_t(info.nranks));
        kccl_result_t r = allgather(ctx, &mine, all.data(), sizeof(Report), info.nranks, info.rank);
        if (r != KCCL_SUCCESS) return r;
        for (int i = 0; i < info.nranks; i++) {
            if (all[size_t(i)].pid != mine.pid) {
                if (info.rank == 0)
                    std::fprintf(stderr, "[KCCL:lpu] rank %d is in another process; this "
                                 "version needs every rank in one process\n", i);
                return KCCL_ERR_NOT_SUPPORTED;
            }
            if (!all[size_t(i)].ready) {
                if (info.rank == 0)
                    std::fprintf(stderr, "[KCCL:lpu] rank %d: its receive buffer is not an LPU "
                                 "buffer on its device, or its thread is bound to another "
                                 "device\n", i);
                return KCCL_ERR_INVALID_ARGUMENT;
            }
        }
        r = kccl_comm_exchange_peer_info(comm, recvbuf, size, allgather, ctx);
        if (r != KCCL_SUCCESS) return r;
        return info.nranks > 1 ? kccl_comm_setup_p2p_channels(comm) : KCCL_SUCCESS;
    });
}

kccl_result_t kccl_lpu_memcpy_h2d(void* dev, size_t off, const void* host, size_t len) {
    if (!dev || (!host && len) || off % kRow) return KCCL_ERR_INVALID_ARGUMENT;
    return guarded([&] { return hal_h2d(hal_ptr_add(da(dev), off), host, len); });
}

kccl_result_t kccl_lpu_memcpy_d2h(void* host, const void* dev, size_t off, size_t len) {
    if (!dev || (!host && len) || off % kRow) return KCCL_ERR_INVALID_ARGUMENT;
    return guarded([&] { return hal_d2h(host, hal_ptr_add(da(dev), off), len); });
}

void* kccl_lpu_ptr(void* dev, size_t off) {
    if (!dev || off % kRow) return nullptr;
    return reinterpret_cast<void*>(hal_ptr_add(da(dev), off));
}

kccl_result_t kccl_lpu_get_info(kccl_lpu_info_t* out) {
    if (!out) return KCCL_ERR_INVALID_ARGUMENT;
    const Config& c = hal_config();
    if (c.devices == 0) return KCCL_ERR_NOT_INITIALIZED;   // no communicator yet
    out->backend     = backend_name(c.backend);
    out->reduce      = reduce_name(c.reduce);
    out->p2p         = p2p_name(c.p2p);
    out->hw_contract = c.hw_contract;
    out->devices     = c.devices;
    out->num_ch      = c.num_ch;
    out->ch_stride   = c.ch_stride;
    return KCCL_SUCCESS;
}

void kccl_lpu_get_counts(kccl_lpu_counts_t* out) {
    if (!out) return;
    const Counts c = hal_counts();
    out->copy_local  = c.copy_local;
    out->copy_relay  = c.copy_relay;
    out->copy_direct = c.copy_direct;
    out->reduce      = c.reduce;
    out->launches    = c.launches;
}

void kccl_lpu_reset_counts(void) { hal_reset_counts(); }

}  // extern "C"
