/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_core.c - L2 CCL Abstraction Framework core (plugin loading, communicators)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* dladdr */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <pthread.h>
#include <errno.h>
#include <unistd.h>

#include "kccl/kccl.h"
#include "kccl_comm_internal.h"
#include "kccl_host_pool.h"

/* =========================================================================
 * Internal struct bodies for opaque public types
 * (kccl_comm_s is in kccl_comm_internal.h)
 * ========================================================================= */

typedef struct kccl_memory_s {
    void*            ptr;
    size_t           size;
    kccl_mem_flags_t flags;
    void*            plugin_data;
} kccl_memory_impl_t;

typedef struct kccl_channel_s {
    int              peer_rank;
    kccl_transport_t transport;
    void*            plugin_data;
} kccl_channel_impl_t;

typedef struct kccl_semaphore_s {
    volatile uint64_t value;
    void*             plugin_data;
} kccl_semaphore_impl_t;

typedef struct kccl_stream_s {
    void* plugin_data;
} kccl_stream_impl_t;

/* =========================================================================
 * Global state
 * ========================================================================= */

static struct {
    int             initialized;
    kccl_config_t   default_cfg;
    pthread_mutex_t lock;
} g_kccl = {
    .initialized = 0,
    .lock        = PTHREAD_MUTEX_INITIALIZER,
};

/* =========================================================================
 * Library lifecycle
 * ========================================================================= */

kccl_result_t kccl_init(kccl_config_t* cfg) {
    pthread_mutex_lock(&g_kccl.lock);
    if (g_kccl.initialized) {
        pthread_mutex_unlock(&g_kccl.lock);
        return KCCL_SUCCESS;
    }

    if (cfg) {
        g_kccl.default_cfg = *cfg;
    } else {
        g_kccl.default_cfg.device_type         = KCCL_DEVICE_CPU;
        g_kccl.default_cfg.device_id           = 0;
        g_kccl.default_cfg.preferred_transport  = KCCL_TRANSPORT_AUTO;
        g_kccl.default_cfg.max_buffer_size      = 256 * 1024 * 1024;
        g_kccl.default_cfg.num_threads          = 0;
        g_kccl.default_cfg.plugin_path          = NULL;
    }

    g_kccl.initialized = 1;
    pthread_mutex_unlock(&g_kccl.lock);
    return KCCL_SUCCESS;
}

kccl_result_t kccl_finalize(void) {
    pthread_mutex_lock(&g_kccl.lock);
    g_kccl.initialized = 0;
    pthread_mutex_unlock(&g_kccl.lock);
    return KCCL_SUCCESS;
}

const char* kccl_version(void) {
    return KCCL_VERSION_STRING;
}

const char* kccl_result_str(kccl_result_t r) {
    switch (r) {
        case KCCL_SUCCESS:              return "KCCL_SUCCESS";
        case KCCL_ERR_INVALID_ARGUMENT: return "KCCL_ERR_INVALID_ARGUMENT";
        case KCCL_ERR_NOT_INITIALIZED:  return "KCCL_ERR_NOT_INITIALIZED";
        case KCCL_ERR_OUT_OF_MEMORY:    return "KCCL_ERR_OUT_OF_MEMORY";
        case KCCL_ERR_NOT_SUPPORTED:    return "KCCL_ERR_NOT_SUPPORTED";
        case KCCL_ERR_TRANSPORT:        return "KCCL_ERR_TRANSPORT";
        case KCCL_ERR_TIMEOUT:          return "KCCL_ERR_TIMEOUT";
        case KCCL_ERR_PLUGIN_LOAD:      return "KCCL_ERR_PLUGIN_LOAD";
        case KCCL_ERR_INTERNAL:         return "KCCL_ERR_INTERNAL";
        default:                        return "KCCL_ERR_UNKNOWN";
    }
}

/* =========================================================================
 * Plugin management
 * ========================================================================= */

/* Try to open `name` from the directory that holds this libkccl.so.
 *
 * A plugin must match the framework it is loaded into, so the copy that
 * lives next to libkccl.so is always the right one.  Letting the dynamic
 * loader search first would pick up whatever libkccl_plugin_*.so is in the
 * system library path (for example an older installed release) ahead of
 * the freshly built plugin in a build tree. */
static void* dlopen_beside_libkccl(const char* name) {
    Dl_info info;
    if (!dladdr((void*)&kccl_plugin_load, &info) || !info.dli_fname)
        return NULL;
    const char* slash = strrchr(info.dli_fname, '/');
    if (!slash) return NULL;
    size_t dirlen = (size_t)(slash - info.dli_fname) + 1;
    char* full = malloc(dirlen + strlen(name) + 1);
    if (!full) return NULL;
    memcpy(full, info.dli_fname, dirlen);
    strcpy(full + dirlen, name);
    void* h = dlopen(full, RTLD_NOW | RTLD_LOCAL);
    free(full);
    return h;
}

kccl_result_t kccl_plugin_load(const char* path, kccl_plugin_ops_t** ops_out) {
    if (!ops_out) return KCCL_ERR_INVALID_ARGUMENT;

    void* handle = NULL;

    if (path) {
        /* A bare file name (no '/') is resolved next to libkccl.so first,
         * then through the normal dynamic-loader search. */
        if (!strchr(path, '/'))
            handle = dlopen_beside_libkccl(path);
        if (!handle)
            handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    } else {
        handle = dlopen_beside_libkccl("libkccl_plugin_cpu.so");
        if (!handle) handle = dlopen_beside_libkccl("libkccl_plugin_gpu.so");
        const char* search_paths[] = {
            "./libkccl_plugin_cpu.so",
            "./libkccl_plugin_gpu.so",
            "/usr/local/lib/kccl/libkccl_plugin_cpu.so",
            "/usr/lib/kccl/libkccl_plugin_cpu.so",
            NULL
        };
        for (int i = 0; search_paths[i] && !handle; i++) {
            handle = dlopen(search_paths[i], RTLD_NOW | RTLD_LOCAL);
        }
    }

    if (!handle) {
        fprintf(stderr, "[KCCL] dlopen failed: %s\n", dlerror());
        return KCCL_ERR_PLUGIN_LOAD;
    }

    kccl_plugin_register_fn reg_fn =
        (kccl_plugin_register_fn)dlsym(handle, KCCL_PLUGIN_ENTRY_SYMBOL);
    if (!reg_fn) {
        fprintf(stderr, "[KCCL] Plugin missing symbol '%s': %s\n",
                KCCL_PLUGIN_ENTRY_SYMBOL, dlerror());
        dlclose(handle);
        return KCCL_ERR_PLUGIN_LOAD;
    }

    *ops_out = reg_fn();
    if (!*ops_out) { dlclose(handle); return KCCL_ERR_PLUGIN_LOAD; }

    fprintf(stderr, "[KCCL] Loaded plugin: %s v%s\n",
            (*ops_out)->name, (*ops_out)->version);
    return KCCL_SUCCESS;
}

kccl_result_t kccl_plugin_unload(kccl_plugin_ops_t* ops) {
    (void)ops;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Communicator management
 * ========================================================================= */

/* Extensions exported by the shared object that holds `addr`, or NULL.
 * dlsym() also searches the object's dependencies (for an executable, every
 * global object), so check that the symbol is the object's own, or a binary
 * linking several plugins could get another plugin's extensions. */
static const kccl_plugin_ext_t* ext_of_object(const void* addr) {
    Dl_info info, sym;
    if (!addr || !dladdr(addr, &info) || !info.dli_fname || !info.dli_fname[0])
        return NULL;
    void* h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    if (!h) return NULL;
    void* fn = dlsym(h, KCCL_PLUGIN_EXT_SYMBOL);
    const kccl_plugin_ext_t* ext = NULL;
    if (fn && dladdr(fn, &sym) && sym.dli_fbase == info.dli_fbase)
        ext = ((kccl_plugin_ext_fn)fn)();
    dlclose(h);
    return ext;
}

/* Extensions of the plugin whose library holds `ops`, or NULL, found by
 * symbol so a plugin built without them is never misread.  Pass the plugin's
 * own table: a copy in another object gets no extensions, and a device-memory
 * plugin then fails kccl_comm_create instead of running on the host model. */
static const kccl_plugin_ext_t* plugin_ext(const kccl_plugin_ops_t* ops) {
    const kccl_plugin_ext_t* ext = ext_of_object(ops);
    /* A struct must at least hold the v1 fields; later ones are read only
     * where `size` covers them. */
    if (ext && !KCCL_PLUGIN_EXT_HAS(ext, flush)) ext = NULL;
    return ext;
}

/* Resolve the communicator's view of `ext` (kccl_comm_internal.h).  Fails
 * only for a plugin that declares something the framework cannot honour. */
static kccl_result_t comm_apply_ext(kccl_comm_impl_t* comm) {
    const kccl_plugin_ext_t* ext = comm->ext;

    comm->device_mem = comm->device_type == KCCL_DEVICE_GPU;
    comm->align      = 1;
    if (!ext) return KCCL_SUCCESS;

    /* Posted signals need both halves; a plugin with only one never gets
     * the posted schedule. */
    comm->has_posted = ext->signal_post && ext->flush;

    const uint64_t caps  = KCCL_PLUGIN_EXT_HAS(ext, caps) ? ext->caps : 0;
    const size_t   align = KCCL_PLUGIN_EXT_HAS(ext, align_bytes) ? ext->align_bytes : 0;
    void* (*ptr_add)(kccl_comm_t, void*, size_t) =
        KCCL_PLUGIN_EXT_HAS(ext, ptr_add) ? ext->ptr_add : NULL;

    if (KCCL_PLUGIN_EXT_HAS(ext, reduce_supported))
        comm->reduce_supported = ext->reduce_supported;

    const char* name = comm->ops->name ? comm->ops->name : "?";
    if (caps & KCCL_PLUGIN_CAP_DEVICE_MEM) {
        /* The framework's only way to copy device memory locally. */
        if (!comm->ops->mem_copy) {
            fprintf(stderr, "[KCCL] plugin %s declares KCCL_PLUGIN_CAP_DEVICE_MEM "
                            "without mem_copy\n", name);
            return KCCL_ERR_INVALID_ARGUMENT;
        }
        comm->device_mem = 1;
    }

    /* A layout is only meaningful for memory the framework does not touch
     * itself: the host paths do their own pointer arithmetic, and so do the
     * GPU-only paths (hierarchy, kccl_reduce) that a GPU-type plugin keeps. */
    if ((align > 1 || ptr_add) &&
        (!(caps & KCCL_PLUGIN_CAP_DEVICE_MEM) || comm->device_type == KCCL_DEVICE_GPU)) {
        fprintf(stderr, "[KCCL] plugin %s declares a buffer layout; that needs "
                        "KCCL_PLUGIN_CAP_DEVICE_MEM and a device type other than "
                        "GPU\n", name);
        return KCCL_ERR_INVALID_ARGUMENT;
    }
    if (align > 1 && align % 8 != 0) {
        fprintf(stderr, "[KCCL] plugin %s: align_bytes %zu is not a multiple of 8\n",
                name, align);
        return KCCL_ERR_INVALID_ARGUMENT;
    }
    if (align > 1) comm->align = align;
    comm->ptr_add = ptr_add;
    return KCCL_SUCCESS;
}

kccl_result_t kccl_comm_create(
    kccl_comm_t*       comm_out,
    int                nranks,
    int                rank,
    kccl_plugin_ops_t* ops,
    kccl_config_t*     cfg)
{
    if (!comm_out || !ops || rank < 0 || rank >= nranks)
        return KCCL_ERR_INVALID_ARGUMENT;

    kccl_comm_impl_t* comm = calloc(1, sizeof(kccl_comm_impl_t));
    if (!comm) return KCCL_ERR_OUT_OF_MEMORY;

    comm->rank         = rank;
    comm->nranks       = nranks;
    comm->local_rank   = rank;
    comm->local_nranks = nranks;
    comm->device_type  = ops->device_type;
    comm->ops          = ops;
    comm->ext          = plugin_ext(ops);
    comm->cfg          = cfg ? *cfg : g_kccl.default_cfg;

    kccl_result_t r = comm_apply_ext(comm);
    if (r != KCCL_SUCCESS) { free(comm); return r; }

    /* One WAIT counter per source rank — see kccl_comm_internal.h. */
    comm->recv_counters = calloc((size_t)nranks, sizeof(uint64_t));
    if (!comm->recv_counters) { free(comm); return KCCL_ERR_OUT_OF_MEMORY; }

    pthread_mutex_init(&comm->lock, NULL);
    pthread_mutex_init(&comm->host_pool_lock, NULL);

    r = ops->init(&comm->cfg);
    if (r != KCCL_SUCCESS) { free(comm); return r; }

    /* Scratch memory — device memory for GPU and other device-memory
     * plugins (KCCL_PLUGIN_CAP_DEVICE_MEM), pinned host memory otherwise */
    comm->scratch_size = comm->cfg.max_buffer_size > 0
                       ? comm->cfg.max_buffer_size : 256 * 1024 * 1024;

    kccl_mem_flags_t scratch_flags = comm->device_mem
        ? KCCL_MEM_DEVICE
        : (KCCL_MEM_HOST | KCCL_MEM_PEER_READABLE | KCCL_MEM_PEER_WRITABLE);
    r = ops->mem_alloc(&comm->scratch_mem, comm->scratch_size, scratch_flags);
    if (r != KCCL_SUCCESS) { ops->finalize(); free(comm); return r; }
    /* ptr is the first field of every plugin memory struct — extract raw pointer */
    comm->scratch_ptr = *(void**)comm->scratch_mem;

    /* Per-peer channel array (NULL = plugin uses default transport) */
    comm->channels = calloc(nranks, sizeof(kccl_channel_t));
    if (!comm->channels) {
        ops->mem_free(comm->scratch_mem); ops->finalize(); free(comm);
        return KCCL_ERR_OUT_OF_MEMORY;
    }

    /* Semaphore array: [rank] will be OUR own sem (created below),
     * [peer] will hold the PEER's semaphore handle (set later via bootstrap) */
    comm->semaphores = calloc(nranks, sizeof(kccl_semaphore_t));
    if (!comm->semaphores) {
        free(comm->channels); ops->mem_free(comm->scratch_mem);
        ops->finalize(); free(comm);
        return KCCL_ERR_OUT_OF_MEMORY;
    }

    /* Create our own receive semaphore at index [rank] */
    r = ops->sem_create(&comm->semaphores[rank], (kccl_comm_t)comm);
    if (r != KCCL_SUCCESS) {
        free(comm->semaphores); free(comm->channels);
        ops->mem_free(comm->scratch_mem); ops->finalize(); free(comm);
        return r;
    }

    /* Peer buffer registry (populated via kccl_comm_register_peer_buf / exchange) */
    comm->peer_bufs = calloc(nranks, sizeof(void*));
    comm->peer_buf_sizes = calloc(nranks, sizeof(size_t));
    /* rank → device map, identity by default.  Sub-communicators override it
     * via kccl_comm_set_rank_device() before channels are created. */
    comm->rank_device = calloc(nranks, sizeof(int));

    if (!comm->peer_bufs || !comm->peer_buf_sizes || !comm->rank_device) {
        free(comm->peer_bufs); free(comm->peer_buf_sizes); free(comm->rank_device);
        ops->sem_destroy(comm->semaphores[rank]);
        free(comm->semaphores); free(comm->channels);
        ops->mem_free(comm->scratch_mem); ops->finalize(); free(comm);
        return KCCL_ERR_OUT_OF_MEMORY;
    }
    for (int i = 0; i < nranks; i++)
        comm->rank_device[i] = i;

    /* CPU channels are created eagerly.
     *
     * signal() has to credit the *sender's* slot in the peer's per-source
     * semaphore, and the plugin learns its own rank from the channel.  For the
     * CPU plugin a channel needs no bootstrap state, and callers of that path
     * (intraprocess thread tests, for one) do not always call
     * kccl_comm_setup_p2p_channels() — a NULL channel there would send every
     * peer's signal to slot 0 and deadlock every wait on a non-zero source.
     *
     * GPU/IB channels are left to setup_p2p_channels(): they need peer buffers,
     * the rank→device map, or QP information that is not available yet. */
    if (comm->device_type == KCCL_DEVICE_CPU && ops->channel_create) {
        for (int p = 0; p < nranks; p++) {
            if (p == rank) continue;
            if (ops->channel_create(&comm->channels[p], (kccl_comm_t)comm, p,
                                    KCCL_TRANSPORT_INTRA_NODE) != KCCL_SUCCESS)
                comm->channels[p] = NULL;
        }
    }

    *comm_out = (kccl_comm_t)comm;
    return KCCL_SUCCESS;
}

/* rank → device mapping ---------------------------------------------------- */

kccl_result_t kccl_comm_set_rank_device(kccl_comm_t comm_h, int rank, int device_id) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || rank < 0 || rank >= comm->nranks || device_id < 0)
        return KCCL_ERR_INVALID_ARGUMENT;
    comm->rank_device[rank] = device_id;
    return KCCL_SUCCESS;
}

int kccl_comm_get_rank(kccl_comm_t comm_h) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    return comm ? comm->rank : -1;
}

int kccl_comm_get_rank_device(kccl_comm_t comm_h, int rank) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || rank < 0 || rank >= comm->nranks || !comm->rank_device)
        return -1;
    return comm->rank_device[rank];
}

kccl_result_t kccl_comm_destroy(kccl_comm_t comm_h) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm) return KCCL_ERR_INVALID_ARGUMENT;

    kccl_plugin_ops_t* ops = comm->ops;

    for (int i = 0; i < comm->nranks; i++) {
        if (comm->channels[i])
            ops->channel_destroy(comm->channels[i]);
        /* Only destroy our OWN semaphore; peer semaphores are owned by peers */
        if (i == comm->rank && comm->semaphores[i])
            ops->sem_destroy(comm->semaphores[i]);
    }

    free(comm->peer_bufs);
    free(comm->peer_buf_sizes);
    free(comm->rank_device);
    free(comm->recv_counters);
    free(comm->channels);
    free(comm->semaphores);

    if (comm->scratch_mem)
        ops->mem_free(comm->scratch_mem);
    /* After fork() the workers belong to the parent; leave them alone. */
    if (comm->host_pool_pid == getpid())
        kccl_host_pool_destroy(comm->host_pool);

    ops->finalize();
    pthread_mutex_destroy(&comm->lock);
    pthread_mutex_destroy(&comm->host_pool_lock);
    free(comm);
    return KCCL_SUCCESS;
}

kccl_result_t kccl_comm_get_info(kccl_comm_t comm_h, kccl_comm_info_t* info) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || !info) return KCCL_ERR_INVALID_ARGUMENT;

    info->rank         = comm->rank;
    info->nranks       = comm->nranks;
    info->local_rank   = comm->local_rank;
    info->local_nranks = comm->local_nranks;
    info->device_type  = comm->device_type;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Bootstrap / peer address exchange
 * ========================================================================= */

kccl_result_t kccl_comm_register_peer_buf(
    kccl_comm_t comm_h, int peer_rank, void* ptr, size_t size)
{
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || peer_rank < 0 || peer_rank >= comm->nranks)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (peer_rank == comm->rank) {
        /* Registering ourselves records where peers PUT into this rank. */
        comm->own_buf      = ptr;
        comm->own_buf_size = size;
        return KCCL_SUCCESS;
    }
    comm->peer_bufs[peer_rank]      = ptr;
    comm->peer_buf_sizes[peer_rank] = size;
    return KCCL_SUCCESS;
}

kccl_result_t kccl_comm_set_peer_sem(
    kccl_comm_t comm_h, int peer_rank, kccl_semaphore_t sem)
{
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || peer_rank < 0 || peer_rank >= comm->nranks || peer_rank == comm->rank)
        return KCCL_ERR_INVALID_ARGUMENT;
    comm->semaphores[peer_rank] = sem;
    return KCCL_SUCCESS;
}

kccl_result_t kccl_comm_get_own_sem(
    kccl_comm_t comm_h, kccl_semaphore_t* sem_out)
{
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || !sem_out) return KCCL_ERR_INVALID_ARGUMENT;
    *sem_out = comm->semaphores[comm->rank];
    return KCCL_SUCCESS;
}

kccl_result_t kccl_comm_exchange_peer_info(
    kccl_comm_t                 comm_h,
    void*                       my_buf,
    size_t                      buf_size,
    kccl_bootstrap_allgather_fn allgather_fn,
    void*                       user_ctx)
{
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || !allgather_fn) return KCCL_ERR_INVALID_ARGUMENT;

    const int     nranks = comm->nranks;
    const int     rank   = comm->rank;
    kccl_result_t r;

    /* ── Exchange recvbuf pointers ── */
    void**  all_ptrs = calloc(nranks, sizeof(void*));
    size_t* all_sizes= calloc(nranks, sizeof(size_t));
    if (!all_ptrs || !all_sizes) {
        free(all_ptrs); free(all_sizes);
        return KCCL_ERR_OUT_OF_MEMORY;
    }

    /* Pack: [ptr | size] as a struct */
    typedef struct { void* ptr; size_t size; } buf_info_t;
    buf_info_t* all_info  = calloc(nranks, sizeof(buf_info_t));
    buf_info_t  my_info   = { .ptr = my_buf, .size = buf_size };
    if (!all_info) { free(all_ptrs); free(all_sizes); return KCCL_ERR_OUT_OF_MEMORY; }

    r = allgather_fn(user_ctx, &my_info, all_info, sizeof(buf_info_t), nranks, rank);
    if (r != KCCL_SUCCESS) { free(all_ptrs); free(all_sizes); free(all_info); return r; }

    for (int i = 0; i < nranks; i++) {
        if (i == rank) continue;
        comm->peer_bufs[i]      = all_info[i].ptr;
        comm->peer_buf_sizes[i] = all_info[i].size;
    }
    comm->own_buf      = my_buf;
    comm->own_buf_size = buf_size;
    free(all_ptrs); free(all_sizes); free(all_info);

    /* ── Exchange semaphore handles ── */
    kccl_semaphore_t* all_sems = calloc(nranks, sizeof(kccl_semaphore_t));
    if (!all_sems) return KCCL_ERR_OUT_OF_MEMORY;

    kccl_semaphore_t my_sem = comm->semaphores[rank];
    r = allgather_fn(user_ctx, &my_sem, all_sems,
                     sizeof(kccl_semaphore_t), nranks, rank);
    if (r == KCCL_SUCCESS) {
        for (int i = 0; i < nranks; i++) {
            if (i == rank) continue;
            comm->semaphores[i] = all_sems[i];
        }
    }
    free(all_sems);
    return r;
}

/* =========================================================================
 * Stream management
 * ========================================================================= */

kccl_result_t kccl_stream_create(kccl_stream_t* stream_out, kccl_comm_t comm_h) {
    (void)comm_h;
    kccl_stream_impl_t* s = calloc(1, sizeof(kccl_stream_impl_t));
    if (!s) return KCCL_ERR_OUT_OF_MEMORY;
    *stream_out = (kccl_stream_t)s;
    return KCCL_SUCCESS;
}

kccl_result_t kccl_stream_destroy(kccl_stream_t stream) {
    free(stream);
    return KCCL_SUCCESS;
}

kccl_result_t kccl_stream_adopt(kccl_stream_t* stream_out, kccl_comm_t comm_h,
                                void* native_handle) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!stream_out || !comm || !comm->ops) return KCCL_ERR_INVALID_ARGUMENT;
    if (!comm->ops->stream_adopt) return KCCL_ERR_NOT_SUPPORTED;
    return comm->ops->stream_adopt(stream_out, native_handle);
}

kccl_result_t kccl_stream_release(kccl_comm_t comm_h, kccl_stream_t stream) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || !comm->ops) return KCCL_ERR_INVALID_ARGUMENT;
    if (!comm->ops->stream_release) return KCCL_ERR_NOT_SUPPORTED;
    return comm->ops->stream_release(stream);
}

kccl_result_t kccl_stream_sync(kccl_stream_t stream) {
    (void)stream;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Low-level primitive wrappers  (delegate to plugin)
 * ========================================================================= */

static inline kccl_comm_impl_t* _comm(kccl_comm_t h) {
    return (kccl_comm_impl_t*)h;
}

kccl_result_t kccl_put(kccl_comm_t comm_h, int dst,
    kccl_buffer_t* lb, kccl_buffer_t* rb, size_t sz, kccl_stream_t st)
{
    kccl_comm_impl_t* c = _comm(comm_h);
    return c->ops->put(c->channels[dst], dst, lb, rb, sz, st);
}

kccl_result_t kccl_get(kccl_comm_t comm_h, int src,
    kccl_buffer_t* lb, kccl_buffer_t* rb, size_t sz, kccl_stream_t st)
{
    kccl_comm_impl_t* c = _comm(comm_h);
    return c->ops->get(c->channels[src], src, lb, rb, sz, st);
}

kccl_result_t kccl_signal(kccl_comm_t comm_h, int dst,
    kccl_semaphore_t sem, kccl_stream_t st)
{
    kccl_comm_impl_t* c = _comm(comm_h);
    return c->ops->signal(c->channels[dst], dst, sem, st);
}

kccl_result_t kccl_wait(kccl_comm_t comm_h, int src,
    kccl_semaphore_t sem, uint64_t expected,
    uint64_t timeout_us, kccl_stream_t st)
{
    kccl_comm_impl_t* c = _comm(comm_h);
    return c->ops->wait(c->channels[src], src, sem, expected, timeout_us, st);
}

kccl_result_t kccl_read(kccl_comm_t comm_h, int src,
    kccl_buffer_t* lb, kccl_buffer_t* rb,
    size_t offset, size_t sz, kccl_stream_t st)
{
    kccl_comm_impl_t* c = _comm(comm_h);
    return c->ops->read(c->channels[src], src, lb, rb, offset, sz, st);
}

kccl_result_t kccl_write(kccl_comm_t comm_h, int dst,
    kccl_buffer_t* lb, kccl_buffer_t* rb,
    size_t offset, size_t sz, kccl_stream_t st)
{
    kccl_comm_impl_t* c = _comm(comm_h);
    return c->ops->write(c->channels[dst], dst, lb, rb, offset, sz, st);
}

kccl_result_t kccl_reduce_primitive(kccl_comm_t comm_h, int dst,
    kccl_buffer_t* db, kccl_buffer_t* sb,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_stream_t st)
{
    kccl_comm_impl_t* c = _comm(comm_h);
    return c->ops->reduce(c->channels[dst], dst, db, sb, count, dtype, op, st);
}

kccl_result_t kccl_broadcast_primitive(kccl_comm_t comm_h, int root,
    kccl_buffer_t* buf, size_t count,
    kccl_dtype_t dtype, kccl_stream_t st)
{
    kccl_comm_impl_t* c = _comm(comm_h);
    return c->ops->broadcast(c->channels[root], root, buf, count, dtype, st);
}

/* =========================================================================
 * IPC / P2P helpers for inter-process (torchrun) GPU support
 * ========================================================================= */

kccl_result_t kccl_comm_setup_p2p_channels(kccl_comm_t comm_h) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || !comm->ops->channel_create) return KCCL_ERR_INVALID_ARGUMENT;
    for (int peer = 0; peer < comm->nranks; peer++) {
        if (peer == comm->rank || comm->channels[peer]) continue;
        kccl_channel_t ch;
        kccl_result_t r = comm->ops->channel_create(
            &ch, comm_h, peer, KCCL_TRANSPORT_INTRA_NODE);
        if (r != KCCL_SUCCESS) return r;
        comm->channels[peer] = ch;
    }
    return KCCL_SUCCESS;
}

kccl_result_t kccl_comm_setup_ipc_sem(kccl_comm_t comm_h, const char* shm_name) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || !shm_name) return KCCL_ERR_INVALID_ARGUMENT;
    if (!comm->ops->sem_create_ipc) return KCCL_ERR_NOT_SUPPORTED;
    /* Destroy existing heap-allocated semaphore first */
    if (comm->semaphores[comm->rank])
        comm->ops->sem_destroy(comm->semaphores[comm->rank]);
    return comm->ops->sem_create_ipc(&comm->semaphores[comm->rank],
                                      shm_name, comm_h);
}

kccl_result_t kccl_comm_open_peer_ipc_sem(kccl_comm_t comm_h, int peer,
                                           const char* shm_name) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!comm || peer < 0 || peer >= comm->nranks || !shm_name)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (!comm->ops->sem_open_ipc) return KCCL_ERR_NOT_SUPPORTED;
    kccl_semaphore_t sem = NULL;
    kccl_result_t r = comm->ops->sem_open_ipc(&sem, shm_name, comm_h);
    if (r != KCCL_SUCCESS) return r;
    comm->semaphores[peer] = sem;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Memory management
 * ========================================================================= */

/* Plugin handles returned by kccl_mem_alloc/register, with the ops that
 * free them.  Handles stay plugin-native so they can go into kccl_buffer_t. */
typedef struct { kccl_memory_t mem; const kccl_plugin_ops_t* ops; } mem_entry_t;
static mem_entry_t*    g_mem;
static int             g_nmem, g_cap_mem;
static pthread_mutex_t g_mem_lock = PTHREAD_MUTEX_INITIALIZER;

static kccl_result_t mem_track(kccl_memory_t mem, const kccl_plugin_ops_t* ops) {
    pthread_mutex_lock(&g_mem_lock);
    if (g_nmem == g_cap_mem) {
        int cap = g_cap_mem ? 2 * g_cap_mem : 16;
        mem_entry_t* n = realloc(g_mem, (size_t)cap * sizeof(*n));
        if (!n) { pthread_mutex_unlock(&g_mem_lock); return KCCL_ERR_OUT_OF_MEMORY; }
        g_mem = n;
        g_cap_mem = cap;
    }
    g_mem[g_nmem++] = (mem_entry_t){ mem, ops };
    pthread_mutex_unlock(&g_mem_lock);
    return KCCL_SUCCESS;
}

static const kccl_plugin_ops_t* mem_untrack(kccl_memory_t mem) {
    const kccl_plugin_ops_t* ops = NULL;
    pthread_mutex_lock(&g_mem_lock);
    for (int i = 0; i < g_nmem; i++) {
        if (g_mem[i].mem == mem) {
            ops = g_mem[i].ops;
            g_mem[i] = g_mem[--g_nmem];
            break;
        }
    }
    pthread_mutex_unlock(&g_mem_lock);
    return ops;
}

kccl_result_t kccl_mem_alloc(kccl_memory_t* handle, void** ptr, size_t size,
                             kccl_mem_flags_t flags, kccl_comm_t comm_h) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!handle || !ptr || !size || !comm || !comm->ops->mem_alloc)
        return KCCL_ERR_INVALID_ARGUMENT;
    kccl_memory_t mem;
    kccl_result_t r = comm->ops->mem_alloc(&mem, size, flags);
    if (r != KCCL_SUCCESS) return r;
    r = mem_track(mem, comm->ops);
    if (r != KCCL_SUCCESS) { comm->ops->mem_free(mem); return r; }
    *handle = mem;
    *ptr = *(void**)mem;   /* ptr is the first field of every plugin memory struct */
    return KCCL_SUCCESS;
}

kccl_result_t kccl_mem_register(kccl_memory_t* handle, void* ptr, size_t size,
                                kccl_mem_flags_t flags, kccl_comm_t comm_h) {
    kccl_comm_impl_t* comm = (kccl_comm_impl_t*)comm_h;
    if (!handle || !ptr || !size || !comm || !comm->ops->mem_register)
        return KCCL_ERR_INVALID_ARGUMENT;
    kccl_memory_t mem;
    kccl_result_t r = comm->ops->mem_register(&mem, ptr, size, flags);
    if (r != KCCL_SUCCESS) return r;
    r = mem_track(mem, comm->ops);
    if (r != KCCL_SUCCESS) { comm->ops->mem_deregister(mem); return r; }
    *handle = mem;
    return KCCL_SUCCESS;
}

kccl_result_t kccl_mem_free(kccl_memory_t handle) {
    const kccl_plugin_ops_t* ops = handle ? mem_untrack(handle) : NULL;
    if (!ops) return KCCL_ERR_INVALID_ARGUMENT;
    return ops->mem_free(handle);
}

kccl_result_t kccl_mem_deregister(kccl_memory_t handle) {
    const kccl_plugin_ops_t* ops = handle ? mem_untrack(handle) : NULL;
    if (!ops) return KCCL_ERR_INVALID_ARGUMENT;
    return ops->mem_deregister(handle);
}
