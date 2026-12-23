/**
 * KCCL - Korean Collective Communication Library
 * Copyright (c) 2025-2026 ETRI
 *
 * kccl_plugin_dpu.c - K-DPU Plugin (L1)
 *
 * Registers all eight KCCL primitives and keeps the KCCL contract.  After
 * kccl_dpu_init() and kccl_dpu_bootstrap() the primitives move data over
 * RDMA (dpu_rdma.c); otherwise they run a CPU fallback (host memory,
 * memcpy, C11 atomics), so the L3 algorithms and the test suite run
 * unchanged against this plugin.
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <pthread.h>
#include <time.h>
#include <sched.h>
#include <sys/mman.h>

#include "kccl/kccl_primitives.h"
#include "kccl/kccl_types.h"
#include "kccl_plugin_dpu_ext.h"
#include "dpu_rdma.h"

/* =========================================================================
 * Internal types
 * ========================================================================= */

/* Within a single collective, different peers signal the same receiver (the
 * ring's pre-barrier uses XOR peers, the ring steps use the neighbour).  With
 * one counter the receiver cannot tell the senders apart, and a wait can be
 * released by the wrong signal.  Hence one slot per source rank, exactly as
 * in the CPU reference plugin. */
#define DPU_SEM_MAX_RANKS 64

typedef struct kccl_memory_s {
    void*        ptr;
    size_t       size;
    int          is_registered;
    void*        rdma_mh;          /* RDMA registration, NULL without RDMA */
} dpu_memory_t;

/* Per-communicator state shared by its own semaphore and its channels.
 * rcomm stays NULL until kccl_dpu_bootstrap(); until then the primitives
 * run the CPU fallback even with RDMA open. */
#define DPU_STAGING_BYTES (4u << 20)
#define DPU_STAGING_SLOTS 16
#define DPU_STAGING_SLOT  (DPU_STAGING_BYTES / DPU_STAGING_SLOTS)

typedef struct dpu_comm_ctx {
    struct dpu_comm_ctx* next;
    kccl_comm_t          comm;
    int                  refs;
    void*                rcomm;
    void*                win;          /* window registered by bootstrap, if any */
    size_t               win_size;
    void*                win_mh;
    char*                staging;      /* bounce buffer for unregistered memory */
    void*                staging_mh;
    int                  slot_peer[DPU_STAGING_SLOTS];  /* peer + 1 a write may still read from */
    dpu_rdma_mark_t      slot_mark[DPU_STAGING_SLOTS];
    int                  next_slot;
} dpu_comm_ctx_t;

static kccl_result_t staging_idle(dpu_comm_ctx_t* x);

typedef struct kccl_channel_s {
    int             peer_rank;
    int             local_rank;      /* our rank: signal() credits the sender's slot */
    int             transport;       /* KCCL_TRANSPORT_INTRA_NODE / INTER_NODE */
    dpu_comm_ctx_t* ctx;             /* NULL without RDMA */
} dpu_channel_t;

typedef struct kccl_semaphore_s {
    volatile atomic_uint_fast64_t count[DPU_SEM_MAX_RANKS];
    int             owner_rank;
    dpu_comm_ctx_t* ctx;             /* NULL without RDMA */
} dpu_semaphore_t;


/* Global plugin state */
static struct {
    int                  initialized;
    int                  live;          /* inits not yet matched by a finalize */
    kccl_config_t        cfg;
    pthread_mutex_t      lock;
    void*                rdma;          /* open RDMA device, NULL: CPU fallback */
    int                  rdma_refs;     /* kccl_dpu_init() + one per live init */
} g_dpu = {
    .initialized = 0,
    .lock        = PTHREAD_MUTEX_INITIALIZER,
};

/* =========================================================================
 * Lifecycle
 * ========================================================================= */

/* Caller holds g_dpu.lock. */
static void rdma_release_locked(void) {
    if (g_dpu.rdma_refs > 0 && --g_dpu.rdma_refs == 0) {
        dpu_rdma_close(g_dpu.rdma);
        g_dpu.rdma = NULL;
    }
}

/* The open RDMA device, or NULL for the CPU fallback.  Stable while the
 * caller holds a reference (a live init or kccl_dpu_init). */
static void* rdma_get(void) {
    pthread_mutex_lock(&g_dpu.lock);
    void* r = g_dpu.rdma;
    pthread_mutex_unlock(&g_dpu.lock);
    return r;
}

/* Memory registered for RDMA, so put() can tell whether its source
 * needs staging.  Protected by g_dpu.lock. */
typedef struct { const char* base; size_t len; } dpu_region_t;
static dpu_region_t* g_regions;
static int           g_nregions, g_cap_regions;

static kccl_result_t region_add(const void* ptr, size_t len) {
    pthread_mutex_lock(&g_dpu.lock);
    if (g_nregions == g_cap_regions) {
        int cap = g_cap_regions ? 2 * g_cap_regions : 16;
        dpu_region_t* n = realloc(g_regions, (size_t)cap * sizeof(*n));
        if (!n) { pthread_mutex_unlock(&g_dpu.lock); return KCCL_ERR_OUT_OF_MEMORY; }
        g_regions = n;
        g_cap_regions = cap;
    }
    g_regions[g_nregions++] = (dpu_region_t){ ptr, len };
    pthread_mutex_unlock(&g_dpu.lock);
    return KCCL_SUCCESS;
}

static void region_remove(const void* ptr, size_t len) {
    pthread_mutex_lock(&g_dpu.lock);
    for (int i = 0; i < g_nregions; i++) {
        if (g_regions[i].base == ptr && g_regions[i].len == len) {
            g_regions[i] = g_regions[--g_nregions];
            break;
        }
    }
    pthread_mutex_unlock(&g_dpu.lock);
}

static int region_contains(const void* ptr, size_t len) {
    const char* p = ptr;
    int found = 0;
    pthread_mutex_lock(&g_dpu.lock);
    for (int i = 0; i < g_nregions && !found; i++) {
        const dpu_region_t* r = &g_regions[i];
        found = p >= r->base && len <= r->len && (size_t)(p - r->base) <= r->len - len;
    }
    pthread_mutex_unlock(&g_dpu.lock);
    return found;
}

static dpu_comm_ctx_t* g_ctxs;   /* protected by g_dpu.lock */

/* Find the context of comm, creating it if asked; takes a reference. */
static dpu_comm_ctx_t* ctx_acquire(kccl_comm_t comm, int create) {
    pthread_mutex_lock(&g_dpu.lock);
    dpu_comm_ctx_t* x = g_ctxs;
    while (x && x->comm != comm) x = x->next;
    if (!x && create && (x = calloc(1, sizeof(*x)))) {
        x->comm = comm;
        x->next = g_ctxs;
        g_ctxs  = x;
    }
    if (x) x->refs++;
    pthread_mutex_unlock(&g_dpu.lock);
    return x;
}

static void rdma_dereg_ptr(void* ptr, size_t len, void* mh);

static void ctx_release(dpu_comm_ctx_t* x) {
    if (!x) return;
    pthread_mutex_lock(&g_dpu.lock);
    int last = --x->refs == 0;
    if (last) {
        dpu_comm_ctx_t** pp = &g_ctxs;
        while (*pp != x) pp = &(*pp)->next;
        *pp = x->next;
    }
    pthread_mutex_unlock(&g_dpu.lock);
    if (!last) return;
    if (x->rcomm && x->staging) (void)staging_idle(x);
    if (x->rcomm) dpu_rdma_comm_close(x->rcomm);
    if (x->win_mh) rdma_dereg_ptr(x->win, x->win_size, x->win_mh);
    if (x->staging) {
        rdma_dereg_ptr(x->staging, DPU_STAGING_BYTES, x->staging_mh);
        free(x->staging);
    }
    free(x);
}

static kccl_result_t dpu_init(kccl_config_t* cfg) {
    pthread_mutex_lock(&g_dpu.lock);
    g_dpu.live++;
    if (g_dpu.rdma) g_dpu.rdma_refs++;
    if (g_dpu.initialized) {
        pthread_mutex_unlock(&g_dpu.lock);
        return KCCL_SUCCESS;
    }
    g_dpu.cfg = *cfg;
    g_dpu.initialized = 1;
    const char* mode = g_dpu.rdma ? "rdma" : "CPU-fallback";
    pthread_mutex_unlock(&g_dpu.lock);
    fprintf(stderr, "[KCCL:dpu] Initialized (device_id=%d, transport=%s)\n",
            cfg->device_id, mode);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_finalize(void) {
    pthread_mutex_lock(&g_dpu.lock);
    if (g_dpu.live > 0) {
        g_dpu.live--;
        if (g_dpu.rdma) rdma_release_locked();
    }
    /* Every communicator calls finalize; reset only after the last one. */
    if (g_dpu.live == 0) g_dpu.initialized = 0;
    pthread_mutex_unlock(&g_dpu.lock);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Extension API (kccl_plugin_dpu_ext.h)
 * ========================================================================= */

kccl_result_t kccl_dpu_init(const char* options) {
    if (!options) options = getenv("KCCL_DPU_OPTS");
    pthread_mutex_lock(&g_dpu.lock);
    kccl_result_t r;
    if (g_dpu.live > 0 || g_dpu.rdma) {
        fprintf(stderr, "[KCCL:dpu] kccl_dpu_init() must be called once, before "
                        "any DPU communicator is created\n");
        r = KCCL_ERR_INVALID_ARGUMENT;
    } else {
        void* rdma = NULL;
        r = dpu_rdma_open(options, &rdma);
        if (r == KCCL_ERR_NOT_SUPPORTED && !rdma)
            fprintf(stderr, "[KCCL:dpu] RDMA unavailable (built without "
                            "libibverbs, or no usable device)\n");
        if (r == KCCL_SUCCESS) {
            g_dpu.rdma      = rdma;
            g_dpu.rdma_refs = 1;
        }
    }
    pthread_mutex_unlock(&g_dpu.lock);
    return r;
}

kccl_result_t kccl_dpu_finalize(void) {
    pthread_mutex_lock(&g_dpu.lock);
    kccl_result_t r = KCCL_ERR_NOT_INITIALIZED;
    /* Only kccl_dpu_init()'s own reference may be dropped here. */
    if (g_dpu.rdma && g_dpu.rdma_refs > g_dpu.live) {
        rdma_release_locked();
        r = KCCL_SUCCESS;
    }
    pthread_mutex_unlock(&g_dpu.lock);
    return r;
}

static kccl_result_t rdma_reg_ptr(void* ptr, size_t len, void** mh);

kccl_result_t kccl_dpu_bootstrap(kccl_comm_t comm, void* recvbuf, size_t size,
                                 kccl_bootstrap_allgather_fn allgather,
                                 void* allgather_ctx) {
    if (!comm || !recvbuf || size == 0 || !allgather) return KCCL_ERR_INVALID_ARGUMENT;
    void* rdma = rdma_get();
    kccl_result_t r = KCCL_SUCCESS;

    if (rdma) {
        kccl_comm_info_t info;
        r = kccl_comm_get_info(comm, &info);
        if (r != KCCL_SUCCESS) return r;
        dpu_comm_ctx_t* x = ctx_acquire(comm, 0);
        if (!x) return KCCL_ERR_INVALID_ARGUMENT;      /* not a DPU communicator */
        if (x->rcomm) {
            ctx_release(x);
            return KCCL_ERR_INVALID_ARGUMENT;
        }
        /* The window gets a registration of its own even if the memory is
         * registered already: another owner may deregister theirs while
         * this communicator's peers still use the window. */
        x->win      = recvbuf;
        x->win_size = size;
        r = rdma_reg_ptr(recvbuf, size, &x->win_mh);
        void* staging = NULL;
        if (r == KCCL_SUCCESS && posix_memalign(&staging, 4096, DPU_STAGING_BYTES))
            r = KCCL_ERR_OUT_OF_MEMORY;
        x->staging = staging;
        if (r == KCCL_SUCCESS)
            r = rdma_reg_ptr(x->staging, DPU_STAGING_BYTES, &x->staging_mh);
        void* rcomm = NULL;
        if (r == KCCL_SUCCESS)
            r = dpu_rdma_comm_open(rdma, info.nranks, info.rank, allgather, allgather_ctx, &rcomm);
        if (r == KCCL_SUCCESS) {
            r = dpu_rdma_expose(rcomm, recvbuf, size, x->win_mh, allgather, allgather_ctx);
            if (r == KCCL_SUCCESS) x->rcomm = rcomm;
            else                   dpu_rdma_comm_close(rcomm);
        }
        if (r != KCCL_SUCCESS) {
            /* Leave nothing behind, so that a retry starts clean. */
            if (x->staging_mh) rdma_dereg_ptr(x->staging, DPU_STAGING_BYTES, x->staging_mh);
            free(x->staging);
            if (x->win_mh) rdma_dereg_ptr(x->win, x->win_size, x->win_mh);
            x->staging = NULL;
            x->staging_mh = x->win_mh = x->win = NULL;
            x->win_size = 0;
        }
        /* The registrations live as long as the communicator does. */
        ctx_release(x);
        if (r != KCCL_SUCCESS) return r;
    }

    r = kccl_comm_exchange_peer_info(comm, recvbuf, size, allgather, allgather_ctx);
    if (r == KCCL_SUCCESS) r = kccl_comm_setup_p2p_channels(comm);
    return r;
}

/* =========================================================================
 * Memory management
 * ========================================================================= */

static kccl_result_t rdma_reg_ptr(void* ptr, size_t len, void** mh) {
    void* rdma = rdma_get();
    *mh = NULL;
    if (!rdma) return KCCL_SUCCESS;
    kccl_result_t r = dpu_rdma_mem_reg(rdma, ptr, len, mh);
    if (r != KCCL_SUCCESS) return r;
    r = region_add(ptr, len);
    if (r != KCCL_SUCCESS) { dpu_rdma_mem_dereg(rdma, *mh); *mh = NULL; }
    return r;
}

static void rdma_dereg_ptr(void* ptr, size_t len, void* mh) {
    void* rdma = rdma_get();
    if (!rdma || !mh) return;
    region_remove(ptr, len);
    dpu_rdma_mem_dereg(rdma, mh);
}

static kccl_result_t rdma_reg(dpu_memory_t* m) {
    return rdma_reg_ptr(m->ptr, m->size, &m->rdma_mh);
}

static void rdma_dereg(dpu_memory_t* m) {
    rdma_dereg_ptr(m->ptr, m->size, m->rdma_mh);
}

#define DPU_HUGE_BYTES     ((size_t)2 << 20)
#define DPU_HUGE_MIN_BYTES ((size_t)64 << 20)

static kccl_result_t dpu_mem_alloc(kccl_memory_t* handle_out,
                                    size_t size, kccl_mem_flags_t flags) {
    dpu_memory_t* m = calloc(1, sizeof(dpu_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;

    (void)flags;
    /* Large buffers on whole 2 MiB pages, so the NIC can map them in
     * huge pages (see dpu_rdma.c, prefer_huge_pages). */
    const int huge = size >= DPU_HUGE_MIN_BYTES && dpu_huge_pages_enabled();
    if (huge && size > SIZE_MAX - (DPU_HUGE_BYTES - 1)) { free(m); return KCCL_ERR_OUT_OF_MEMORY; }
    const size_t bytes = huge ? (size + DPU_HUGE_BYTES - 1) & ~(DPU_HUGE_BYTES - 1) : size;
    if (posix_memalign(&m->ptr, huge ? DPU_HUGE_BYTES : 4096, bytes)) {
        free(m);
        return KCCL_ERR_OUT_OF_MEMORY;
    }
    if (huge) (void)madvise(m->ptr, bytes, MADV_HUGEPAGE);
    memset(m->ptr, 0, bytes);

    m->size = size;
    kccl_result_t r = rdma_reg(m);
    if (r != KCCL_SUCCESS) { free(m->ptr); free(m); return r; }
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_mem_free(kccl_memory_t handle) {
    dpu_memory_t* m = (dpu_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
    rdma_dereg(m);
    free(m->ptr);
    free(m);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_mem_register(kccl_memory_t* handle_out,
                                       void* ptr, size_t size,
                                       kccl_mem_flags_t flags) {
    (void)flags;
    dpu_memory_t* m = calloc(1, sizeof(dpu_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;
    m->ptr           = ptr;
    m->size          = size;
    m->is_registered = 1;
    kccl_result_t r = rdma_reg(m);
    if (r != KCCL_SUCCESS) { free(m); return r; }
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_mem_deregister(kccl_memory_t handle) {
    dpu_memory_t* m = (dpu_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
    rdma_dereg(m);
    free(m);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Channel management
 * ========================================================================= */

static kccl_result_t dpu_channel_create(kccl_channel_t* ch_out,
                                         kccl_comm_t comm,
                                         int peer_rank,
                                         kccl_transport_t transport) {
    dpu_channel_t* ch = calloc(1, sizeof(dpu_channel_t));
    if (!ch) return KCCL_ERR_OUT_OF_MEMORY;
    ch->peer_rank = peer_rank;
    /* signal() credits the sender's slot in the peer's semaphore, but the
     * primitive only receives the destination, so remember who we are. */
    ch->local_rank = kccl_comm_get_rank(comm);
    if (ch->local_rank < 0) ch->local_rank = 0;
    ch->transport = (int)transport;
    /* The transport hint is ignored: with RDMA every peer is reached the same way. */
    if (rdma_get() && !(ch->ctx = ctx_acquire(comm, 1))) {
        free(ch);
        return KCCL_ERR_OUT_OF_MEMORY;
    }

    *ch_out = (kccl_channel_t)ch;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_channel_destroy(kccl_channel_t ch) {
    dpu_channel_t* c = (dpu_channel_t*)ch;
    if (!c) return KCCL_ERR_INVALID_ARGUMENT;
    ctx_release(c->ctx);
    free(c);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Semaphore management
 * ========================================================================= */

static kccl_result_t dpu_sem_create(kccl_semaphore_t* sem_out,
                                     kccl_comm_t comm) {
    dpu_semaphore_t* s = calloc(1, sizeof(dpu_semaphore_t));
    if (!s) return KCCL_ERR_OUT_OF_MEMORY;
    for (int i = 0; i < DPU_SEM_MAX_RANKS; i++) atomic_init(&s->count[i], 0);
    if (comm && rdma_get() && !(s->ctx = ctx_acquire(comm, 1))) {
        free(s);
        return KCCL_ERR_OUT_OF_MEMORY;
    }
    *sem_out = (kccl_semaphore_t)s;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_sem_destroy(kccl_semaphore_t sem) {
    dpu_semaphore_t* s = (dpu_semaphore_t*)sem;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;
    ctx_release(s->ctx);
    free(s);
    return KCCL_SUCCESS;
}

/* The bootstrapped context behind a channel or own semaphore, or NULL to
 * use the CPU fallback. */
static dpu_comm_ctx_t* net_ctx(dpu_comm_ctx_t* x) {
    return x && x->rcomm ? x : NULL;
}

static kccl_result_t dpu_sem_get_value(kccl_semaphore_t sem, uint64_t* val) {
    dpu_semaphore_t* s = (dpu_semaphore_t*)sem;
    if (!s || !val) return KCCL_ERR_INVALID_ARGUMENT;
    dpu_comm_ctx_t* x = net_ctx(s->ctx);
    if (x) {
        kccl_comm_info_t info;
        kccl_result_t r = kccl_comm_get_info(x->comm, &info);
        uint64_t sum = 0;
        for (int p = 0; r == KCCL_SUCCESS && p < info.nranks; p++) {
            uint64_t n = 0;
            if (p != info.rank) r = dpu_rdma_signal_count(x->rcomm, p, &n);
            sum += n;
        }
        *val = sum;
        return r;
    }
    /* Total signals received from every source: the counter is per-source,
     * so there is no single "the" value. */
    uint64_t sum = 0;
    for (int i = 0; i < DPU_SEM_MAX_RANKS; i++)
        sum += (uint64_t)atomic_load_explicit(&s->count[i], memory_order_acquire);
    *val = sum;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * RDMA data path
 * ========================================================================= */

/* Wait until no write still reads staging slot i. */
static kccl_result_t slot_free(dpu_comm_ctx_t* x, int i) {
    if (!x->slot_peer[i]) return KCCL_SUCCESS;
    kccl_result_t r = dpu_rdma_wait_mark(x->rcomm, x->slot_peer[i] - 1, &x->slot_mark[i]);
    if (r == KCCL_SUCCESS) x->slot_peer[i] = 0;
    return r;
}

static kccl_result_t staging_idle(dpu_comm_ctx_t* x) {
    kccl_result_t r = KCCL_SUCCESS;
    for (int i = 0; i < DPU_STAGING_SLOTS && r == KCCL_SUCCESS; i++) r = slot_free(x, i);
    return r;
}

/* Unregistered sources are copied through the staging slots in turn and
 * written from there; a slot waits only for the write that last read it. */
static kccl_result_t net_put(dpu_comm_ctx_t* x, int peer,
                             const char* src, char* dst, size_t size) {
    if (region_contains(src, size)) return dpu_rdma_put(x->rcomm, peer, src, dst, size);
    for (size_t off = 0; off < size; ) {
        const size_t n = size - off < DPU_STAGING_SLOT ? size - off : DPU_STAGING_SLOT;
        const int i = x->next_slot;
        kccl_result_t r = slot_free(x, i);
        if (r != KCCL_SUCCESS) return r;
        x->next_slot = (i + 1) % DPU_STAGING_SLOTS;
        char* buf = x->staging + (size_t)i * DPU_STAGING_SLOT;
        memcpy(buf, src + off, n);
        dpu_rdma_mark_t before, after;
        dpu_rdma_mark(x->rcomm, peer, &before);
        r = dpu_rdma_put_part(x->rcomm, peer, buf, dst + off, n, off);
        dpu_rdma_mark(x->rcomm, peer, &after);
        int posted = 0;
        for (int k = 0; k < DPU_RDMA_MAX_RAILS; k++) {
            if (after.posted[k] == before.posted[k]) after.posted[k] = 0;
            posted |= after.posted[k] != 0;
        }
        /* Only a slot some WR reads from has to be waited for. */
        x->slot_peer[i] = posted ? peer + 1 : 0;
        x->slot_mark[i] = after;
        if (r != KCCL_SUCCESS) return r;
        off += n;
    }
    return KCCL_SUCCESS;
}

static kccl_result_t net_get(dpu_comm_ctx_t* x, int peer,
                             char* dst, const char* src, size_t size) {
    if (region_contains(dst, size)) return dpu_rdma_get(x->rcomm, peer, dst, src, size);
    kccl_result_t ri = staging_idle(x);
    if (ri != KCCL_SUCCESS) return ri;
    for (size_t off = 0; off < size; off += DPU_STAGING_BYTES) {
        const size_t n = size - off < DPU_STAGING_BYTES ? size - off : DPU_STAGING_BYTES;
        kccl_result_t r = dpu_rdma_get(x->rcomm, peer, x->staging, src + off, n);
        if (r != KCCL_SUCCESS) return r;
        memcpy(dst + off, x->staging, n);
    }
    return KCCL_SUCCESS;
}

static kccl_result_t net_wait(dpu_comm_ctx_t* x, int src,
                              uint64_t expected, uint64_t timeout_us) {
    struct timespec t0, tn;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        uint64_t cur = 0;
        kccl_result_t r = dpu_rdma_signal_count(x->rcomm, src, &cur);
        if (r != KCCL_SUCCESS) return r;
        if (cur >= expected) return KCCL_SUCCESS;
        if (timeout_us > 0) {
            clock_gettime(CLOCK_MONOTONIC, &tn);
            int64_t el_ns = (int64_t)(tn.tv_sec - t0.tv_sec) * 1000000000LL
                          + (int64_t)tn.tv_nsec - (int64_t)t0.tv_nsec;
            if (el_ns > 0 && (uint64_t)(el_ns / 1000LL) >= timeout_us) {
                fprintf(stderr, "[KCCL:dpu] wait timeout: src=%d expected=%llu got=%llu\n",
                        src, (unsigned long long)expected, (unsigned long long)cur);
                dpu_rdma_dump(x->rcomm, src);
                return KCCL_ERR_TIMEOUT;
            }
        }
    }
}

/* =========================================================================
 * 8 Primitives
 * ========================================================================= */

static kccl_result_t dpu_put(kccl_channel_t channel,
                              int dst_rank,
                              kccl_buffer_t* local_buf,
                              kccl_buffer_t* remote_buf,
                              size_t size,
                              kccl_stream_t stream) {
    (void)dst_rank;
    if (!local_buf || !local_buf->ptr || size == 0)
        return KCCL_ERR_INVALID_ARGUMENT;
    dpu_comm_ctx_t* x = net_ctx(channel ? ((dpu_channel_t*)channel)->ctx : NULL);
    if (x) {
        if (!remote_buf || !remote_buf->ptr) return KCCL_ERR_INVALID_ARGUMENT;
        return net_put(x, dst_rank, local_buf->ptr, remote_buf->ptr, size);
    }

    (void)channel; (void)stream;
    if (remote_buf && remote_buf->ptr && remote_buf->ptr != local_buf->ptr)
        memcpy(remote_buf->ptr, local_buf->ptr, size);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_get(kccl_channel_t channel,
                              int src_rank,
                              kccl_buffer_t* local_buf,
                              kccl_buffer_t* remote_buf,
                              size_t size,
                              kccl_stream_t stream) {
    (void)src_rank;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    dpu_comm_ctx_t* x = net_ctx(channel ? ((dpu_channel_t*)channel)->ctx : NULL);
    if (x) return net_get(x, src_rank, local_buf->ptr, remote_buf->ptr, size);

    (void)channel; (void)stream;
    memcpy(local_buf->ptr, remote_buf->ptr, size);
    return KCCL_SUCCESS;
}

static kccl_result_t signal_impl(kccl_channel_t channel, int dst_rank,
                                 kccl_semaphore_t sem, int post_only) {
    if (!sem) return KCCL_ERR_INVALID_ARGUMENT;
    dpu_semaphore_t* s  = (dpu_semaphore_t*)sem;
    dpu_channel_t*   ch = (dpu_channel_t*)channel;
    /* The sender's rank lives on the channel; without it the signal would
     * credit the wrong slot and the peer's wait would never complete. */
    if (!ch) {
        fprintf(stderr, "[KCCL:dpu] signal to rank %d without a channel; "
                        "call kccl_comm_setup_p2p_channels() first\n", dst_rank);
        return KCCL_ERR_NOT_INITIALIZED;
    }
    /* sem is the peer's handle, opaque once bootstrapped across processes. */
    if (net_ctx(ch->ctx))
        return post_only ? dpu_rdma_signal_post(ch->ctx->rcomm, dst_rank)
                         : dpu_rdma_signal(ch->ctx->rcomm, dst_rank);

    /* Credit our own slot in the receiver's semaphore, so the receiver can
     * tell this signal apart from one sent by a different peer in the same
     * step. */
    int me = (ch->local_rank >= 0 && ch->local_rank < DPU_SEM_MAX_RANKS)
             ? ch->local_rank : 0;
    atomic_fetch_add_explicit(&s->count[me], 1, memory_order_release);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_signal(kccl_channel_t channel, int dst_rank,
                                kccl_semaphore_t sem, kccl_stream_t stream) {
    (void)stream;
    return signal_impl(channel, dst_rank, sem, 0);
}

static kccl_result_t dpu_signal_post(kccl_channel_t channel, int dst_rank,
                                     kccl_semaphore_t sem, kccl_stream_t stream) {
    (void)stream;
    return signal_impl(channel, dst_rank, sem, 1);
}

static kccl_result_t dpu_flush(kccl_channel_t channel, int dst_rank) {
    dpu_comm_ctx_t* x = net_ctx(channel ? ((dpu_channel_t*)channel)->ctx : NULL);
    return x ? dpu_rdma_flush(x->rcomm, dst_rank) : KCCL_SUCCESS;
}

static kccl_result_t dpu_wait(kccl_channel_t channel,
                               int src_rank,
                               kccl_semaphore_t sem,
                               uint64_t expected,
                               uint64_t timeout_us,
                               kccl_stream_t stream) {
    (void)channel; (void)stream;
    if (!sem) return KCCL_ERR_INVALID_ARGUMENT;
    dpu_semaphore_t* s = (dpu_semaphore_t*)sem;
    dpu_comm_ctx_t* x = net_ctx(s->ctx);
    if (x) return net_wait(x, src_rank, expected, timeout_us);

    /* Only count signals from the peer we are actually waiting on. */
    const int src = (src_rank >= 0 && src_rank < DPU_SEM_MAX_RANKS) ? src_rank : 0;
    struct timespec t0, tn;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        uint64_t cur = (uint64_t)atomic_load_explicit(&s->count[src],
                                                       memory_order_acquire);
        if (cur >= expected) return KCCL_SUCCESS;
        if (timeout_us > 0) {
            clock_gettime(CLOCK_MONOTONIC, &tn);
            /* Signed, then clamped: tv_nsec is not monotone across a second
             * boundary, and computing that difference unsigned wraps it into
             * an immediate false timeout.  Same fix as cpu_wait(); see the
             * longer note there. */
            int64_t el_ns = (int64_t)(tn.tv_sec - t0.tv_sec) * 1000000000LL
                          + (int64_t)tn.tv_nsec - (int64_t)t0.tv_nsec;
            if (el_ns < 0) el_ns = 0;
            if ((uint64_t)(el_ns / 1000LL) >= timeout_us) {
                fprintf(stderr,
                        "[KCCL:dpu] wait timeout: src=%d expected=%llu got=%llu\n",
                        src, (unsigned long long)expected, (unsigned long long)cur);
                return KCCL_ERR_TIMEOUT;
            }
        }
        sched_yield();
    }
}

static kccl_result_t dpu_read(kccl_channel_t channel,
                               int src_rank,
                               kccl_buffer_t* local_buf,
                               kccl_buffer_t* remote_buf,
                               size_t offset, size_t size,
                               kccl_stream_t stream) {
    (void)channel; (void)src_rank; (void)stream;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size) return KCCL_ERR_INVALID_ARGUMENT;
    dpu_comm_ctx_t* x = net_ctx(channel ? ((dpu_channel_t*)channel)->ctx : NULL);
    if (x) return net_get(x, src_rank, local_buf->ptr,
                          (char*)remote_buf->ptr + offset, size);

    memcpy(local_buf->ptr, (char*)remote_buf->ptr + offset, size);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_write(kccl_channel_t channel,
                                int dst_rank,
                                kccl_buffer_t* local_buf,
                                kccl_buffer_t* remote_buf,
                                size_t offset, size_t size,
                                kccl_stream_t stream) {
    (void)channel; (void)dst_rank; (void)stream;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size) return KCCL_ERR_INVALID_ARGUMENT;
    dpu_comm_ctx_t* x = net_ctx(channel ? ((dpu_channel_t*)channel)->ctx : NULL);
    if (x) return net_put(x, dst_rank, local_buf->ptr,
                          (char*)remote_buf->ptr + offset, size);

    memcpy((char*)remote_buf->ptr + offset, local_buf->ptr, size);
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_reduce(kccl_channel_t channel,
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
    /* A peer's buffer is not addressable here once ranks span processes. */
    if (net_ctx(channel ? ((dpu_channel_t*)channel)->ctx : NULL))
        return KCCL_ERR_NOT_SUPPORTED;

    (void)stream;
    /* CPU scalar fallback */
#define _REDUCE(T)                                                         \
    do {                                                                   \
        T* d = (T*)dst_buf->ptr; const T* s = (const T*)src_buf->ptr;    \
        switch (op) {                                                      \
            case KCCL_REDUCE_SUM:  for(size_t i=0;i<count;i++) d[i]+=s[i]; break; \
            case KCCL_REDUCE_PROD: for(size_t i=0;i<count;i++) d[i]*=s[i]; break; \
            case KCCL_REDUCE_MAX:  for(size_t i=0;i<count;i++) if(s[i]>d[i]) d[i]=s[i]; break; \
            case KCCL_REDUCE_MIN:  for(size_t i=0;i<count;i++) if(s[i]<d[i]) d[i]=s[i]; break; \
            case KCCL_REDUCE_AVG:  for(size_t i=0;i<count;i++) d[i]+=s[i]; break; \
            default: return KCCL_ERR_NOT_SUPPORTED;                       \
        }                                                                  \
    } while(0)

    switch (dtype) {
        case KCCL_DTYPE_INT8:    _REDUCE(int8_t);   break;
        case KCCL_DTYPE_INT32:   _REDUCE(int32_t);  break;
        case KCCL_DTYPE_INT64:   _REDUCE(int64_t);  break;
        case KCCL_DTYPE_FLOAT32: _REDUCE(float);    break;
        case KCCL_DTYPE_FLOAT64: _REDUCE(double);   break;
        default: return KCCL_ERR_NOT_SUPPORTED;
    }
#undef _REDUCE
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_broadcast(kccl_channel_t channel,
                                    int root_rank,
                                    kccl_buffer_t* buf,
                                    size_t count,
                                    kccl_dtype_t dtype,
                                    kccl_stream_t stream) {
    /* The L3 algorithm handles the routing; the plugin only performs a
     * single per-channel transfer. */
    (void)root_rank;
    if (!buf || !buf->ptr) return KCCL_ERR_INVALID_ARGUMENT;
    /* kccl_broadcast() is built from put/signal/wait; this primitive has no
     * RDMA form. */
    if (net_ctx(channel ? ((dpu_channel_t*)channel)->ctx : NULL))
        return KCCL_ERR_NOT_SUPPORTED;
    size_t nbytes = count * kccl_dtype_size(dtype);
    (void)channel; (void)nbytes; (void)stream;
    return KCCL_SUCCESS;
}

static kccl_result_t dpu_stream_sync(kccl_stream_t stream) {
    (void)stream;
    return KCCL_SUCCESS;
}

/* =========================================================================
 * Plugin registration
 * ========================================================================= */

static kccl_plugin_ops_t dpu_plugin_ops = {
    .name        = "dpu",
    .version     = KCCL_VERSION_STRING,
    .device_type = KCCL_DEVICE_KDPU,

    .init        = dpu_init,
    .finalize    = dpu_finalize,

    .mem_alloc      = dpu_mem_alloc,
    .mem_free       = dpu_mem_free,
    .mem_register   = dpu_mem_register,
    .mem_deregister = dpu_mem_deregister,

    .channel_create  = dpu_channel_create,
    .channel_destroy = dpu_channel_destroy,

    .put       = dpu_put,
    .get       = dpu_get,
    .signal    = dpu_signal,
    .wait      = dpu_wait,
    .read      = dpu_read,
    .write     = dpu_write,
    .reduce    = dpu_reduce,
    .broadcast = dpu_broadcast,

    .stream_sync = dpu_stream_sync,

    .sem_create    = dpu_sem_create,
    .sem_destroy   = dpu_sem_destroy,
    .sem_get_value = dpu_sem_get_value,
};

static const kccl_plugin_ext_t dpu_plugin_ext = {
    .size        = sizeof(kccl_plugin_ext_t),
    .signal_post = dpu_signal_post,
    .flush       = dpu_flush,
};

kccl_plugin_ops_t* kccl_plugin_register(void) {
    return &dpu_plugin_ops;
}

const kccl_plugin_ext_t* kccl_plugin_ext(void) {
    return &dpu_plugin_ext;
}
