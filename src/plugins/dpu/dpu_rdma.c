/**
 * KCCL - Korean Collective Communication Library
 *
 * dpu_rdma.c - RDMA (RoCE v2) transport of the K-DPU plugin
 *
 * RC transport over libibverbs for any NIC or DPU with a verbs provider
 * (e.g. MangoBoost RoCE AI, NVIDIA BlueField-3 and ConnectX-7).  Device
 * differences are handled by what the device reports, never by vendor.
 *
 * Options ("key=value,..."; each falls back to the environment):
 *   dev=<name>[:<port>][+...]   KCCL_DPU_IB_DEV      RDMA devices (rails)
 *   gid=<n>                     KCCL_DPU_GID_INDEX   GID table index
 *
 * Several devices (KCCL_DPU_IB_DEV also takes them comma-separated) are
 * used together as rails: puts are striped across them, and every rank
 * must list the same number, in the order that pairs them across hosts.
 *
 * Connection tuning (environment):
 *   KCCL_DPU_TC, KCCL_DPU_SL          traffic class and service level (0)
 *   KCCL_DPU_IB_TIMEOUT               local ACK timeout exponent (16)
 *   KCCL_DPU_IB_RETRY_CNT             transport retries (7)
 *   KCCL_DPU_RECV_DEPTH               receive WRs posted per peer (512)
 *   KCCL_DPU_SEND_TIMEOUT_MS          give up on a completion after (20000)
 *   KCCL_DPU_WR_BYTES                 largest RDMA write per WR (262144)
 *
 * signal() is an RDMA_WRITE_WITH_IMM carrying the sender's rank on the same
 * QP as the data, so its arrival at the peer implies the earlier writes have
 * landed.  Atomics are not used: not every RoCE NIC supports them.  Signals
 * and fences write one byte into the peer's scratch byte rather than zero
 * bytes: some NICs can stall a QP that retransmits a zero-length write.
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <endian.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>

#include <infiniband/verbs.h>

#include "dpu_rdma.h"

typedef struct {
    char*          base;
    size_t         len;
    struct ibv_mr* mr;
} dr_mr_slot_t;

typedef struct {
    struct ibv_context* ctx;
    struct ibv_pd*      pd;
    char                dev_name[IBV_SYSFS_NAME_MAX];
    int                 port;
    int                 gid_index;
    union ibv_gid       gid;
    enum ibv_mtu        active_mtu;

    pthread_mutex_t     mr_lock;
    dr_mr_slot_t*    mrs;
    int                 nmrs;
    int                 cap_mrs;

    pthread_mutex_t     comm_lock;     /* comms, for routing async events */
    struct dr_comm*  comms;
    pthread_mutex_t     async_lock;    /* one thread drains the event queue */
    int                 device_fatal;  /* atomic */
} dr_ctx_t;

/* Whole string is a non-negative decimal int. */
static int parse_uint(const char* s, int* out) {
    char* end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v < 0 || v > INT_MAX) return 0;
    *out = (int)v;
    return 1;
}

/* Split "<name>[:<port>]" into name and port (port left alone if absent). */
static kccl_result_t parse_dev(const char* s, char* name, size_t name_len, int* port) {
    snprintf(name, name_len, "%s", s);
    char* colon = strchr(name, ':');
    if (!colon) return KCCL_SUCCESS;
    *colon = '\0';
    if (!name[0] || !parse_uint(colon + 1, port) || *port == 0) {
        fprintf(stderr, "[KCCL:dpu] rdma: bad device \"%s\"; expected <name>[:<port>]\n", s);
        return KCCL_ERR_INVALID_ARGUMENT;
    }
    return KCCL_SUCCESS;
}

static kccl_result_t parse_options(const char* options, char* devs,
                                   size_t devs_len, int* gid_index) {
    if (!options) return KCCL_SUCCESS;
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", options);
    char* save = NULL;
    for (char* kv = strtok_r(buf, ",", &save); kv; kv = strtok_r(NULL, ",", &save)) {
        char* eq = strchr(kv, '=');
        if (!eq) goto bad;
        *eq = '\0';
        const char* v = eq + 1;
        if (strcmp(kv, "dev") == 0) {
            snprintf(devs, devs_len, "%s", v);
        } else if (strcmp(kv, "gid") == 0) {
            if (!parse_uint(v, gid_index)) goto bad;
        } else {
            goto bad;
        }
        continue;
bad:
        fprintf(stderr, "[KCCL:dpu] rdma: bad option '%s' in \"%s\"\n", kv, options);
        return KCCL_ERR_INVALID_ARGUMENT;
    }
    return KCCL_SUCCESS;
}

/* The port KCCL_DPU_IB_DEV gives `name`, for a device the options name
 * without one. */
static kccl_result_t env_port(const char* env, const char* name, int* port) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", env);
    char* save = NULL;
    for (char* tok = strtok_r(buf, "+,", &save); tok; tok = strtok_r(NULL, "+,", &save)) {
        char env_name[IBV_SYSFS_NAME_MAX];
        int  p = -1;
        if (parse_dev(tok, env_name, sizeof(env_name), &p) != KCCL_SUCCESS)
            return KCCL_ERR_INVALID_ARGUMENT;
        if (strcmp(env_name, name) == 0) {
            *port = p;
            break;
        }
    }
    return KCCL_SUCCESS;
}

static int port_is_active_roce(struct ibv_context* ctx, int port) {
    struct ibv_port_attr pa;
    if (ibv_query_port(ctx, (uint8_t)port, &pa)) return 0;
    return pa.state == IBV_PORT_ACTIVE &&
           pa.link_layer == IBV_LINK_LAYER_ETHERNET;
}

static int first_active_roce_port(struct ibv_context* ctx) {
    struct ibv_device_attr da;
    if (ibv_query_device(ctx, &da)) return -1;
    for (int p = 1; p <= da.phys_port_cnt; p++)
        if (port_is_active_roce(ctx, p)) return p;
    return -1;
}

static int gid_is_ipv4_routable(const union ibv_gid* g) {
    static const uint8_t v4_prefix[12] = { 0,0,0,0, 0,0,0,0, 0,0,0xff,0xff };
    if (memcmp(g->raw, v4_prefix, sizeof(v4_prefix)) != 0) return 0;
    /* An all-zero IPv4 address is an unpopulated entry. */
    return g->raw[12] | g->raw[13] | g->raw[14] | g->raw[15];
}

/* First RoCE v2 GID carrying a non-zero IPv4-mapped address.  This skips
 * RoCE v1 entries and the fe80:: link-local entries, which do not route
 * across a switch. */
static int pick_gid(struct ibv_context* ctx, int port, int tbl_len) {
    for (int i = 0; i < tbl_len; i++) {
        struct ibv_gid_entry e;
        if (ibv_query_gid_ex(ctx, (uint32_t)port, (uint32_t)i, &e, 0)) continue;
        if (e.gid_type != IBV_GID_TYPE_ROCE_V2) continue;
        if (gid_is_ipv4_routable(&e.gid)) return i;
    }
    return -1;
}

static void rail_close(dr_ctx_t* v) {
    if (!v) return;
    for (int i = 0; i < v->nmrs; i++) {
        fprintf(stderr, "[KCCL:dpu] rdma: MR %p (%zu bytes) still registered "
                        "at shutdown\n", (void*)v->mrs[i].base, v->mrs[i].len);
        ibv_dereg_mr(v->mrs[i].mr);
    }
    free(v->mrs);
    if (v->pd)  ibv_dealloc_pd(v->pd);
    if (v->ctx) ibv_close_device(v->ctx);
    pthread_mutex_destroy(&v->mr_lock);
    pthread_mutex_destroy(&v->comm_lock);
    pthread_mutex_destroy(&v->async_lock);
    free(v);
}

static kccl_result_t open_device(dr_ctx_t* v, const char* name, int port) {
    int ndev = 0;
    struct ibv_device** list = ibv_get_device_list(&ndev);
    if (!list || ndev == 0) {
        fprintf(stderr, "[KCCL:dpu] rdma: no RDMA device found\n");
        if (list) ibv_free_device_list(list);
        return KCCL_ERR_NOT_SUPPORTED;
    }
    for (int i = 0; i < ndev && !v->ctx; i++) {
        if (name[0] && strcmp(ibv_get_device_name(list[i]), name) != 0) continue;
        struct ibv_context* ctx = ibv_open_device(list[i]);
        if (!ctx) continue;
        int p = port > 0 ? port : first_active_roce_port(ctx);
        /* A named device is used as given so that a bad port is reported by
         * the caller; an unnamed search moves on to the next device. */
        if (!name[0] && (p <= 0 || !port_is_active_roce(ctx, p))) {
            ibv_close_device(ctx);
            continue;
        }
        v->ctx  = ctx;
        v->port = p;
        snprintf(v->dev_name, sizeof(v->dev_name), "%s",
                 ibv_get_device_name(list[i]));
    }
    ibv_free_device_list(list);
    if (!v->ctx) {
        fprintf(stderr, "[KCCL:dpu] rdma: %s%s not found or not openable\n",
                name[0] ? "device " : "no device with an active RoCE port",
                name);
        return KCCL_ERR_NOT_SUPPORTED;
    }
    return KCCL_SUCCESS;
}

static kccl_result_t select_port_and_gid(dr_ctx_t* v, int gid_index) {
    struct ibv_port_attr pa;
    if (v->port <= 0 || ibv_query_port(v->ctx, (uint8_t)v->port, &pa)) {
        fprintf(stderr, "[KCCL:dpu] rdma: %s has no usable port %d\n",
                v->dev_name, v->port);
        return KCCL_ERR_INVALID_ARGUMENT;
    }
    if (pa.link_layer != IBV_LINK_LAYER_ETHERNET) {
        fprintf(stderr, "[KCCL:dpu] rdma: %s port %d is not RoCE; native "
                        "InfiniBand is not supported\n", v->dev_name, v->port);
        return KCCL_ERR_NOT_SUPPORTED;
    }
    if (pa.state != IBV_PORT_ACTIVE) {
        fprintf(stderr, "[KCCL:dpu] rdma: %s port %d is not active\n",
                v->dev_name, v->port);
        return KCCL_ERR_TRANSPORT;
    }
    v->active_mtu = pa.active_mtu;

    if (gid_index < 0) {
        const char* s = getenv("KCCL_DPU_GID_INDEX");
        if (s && *s) {
            if (!parse_uint(s, &gid_index)) {
                fprintf(stderr, "[KCCL:dpu] rdma: bad KCCL_DPU_GID_INDEX \"%s\"\n", s);
                return KCCL_ERR_INVALID_ARGUMENT;
            }
        } else {
            gid_index = pick_gid(v->ctx, v->port, pa.gid_tbl_len);
        }
    }
    struct ibv_gid_entry ge;
    static const union ibv_gid zero_gid;
    if (gid_index < 0 || gid_index >= pa.gid_tbl_len ||
        ibv_query_gid_ex(v->ctx, (uint32_t)v->port, (uint32_t)gid_index, &ge, 0) ||
        memcmp(&ge.gid, &zero_gid, sizeof(zero_gid)) == 0) {
        if (gid_index < 0)
            fprintf(stderr, "[KCCL:dpu] rdma: %s port %d has no RoCE v2 IPv4 GID; "
                            "set KCCL_DPU_GID_INDEX\n", v->dev_name, v->port);
        else
            fprintf(stderr, "[KCCL:dpu] rdma: %s port %d has no GID at index %d\n",
                    v->dev_name, v->port, gid_index);
        return KCCL_ERR_INVALID_ARGUMENT;
    }
    v->gid       = ge.gid;
    v->gid_index = gid_index;
    return KCCL_SUCCESS;
}

/* Parse a sysfs cpulist ("0-3,8,10-11") into set. */
static int read_cpulist(const char* path, cpu_set_t* set) {
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    char buf[4096];
    const int ok = fgets(buf, sizeof(buf), f) != NULL;
    fclose(f);
    if (!ok) return 0;
    CPU_ZERO(set);
    for (char* p = buf; *p && *p != '\n'; ) {
        char* end;
        long lo = strtol(p, &end, 10), hi = lo;
        if (end == p) return 0;
        if (*end == '-') hi = strtol(end + 1, &end, 10);
        for (long c = lo; c <= hi && c < CPU_SETSIZE; c++) CPU_SET((int)c, set);
        p = *end == ',' ? end + 1 : end;
    }
    return 1;
}

/* Warn when this thread may not run on the device's NUMA node: every
 * transfer would then cross the inter-socket link. */
static void check_numa(const dr_ctx_t* v) {
    char path[256];
    snprintf(path, sizeof(path), "/sys/class/infiniband/%s/device/numa_node",
             v->dev_name);
    FILE* f = fopen(path, "r");
    int node = -1;
    if (f) {
        if (fscanf(f, "%d", &node) != 1) node = -1;
        fclose(f);
    }
    cpu_set_t near, allowed;
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    if (node < 0 || !read_cpulist(path, &near) ||
        sched_getaffinity(0, sizeof(allowed), &allowed))
        return;
    CPU_AND(&near, &near, &allowed);
    if (CPU_COUNT(&near) == 0)
        fprintf(stderr, "[KCCL:dpu] rdma: %s is on NUMA node %d, but this process "
                        "may not run there; bind it to that node (e.g. numactl "
                        "--cpunodebind=%d --membind=%d)\n",
                v->dev_name, node, node, node);
}

static kccl_result_t rail_open(const char* name, int port, int gid_index,
                               dr_ctx_t** out) {
    kccl_result_t r;
    dr_ctx_t* v = calloc(1, sizeof(*v));
    if (!v) return KCCL_ERR_OUT_OF_MEMORY;
    pthread_mutex_init(&v->mr_lock, NULL);
    pthread_mutex_init(&v->comm_lock, NULL);
    pthread_mutex_init(&v->async_lock, NULL);

    r = open_device(v, name, port);
    if (r == KCCL_SUCCESS) r = select_port_and_gid(v, gid_index);
    if (r == KCCL_SUCCESS) {
        /* Async events are drained from the progress loops, never waited for. */
        int fl = fcntl(v->ctx->async_fd, F_GETFL);
        if (fl < 0 || fcntl(v->ctx->async_fd, F_SETFL, fl | O_NONBLOCK) < 0) {
            fprintf(stderr, "[KCCL:dpu] rdma: cannot make the async event fd "
                            "non-blocking: %s\n", strerror(errno));
            r = KCCL_ERR_TRANSPORT;
        }
    }
    if (r == KCCL_SUCCESS) {
        v->pd = ibv_alloc_pd(v->ctx);
        if (!v->pd) {
            fprintf(stderr, "[KCCL:dpu] rdma: ibv_alloc_pd failed: %s\n",
                    strerror(errno));
            r = KCCL_ERR_TRANSPORT;
        }
    }
    if (r != KCCL_SUCCESS) {
        rail_close(v);
        return r;
    }

    char gid_str[INET6_ADDRSTRLEN];
    inet_ntop(AF_INET6, v->gid.raw, gid_str, sizeof(gid_str));
    fprintf(stderr, "[KCCL:dpu] rdma: %s port %d gid[%d]=%s mtu=%d\n",
            v->dev_name, v->port, v->gid_index, gid_str, 128 << v->active_mtu);
    check_numa(v);
    *out = v;
    return KCCL_SUCCESS;
}

#define DR_MAX_RAILS 4

typedef struct {
    int       nrails;
    dr_ctx_t* rail[DR_MAX_RAILS];
} dr_set_t;

/* A registration on every rail. */
typedef struct {
    int            nrails;
    struct ibv_mr* mr[DR_MAX_RAILS];
} dr_mh_t;

void dpu_rdma_close(void* vset) {
    dr_set_t* set = vset;
    if (!set) return;
    for (int i = 0; i < set->nrails; i++) rail_close(set->rail[i]);
    free(set);
}

kccl_result_t dpu_rdma_open(const char* options, void** vset) {
    char devs[256] = "";
    int  gid_index = -1;
    kccl_result_t r = parse_options(options, devs, sizeof(devs), &gid_index);
    if (r != KCCL_SUCCESS) return r;
    const char* env = getenv("KCCL_DPU_IB_DEV");
    const int from_options = devs[0] != '\0';
    if (!from_options && env) snprintf(devs, sizeof(devs), "%s", env);

    dr_set_t* set = calloc(1, sizeof(*set));
    if (!set) return KCCL_ERR_OUT_OF_MEMORY;
    char* save = NULL;
    char* tok = strtok_r(devs, "+,", &save);
    do {
        char name[IBV_SYSFS_NAME_MAX] = "";
        int  port = -1;
        if (set->nrails == DR_MAX_RAILS) {
            fprintf(stderr, "[KCCL:dpu] rdma: at most %d devices\n", DR_MAX_RAILS);
            r = KCCL_ERR_INVALID_ARGUMENT;
        } else if (tok) {
            r = parse_dev(tok, name, sizeof(name), &port);
            if (r == KCCL_SUCCESS && from_options && port <= 0 && env)
                r = env_port(env, name, &port);
        }
        if (r == KCCL_SUCCESS)
            r = rail_open(name, port, gid_index, &set->rail[set->nrails]);
        if (r != KCCL_SUCCESS) {
            dpu_rdma_close(set);
            return r;
        }
        set->nrails++;
    } while (tok && (tok = strtok_r(NULL, "+,", &save)));
    *vset = set;
    return KCCL_SUCCESS;
}

static kccl_result_t rail_mem_reg(dr_ctx_t* v, void* ptr, size_t size,
                                  struct ibv_mr** out) {
    pthread_mutex_lock(&v->mr_lock);
    if (v->nmrs == v->cap_mrs) {
        int cap = v->cap_mrs ? v->cap_mrs * 2 : 16;
        dr_mr_slot_t* n = realloc(v->mrs, (size_t)cap * sizeof(*n));
        if (!n) {
            pthread_mutex_unlock(&v->mr_lock);
            return KCCL_ERR_OUT_OF_MEMORY;
        }
        v->mrs = n;
        v->cap_mrs = cap;
    }
    struct ibv_mr* mr = ibv_reg_mr(v->pd, ptr, size,
                                   IBV_ACCESS_LOCAL_WRITE |
                                   IBV_ACCESS_REMOTE_WRITE |
                                   IBV_ACCESS_REMOTE_READ);
    if (!mr) {
        fprintf(stderr, "[KCCL:dpu] rdma: ibv_reg_mr(%p, %zu) failed: %s\n",
                ptr, size, strerror(errno));
        pthread_mutex_unlock(&v->mr_lock);
        return KCCL_ERR_TRANSPORT;
    }
    v->mrs[v->nmrs++] = (dr_mr_slot_t){ (char*)ptr, size, mr };
    pthread_mutex_unlock(&v->mr_lock);
    *out = mr;
    return KCCL_SUCCESS;
}

static void rail_mem_dereg(dr_ctx_t* v, struct ibv_mr* mh) {
    if (!mh) return;
    pthread_mutex_lock(&v->mr_lock);
    for (int i = 0; i < v->nmrs; i++) {
        if (v->mrs[i].mr == mh) {
            ibv_dereg_mr(v->mrs[i].mr);
            v->mrs[i] = v->mrs[--v->nmrs];
            break;
        }
    }
    pthread_mutex_unlock(&v->mr_lock);
}

/* Kernel page size of the mapping that holds ptr, from /proc/self/smaps;
 * 0 if unknown.  Transparent huge pages still report 4 KiB here. */
static size_t mapping_page_size(const void* ptr) {
    FILE* f = fopen("/proc/self/smaps", "r");
    if (!f) return 0;
    char* line = NULL;
    size_t cap = 0;
    int in_vma = 0;
    size_t kb = 0;
    while (getline(&line, &cap, f) > 0) {
        unsigned long lo, hi;
        if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2) {
            if (in_vma) break;
            in_vma = (uintptr_t)ptr >= lo && (uintptr_t)ptr < hi;
        } else if (in_vma && sscanf(line, "KernelPageSize: %zu kB", &kb) == 1) {
            break;
        }
    }
    free(line);
    fclose(f);
    return kb * 1024;
}

typedef struct {
    size_t page;       /* smallest KernelPageSize; THP reports 4 KiB; 0 if unknown */
    int    nohuge;     /* some mapping has VmFlags nh (MADV_NOHUGEPAGE) */
    int    huge;       /* AnonHugePages of each mapping could cover the range */
    int    swapped;    /* some mapping has pages in swap */
} dr_mapping_t;

/* The mappings that [ptr, ptr + size) overlaps, from /proc/self/smaps. */
static dr_mapping_t mapping_info(const void* ptr, size_t size) {
    dr_mapping_t m = { 0, 0, 1, 0 };
    FILE* f = fopen("/proc/self/smaps", "r");
    if (!f) { m.huge = 0; return m; }
    const uintptr_t a = (uintptr_t)ptr, b = a + size;
    char* line = NULL;
    size_t cap = 0, kb, part = 0;
    int in = 0, seen = 0;
    while (getline(&line, &cap, f) > 0) {
        unsigned long lo, hi;
        if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2) {
            in = lo < b && hi > a;
            part = (hi < b ? hi : b) - (lo > a ? lo : a);
            seen |= in;
        } else if (!in) {
            continue;
        } else if (sscanf(line, "KernelPageSize: %zu kB", &kb) == 1) {
            if (m.page == 0 || kb * 1024 < m.page) m.page = kb * 1024;
        } else if (sscanf(line, "Swap: %zu kB", &kb) == 1) {
            if (kb) m.swapped = 1;
        } else if (sscanf(line, "AnonHugePages: %zu kB", &kb) == 1) {
            if (kb * 1024 < part) m.huge = 0;
        } else if (strncmp(line, "VmFlags:", 8) == 0) {
            if (strstr(line, " nh")) m.nohuge = 1;
        }
    }
    free(line);
    fclose(f);
    if (!seen) m.huge = 0;
    return m;
}

#define DR_UNALIGNED_WARN_BYTES ((size_t)16 << 20)
#define DR_HUGE_BYTES           ((size_t)2 << 20)
#define DR_HUGE_MIN_BYTES       ((size_t)64 << 20)

#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

/* One 4 KiB page in a region makes the NIC translate all of it in 4 KiB
 * pages, which slows it down once a few hundred MiB are in use in both
 * directions.  Move a large buffer that covers whole 2 MiB pages to
 * transparent huge pages before registering it, and warn once if it stays on
 * 4 KiB pages.  Pages not written yet need only MADV_HUGEPAGE: registration
 * faults them in as huge pages.  Skipped when the caller turned THP off
 * (MADV_NOHUGEPAGE, PR_SET_THP_DISABLE, KCCL_DPU_HUGE_PAGES=0).  Scanning
 * smaps after registration slowed transfers on some kernels, so the full scan
 * runs only here. */
/* No page of the page-aligned range is resident yet. */
static int unpopulated(void* ptr, size_t size) {
    const size_t n = size / 4096;
    unsigned char* vec = malloc(n);
    if (!vec) return 0;
    int empty = mincore(ptr, size, vec) == 0;
    for (size_t i = 0; empty && i < n; i++) empty = !(vec[i] & 1);
    free(vec);
    return empty;
}

static void prefer_huge_pages(void* ptr, size_t size) {
    static int warned;
    if (size < DR_HUGE_MIN_BYTES || !dpu_huge_pages_enabled()) return;
    if (prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0) > 0) return;
    dr_mapping_t m = mapping_info(ptr, size);
    if (m.page != 4096 || m.nohuge) return;
    const int aligned = (uintptr_t)ptr % DR_HUGE_BYTES == 0 && size % DR_HUGE_BYTES == 0;
    const char* call = "MADV_HUGEPAGE";
    int err = 0;
    if (aligned) {
        if (madvise(ptr, size, MADV_HUGEPAGE) == 0) {
            if (!m.swapped && unpopulated(ptr, size)) return;
            call = "MADV_COLLAPSE";
            if (madvise(ptr, size, MADV_COLLAPSE) == 0) return;
        }
        err = errno;
    }
    /* smaps cannot tell where the huge pages lie; only skip the warning. */
    if (m.huge) return;
    if (__atomic_exchange_n(&warned, 1, __ATOMIC_RELAXED)) return;
    if (!aligned)
        fprintf(stderr, "[KCCL:dpu] rdma: warning: registered buffer %p (%zu MiB) is "
                        "on 4 KiB pages, which lowers RDMA bandwidth for large messages. "
                        "Allocate it on 2 MiB boundaries in whole 2 MiB pages, with "
                        "kccl_mem_alloc(), or from hugetlb pages (see README, Large "
                        "buffers)\n", ptr, size >> 20);
    else
        fprintf(stderr, "[KCCL:dpu] rdma: warning: registered buffer %p (%zu MiB) is "
                        "on 4 KiB pages, which lowers RDMA bandwidth for large messages, "
                        "and could not be moved to huge pages (%s: %s; MADV_COLLAPSE "
                        "needs Linux 6.1 or later). Allocate it with kccl_mem_alloc(), "
                        "call madvise(MADV_HUGEPAGE) on it before first writing it, or "
                        "use hugetlb pages (see README, Large buffers)\n",
                ptr, size >> 20, call, strerror(err));
}

/* Warn once when a large buffer on 4 KiB pages is not page-aligned. */
static void warn_unaligned(const void* ptr, size_t size) {
    static int warned;
    if (size < DR_UNALIGNED_WARN_BYTES || __atomic_load_n(&warned, __ATOMIC_RELAXED))
        return;
    size_t page = mapping_page_size(ptr);
    if (page == 0 || page >= ((size_t)2 << 20) || (uintptr_t)ptr % page == 0) return;
    if (__atomic_exchange_n(&warned, 1, __ATOMIC_RELAXED)) return;
    fprintf(stderr, "[KCCL:dpu] rdma: warning: registered buffer %p (%zu MiB) does "
                    "not start on a %zu KiB page boundary; on some NICs this lowers "
                    "RDMA bandwidth under packet loss. Allocate it page-aligned "
                    "or from hugetlb pages (see README, Large buffers)\n",
            ptr, size >> 20, page >> 10);
}

kccl_result_t dpu_rdma_mem_reg(void* vset, void* ptr, size_t size, void** mh) {
    dr_set_t* set = vset;
    if (!ptr || size == 0 || !mh) return KCCL_ERR_INVALID_ARGUMENT;
    dr_mh_t* m = calloc(1, sizeof(*m));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;
    prefer_huge_pages(ptr, size);
    for (; m->nrails < set->nrails; m->nrails++) {
        kccl_result_t r = rail_mem_reg(set->rail[m->nrails], ptr, size, &m->mr[m->nrails]);
        if (r != KCCL_SUCCESS) {
            dpu_rdma_mem_dereg(set, m);
            return r;
        }
    }
    warn_unaligned(ptr, size);
    *mh = m;
    return KCCL_SUCCESS;
}

void dpu_rdma_mem_dereg(void* vset, void* mh) {
    dr_set_t* set = vset;
    dr_mh_t* m = mh;
    if (!m) return;
    for (int i = 0; i < m->nrails; i++) rail_mem_dereg(set->rail[i], m->mr[i]);
    free(m);
}

/* lkey of the registered region that fully contains [ptr, ptr + len). */
static int dr_lkey(dr_ctx_t* v, const void* ptr, size_t len, uint32_t* lkey) {
    const char* p = (const char*)ptr;
    int found = 0;
    pthread_mutex_lock(&v->mr_lock);
    for (int i = 0; i < v->nmrs; i++) {
        const dr_mr_slot_t* s = &v->mrs[i];
        if (p >= s->base && len <= s->len && (size_t)(p - s->base) <= s->len - len) {
            *lkey = s->mr->lkey;
            found = 1;
            break;
        }
    }
    pthread_mutex_unlock(&v->mr_lock);
    return found;
}

/* =========================================================================
 * Data path
 * ========================================================================= */

#define DR_SQ_DEPTH      256
#define DR_SIGNAL_EVERY  64           /* retire unsignaled WRs this often */
#define DR_PUT_BATCHES   2            /* signaled put batches kept in flight */
#define DR_POSTED_MAX    16           /* signaled WRs a posted signal may leave behind */
#define DR_MAX_WR_BYTES  (1u << 30)
#define DR_PUT_WR_BYTES  (256u << 10)
#define DR_REC_VERSION   2u

enum { WR_RECV = 0, WR_PUT, WR_SIGNAL, WR_GET, WR_FENCE };
#define WR_ID(peer, kind) (((uint64_t)(kind) << 32) | (uint32_t)(peer))
#define WR_PEER(id)       ((int)(uint32_t)(id))
#define WR_KIND(id)       ((int)(((id) >> 32) & 0xffff))
#define WR_SIGNALED       (1ull << 63)  /* set by post_send() on signaled WRs */

static const char* const wr_kind_name[] = { "recv", "put", "signal", "get", "fence" };

typedef struct {
    uint64_t addr;
    uint64_t len;
    uint32_t rkey;
} dr_window_t;

typedef struct dr_comm {
    struct dr_comm* next;     /* in dr_ctx_t.comms */
    dr_ctx_t*    v;
    int             rank;
    int             nranks;
    struct ibv_cq*  scq;
    struct ibv_cq*  rcq;
    struct ibv_qp** qp;          /* [nranks], NULL for this rank */
    int*            unsignaled;  /* [nranks] WRs posted since the last signaled one */
    int*            inflight;    /* [nranks] signaled WRs not yet completed */
    uint64_t*       posted;      /* [nranks] WRs posted */
    uint64_t*       retired;     /* [nranks] WRs known complete */
    uint64_t*       marks;       /* [nranks][DR_SQ_DEPTH] `posted` after each
                                    signaled WR still in flight, oldest first */
    uint64_t*       recv_count;  /* [nranks] signals received from each rank */
    dr_window_t* win;         /* [nranks] windows the peers exposed */
    char*           sig_buf;     /* scratch byte that signals and fences write */
    struct ibv_mr*  sig_mr;
    dr_window_t*    sig_win;     /* [nranks] the peers' sig_buf */
    int             rq_depth;
    uint32_t        wr_bytes;
    uint64_t        timeout_ns;
    kccl_result_t   error;       /* sticky: the QPs are unusable after a failure */
    int             async_error; /* atomic: set from another thread's event drain */
    unsigned        async_tick;
    struct dr_mcomm* m;          /* the communicator's rails, this one included */
} dr_comm_t;

/* A communicator's connections on every rail. */
typedef struct dr_mcomm {
    int        nrails;
    dr_comm_t* rail[DR_MAX_RAILS];
} dr_mcomm_t;

static int env_uint(const char* name, int def) {
    const char* s = getenv(name);
    int v;
    if (!s || !*s) return def;
    if (parse_uint(s, &v)) return v;
    fprintf(stderr, "[KCCL:dpu] rdma: ignoring bad %s=\"%s\"\n", name, s);
    return def;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static kccl_result_t fail(dr_comm_t* c, kccl_result_t r) {
    if (c->error == KCCL_SUCCESS) c->error = r;
    return r;
}

/* The communicator's sticky error, including one an async event reported. */
static kccl_result_t comm_error(dr_comm_t* c) {
    if (c->error == KCCL_SUCCESS &&
        (__atomic_load_n(&c->async_error, __ATOMIC_ACQUIRE) ||
         __atomic_load_n(&c->v->device_fatal, __ATOMIC_ACQUIRE)))
        c->error = KCCL_ERR_TRANSPORT;
    return c->error;
}

/* Peer the QP connects to in c, or -1 if c does not own it. */
static int qp_peer(const dr_comm_t* c, const struct ibv_qp* qp) {
    for (int p = 0; p < c->nranks; p++)
        if (c->qp[p] && c->qp[p] == qp) return p;
    return -1;
}

/* Route one async event to the communicator that owns its QP or CQ. */
static void handle_async(dr_ctx_t* v, const struct ibv_async_event* ev) {
    const char* what = ibv_event_type_str(ev->event_type);
    switch (ev->event_type) {
    case IBV_EVENT_QP_FATAL:
    case IBV_EVENT_QP_REQ_ERR:
    case IBV_EVENT_QP_ACCESS_ERR:
    case IBV_EVENT_CQ_ERR:
        pthread_mutex_lock(&v->comm_lock);
        for (dr_comm_t* c = v->comms; c; c = c->next) {
            const int peer = ev->event_type == IBV_EVENT_CQ_ERR
                           ? -1 : qp_peer(c, ev->element.qp);
            if (ev->event_type == IBV_EVENT_CQ_ERR
                ? ev->element.cq != c->scq && ev->element.cq != c->rcq
                : peer < 0)
                continue;
            __atomic_store_n(&c->async_error, 1, __ATOMIC_RELEASE);
            if (peer >= 0)
                fprintf(stderr, "[KCCL:dpu] rdma: rank %d: %s on the QP to peer %d\n",
                        c->rank, what, peer);
            else
                fprintf(stderr, "[KCCL:dpu] rdma: rank %d: %s\n", c->rank, what);
        }
        pthread_mutex_unlock(&v->comm_lock);
        break;
    case IBV_EVENT_DEVICE_FATAL:
        __atomic_store_n(&v->device_fatal, 1, __ATOMIC_RELEASE);
        fprintf(stderr, "[KCCL:dpu] rdma: %s: %s\n", v->dev_name, what);
        break;
    case IBV_EVENT_PORT_ERR:
    case IBV_EVENT_PORT_ACTIVE:
    case IBV_EVENT_GID_CHANGE:
        fprintf(stderr, "[KCCL:dpu] rdma: %s port %d: %s\n", v->dev_name,
                ev->element.port_num, what);
        break;
    default:
        break;
    }
}

/* Drain pending async events without blocking.  Every event is acked, or
 * destroying its QP or CQ would hang. */
static void poll_async(dr_ctx_t* v) {
    if (pthread_mutex_trylock(&v->async_lock) != 0) return;
    struct ibv_async_event ev;
    while (ibv_get_async_event(v->ctx, &ev) == 0) {
        handle_async(v, &ev);
        ibv_ack_async_event(&ev);
    }
    pthread_mutex_unlock(&v->async_lock);
}

static void log_wc(dr_comm_t* c, const struct ibv_wc* wc) {
    const int kind = WR_KIND(wc->wr_id);
    const char* hint = "";
    if (wc->status == IBV_WC_RETRY_EXC_ERR)
        hint = " (peer unreachable or not responding: check the path, PFC, "
               "KCCL_DPU_GID_INDEX, or raise KCCL_DPU_IB_TIMEOUT)";
    else if (wc->status == IBV_WC_WR_FLUSH_ERR)
        hint = " (flushed after an earlier error on this QP)";
    else if (wc->status == IBV_WC_REM_ACCESS_ERR)
        hint = " (remote address outside the peer's window)";
    fprintf(stderr, "[KCCL:dpu] rdma: rank %d %s to/from peer %d failed: %s "
                    "(vendor_err 0x%x, qp 0x%x)%s\n",
            c->rank, kind >= 0 && kind <= WR_FENCE ? wr_kind_name[kind] : "?",
            WR_PEER(wc->wr_id), ibv_wc_status_str(wc->status),
            wc->vendor_err, wc->qp_num, hint);
}

static kccl_result_t post_recvs(dr_comm_t* c, int peer, int n) {
    struct ibv_recv_wr wr = { .wr_id = WR_ID(peer, WR_RECV) };
    struct ibv_recv_wr* bad;
    for (int i = 0; i < n; i++) {
        if (ibv_post_recv(c->qp[peer], &wr, &bad)) {
            fprintf(stderr, "[KCCL:dpu] rdma: ibv_post_recv to peer %d failed: %s\n",
                    peer, strerror(errno));
            return fail(c, KCCL_ERR_TRANSPORT);
        }
    }
    return KCCL_SUCCESS;
}

/* Retire whatever send completions are ready; *n gets how many. */
static kccl_result_t reap_send(dr_comm_t* c, int* n) {
    struct ibv_wc wc[16];
    *n = ibv_poll_cq(c->scq, 16, wc);
    if (*n < 0) {
        fprintf(stderr, "[KCCL:dpu] rdma: polling the send CQ failed\n");
        return fail(c, KCCL_ERR_TRANSPORT);
    }
    /* Account for the whole batch before reporting an error in it, so that
     * none of the completions taken off the CQ is lost. */
    kccl_result_t r = KCCL_SUCCESS;
    for (int i = 0; i < *n; i++) {
        const int p = WR_PEER(wc[i].wr_id);
        /* An unsignaled WR completes only in error; it retires nothing. */
        if (!(wc[i].wr_id & WR_SIGNALED)) {
            if (r == KCCL_SUCCESS) {
                log_wc(c, &wc[i]);
                r = fail(c, KCCL_ERR_TRANSPORT);
            }
            continue;
        }
        if (p < 0 || p >= c->nranks || c->inflight[p] == 0) {
            fprintf(stderr, "[KCCL:dpu] rdma: rank %d got an unexpected send "
                            "completion for peer %d\n", c->rank, p);
            if (r == KCCL_SUCCESS) r = fail(c, KCCL_ERR_INTERNAL);
            continue;
        }
        /* A signaled WR completes every WR posted before it. */
        uint64_t* mk = &c->marks[(size_t)p * DR_SQ_DEPTH];
        c->retired[p] = mk[0];
        memmove(mk, mk + 1, (size_t)(c->inflight[p] - 1) * sizeof(*mk));
        c->inflight[p]--;
        if (wc[i].status != IBV_WC_SUCCESS && r == KCCL_SUCCESS) {
            log_wc(c, &wc[i]);
            r = fail(c, KCCL_ERR_TRANSPORT);
        }
    }
    return r;
}

/* Count arrived signals and give each consumed receive back to its QP. */
static kccl_result_t progress_recv(dr_comm_t* c) {
    struct ibv_wc wc[16];
    int n;
    if ((++c->async_tick & 255) == 0) poll_async(c->v);
    kccl_result_t e = comm_error(c);
    if (e != KCCL_SUCCESS) return e;
    /* Some providers hand queued sends to the device only while the send
     * CQ is polled, so a rank waiting for its peer must poll it too or both
     * can wait forever on sends neither has started. */
    e = reap_send(c, &n);
    if (e != KCCL_SUCCESS) return e;
    while ((n = ibv_poll_cq(c->rcq, 16, wc)) > 0) {
        for (int i = 0; i < n; i++) {
            const int peer = WR_PEER(wc[i].wr_id);
            if (wc[i].status != IBV_WC_SUCCESS) {
                log_wc(c, &wc[i]);
                return fail(c, KCCL_ERR_TRANSPORT);
            }
            const int src = (int)ntohl(wc[i].imm_data);
            if (wc[i].opcode != IBV_WC_RECV_RDMA_WITH_IMM ||
                !(wc[i].wc_flags & IBV_WC_WITH_IMM) ||
                peer < 0 || peer >= c->nranks || src != peer ||
                wc[i].qp_num != c->qp[peer]->qp_num) {
                fprintf(stderr, "[KCCL:dpu] rdma: rank %d got an unexpected "
                                "receive (opcode %d, imm %d, qp 0x%x)\n",
                        c->rank, wc[i].opcode, src, wc[i].qp_num);
                return fail(c, KCCL_ERR_INTERNAL);
            }
            c->recv_count[src]++;
            kccl_result_t r = post_recvs(c, src, 1);
            if (r != KCCL_SUCCESS) return r;
        }
    }
    if (n < 0) {
        fprintf(stderr, "[KCCL:dpu] rdma: polling the receive CQ failed\n");
        return fail(c, KCCL_ERR_TRANSPORT);
    }
    return KCCL_SUCCESS;
}

/* Peers can block on different rails, each waiting for a receive the other
 * has to replenish, so every wait drives all of them. */
static kccl_result_t progress_all(dr_comm_t* c) {
    if (!c->m) return progress_recv(c);
    for (int i = 0; i < c->m->nrails; i++) {
        kccl_result_t r = progress_recv(c->m->rail[i]);
        if (r != KCCL_SUCCESS) return r;
    }
    return KCCL_SUCCESS;
}

/* Per-rail state toward peer, for diagnosing a stall. */
static void dump_peer(dr_comm_t* c, int peer) {
    dr_mcomm_t* m = c->m;
    for (int i = 0; m && i < m->nrails; i++) {
        dr_comm_t* r = m->rail[i];
        fprintf(stderr, "[KCCL:dpu] rdma: rank %d rail %d peer %d: WRs posted %llu retired %llu, "
                        "signaled in flight %d, signals received %llu\n",
                r->rank, i, peer, (unsigned long long)r->posted[peer],
                (unsigned long long)r->retired[peer], r->inflight[peer],
                (unsigned long long)r->recv_count[peer]);
    }
}

/* Reap send completions until at most `keep` signaled WRs to peer are
 * outstanding.  Completions on a QP arrive in posting order, so keep == 0
 * means every earlier WR to peer has completed.  Receives keep being
 * processed so that two ranks signalling each other cannot starve each
 * other's receive queue. */
static kccl_result_t drain(dr_comm_t* c, int peer, int keep, int kind) {
    const uint64_t deadline = now_ns() + c->timeout_ns;
    while (c->inflight[peer] > keep) {
        int n = 0;
        kccl_result_t r = reap_send(c, &n);
        if (r != KCCL_SUCCESS) return r;
        if (n > 0) continue;
        r = progress_all(c);
        if (r != KCCL_SUCCESS) return r;
        if (now_ns() > deadline) {
            fprintf(stderr, "[KCCL:dpu] rdma: rank %d timed out waiting for a %s "
                            "to peer %d (KCCL_DPU_SEND_TIMEOUT_MS)\n",
                    c->rank, wr_kind_name[kind], peer);
            dump_peer(c, peer);
            return fail(c, KCCL_ERR_TIMEOUT);
        }
    }
    return KCCL_SUCCESS;
}

static kccl_result_t post_send(dr_comm_t* c, int peer, struct ibv_send_wr* wr) {
    struct ibv_send_wr* bad;
    /* Room in the send queue: unsignaled WRs hold their slots until a later
     * signaled one completes.  One every DR_SIGNAL_EVERY is signaled, so
     * with none in flight at most that many are outstanding. */
    while (c->posted[peer] - c->retired[peer] >= DR_SQ_DEPTH - 1 && c->inflight[peer] > 0) {
        kccl_result_t r = drain(c, peer, c->inflight[peer] - 1, WR_PUT);
        if (r != KCCL_SUCCESS) return r;
    }
    if (wr->send_flags & IBV_SEND_SIGNALED) wr->wr_id |= WR_SIGNALED;
    if (ibv_post_send(c->qp[peer], wr, &bad)) {
        fprintf(stderr, "[KCCL:dpu] rdma: ibv_post_send to peer %d failed: %s\n",
                peer, strerror(errno));
        return fail(c, KCCL_ERR_TRANSPORT);
    }
    c->posted[peer]++;
    if (wr->send_flags & IBV_SEND_SIGNALED) {
        c->marks[(size_t)peer * DR_SQ_DEPTH + c->inflight[peer]] = c->posted[peer];
        c->inflight[peer]++;
        c->unsignaled[peer] = 0;
    } else {
        c->unsignaled[peer]++;
    }
    return KCCL_SUCCESS;
}

static kccl_result_t check_peer(dr_comm_t* c, int peer) {
    kccl_result_t e = comm_error(c);
    if (e != KCCL_SUCCESS) return e;
    if (peer < 0 || peer >= c->nranks || !c->qp[peer]) return KCCL_ERR_INVALID_ARGUMENT;
    return KCCL_SUCCESS;
}

static int in_window(const dr_window_t* w, const void* p, size_t size) {
    const uint64_t a = (uint64_t)(uintptr_t)p;
    return w->len && a >= w->addr && size <= w->len && a - w->addr <= w->len - size;
}

static kccl_result_t post_write(dr_comm_t* c, int peer, uint64_t src, uint32_t lkey,
                                uint64_t dst, uint32_t len) {
    struct ibv_sge sge = { .addr = src, .length = len, .lkey = lkey };
    const int signaled = c->unsignaled[peer] + 1 >= DR_SIGNAL_EVERY;
    struct ibv_send_wr wr = {
        .wr_id = WR_ID(peer, WR_PUT), .sg_list = &sge, .num_sge = 1,
        .opcode = IBV_WR_RDMA_WRITE,
        .send_flags = signaled ? IBV_SEND_SIGNALED : 0,
        .wr.rdma = { .remote_addr = dst, .rkey = c->win[peer].rkey },
    };
    kccl_result_t r = post_send(c, peer, &wr);
    /* Waiting for the batch before this one, not this one, keeps the send
     * queue from running dry. */
    if (r == KCCL_SUCCESS && signaled) r = drain(c, peer, DR_PUT_BATCHES - 1, WR_PUT);
    return r;
}

kccl_result_t dpu_rdma_put_part(void* vcomm, int peer, const void* src,
                                void* dst, size_t size, size_t part_off) {
    dr_mcomm_t* m = vcomm;
    uint32_t lkey[DR_MAX_RAILS];
    for (int i = 0; i < m->nrails; i++) {
        kccl_result_t r = check_peer(m->rail[i], peer);
        if (r != KCCL_SUCCESS || size == 0) return r;
        if (!in_window(&m->rail[i]->win[peer], dst, size) ||
            !dr_lkey(m->rail[i]->v, src, size, &lkey[i]))
            return KCCL_ERR_INVALID_ARGUMENT;
    }
    /* WR-sized pieces go to the rails in turn, so that all carry data at once. */
    const uint32_t wr = m->rail[0]->wr_bytes;
    size_t off = 0;
    while (off < size) {
        const size_t at = part_off + off;
        const size_t piece_end = (at / wr + 1) * wr - part_off;
        const uint32_t len = (uint32_t)((size < piece_end ? size : piece_end) - off);
        const int i = (int)((at / wr) % (size_t)m->nrails);
        kccl_result_t r = post_write(m->rail[i], peer, (uint64_t)(uintptr_t)src + off,
                                     lkey[i], (uint64_t)(uintptr_t)dst + off, len);
        if (r != KCCL_SUCCESS) return r;
        off += len;
    }
    return KCCL_SUCCESS;
}

kccl_result_t dpu_rdma_put(void* vcomm, int peer, const void* src,
                           void* dst, size_t size) {
    return dpu_rdma_put_part(vcomm, peer, src, dst, size, 0);
}

/* Collectives do not read remotely; one rail is enough. */
kccl_result_t dpu_rdma_get(void* vcomm, int peer, void* dst,
                           const void* src, size_t size) {
    dr_comm_t* c = ((dr_mcomm_t*)vcomm)->rail[0];
    kccl_result_t r = check_peer(c, peer);
    if (r != KCCL_SUCCESS || size == 0) return r;
    uint32_t lkey;
    if (!in_window(&c->win[peer], src, size) ||
        !dr_lkey(c->v, dst, size, &lkey))
        return KCCL_ERR_INVALID_ARGUMENT;

    for (size_t off = 0; off < size; ) {
        const uint32_t len = (uint32_t)(size - off < DR_MAX_WR_BYTES
                                        ? size - off : DR_MAX_WR_BYTES);
        struct ibv_sge sge = { .addr = (uint64_t)(uintptr_t)dst + off,
                               .length = len, .lkey = lkey };
        struct ibv_send_wr wr = {
            .wr_id = WR_ID(peer, WR_GET), .sg_list = &sge, .num_sge = 1,
            .opcode = IBV_WR_RDMA_READ, .send_flags = IBV_SEND_SIGNALED,
            .wr.rdma = { .remote_addr = (uint64_t)(uintptr_t)src + off,
                         .rkey = c->win[peer].rkey },
        };
        r = post_send(c, peer, &wr);
        if (r == KCCL_SUCCESS) r = drain(c, peer, 0, WR_GET);
        if (r != KCCL_SUCCESS) return r;
        off += len;
    }
    return KCCL_SUCCESS;
}

static void sig_byte_wr(const dr_comm_t* c, int peer, struct ibv_send_wr* wr,
                        struct ibv_sge* sge) {
    *sge = (struct ibv_sge){ .addr = (uint64_t)(uintptr_t)c->sig_buf, .length = 1,
                             .lkey = c->sig_mr->lkey };
    wr->sg_list = sge;
    wr->num_sge = 1;
    wr->wr.rdma.remote_addr = c->sig_win[peer].addr;
    wr->wr.rdma.rkey        = c->sig_win[peer].rkey;
}

/* One signal per rail, each ordered behind that rail's writes; the peer
 * counts a signal once it has arrived on every rail. */
kccl_result_t dpu_rdma_signal_post(void* vcomm, int peer) {
    dr_mcomm_t* m = vcomm;
    for (int i = 0; i < m->nrails; i++) {
        kccl_result_t r = check_peer(m->rail[i], peer);
        if (r != KCCL_SUCCESS) return r;
    }
    for (int i = 0; i < m->nrails; i++) {
        dr_comm_t* c = m->rail[i];
        struct ibv_sge sge;
        struct ibv_send_wr wr = {
            .wr_id = WR_ID(peer, WR_SIGNAL), .opcode = IBV_WR_RDMA_WRITE_WITH_IMM,
            .send_flags = IBV_SEND_SIGNALED, .imm_data = htonl((uint32_t)c->rank),
        };
        sig_byte_wr(c, peer, &wr, &sge);
        kccl_result_t r = post_send(c, peer, &wr);
        if (r == KCCL_SUCCESS) r = drain(c, peer, DR_POSTED_MAX, WR_SIGNAL);
        if (r != KCCL_SUCCESS) return r;
    }
    return KCCL_SUCCESS;
}

/* After a failure the QPs are unusable.  Move them to the error state so
 * the device stops reading our buffers, and reap what it flushes, so that
 * nothing touches the caller's memory once flush() has returned. */
static void abort_sends(dr_mcomm_t* m) {
    for (int i = 0; i < m->nrails; i++) {
        dr_comm_t* c = m->rail[i];
        for (int p = 0; p < c->nranks; p++) {
            struct ibv_qp_attr a = { .qp_state = IBV_QPS_ERR };
            if (c->qp[p] && ibv_modify_qp(c->qp[p], &a, IBV_QP_STATE))
                fprintf(stderr, "[KCCL:dpu] rdma: rank %d cannot stop the QP to peer "
                                "%d: %s\n", c->rank, p, strerror(errno));
        }
    }
    const uint64_t deadline = now_ns() + m->rail[0]->timeout_ns;
    for (int i = 0; i < m->nrails; i++) {
        dr_comm_t* c = m->rail[i];
        for (int p = 0; p < c->nranks; p++) {
            while (c->inflight[p] > 0 && now_ns() < deadline) {
                int n;
                reap_send(c, &n);
                if (n < 0) break;
            }
            if (c->inflight[p] > 0)
                fprintf(stderr, "[KCCL:dpu] rdma: rank %d: %d sends to peer %d still "
                                "pending after the QP was stopped\n", c->rank,
                        c->inflight[p], p);
        }
    }
}

kccl_result_t dpu_rdma_flush(void* vcomm, int peer) {
    dr_mcomm_t* m = vcomm;
    kccl_result_t r = KCCL_SUCCESS;
    for (int i = 0; r == KCCL_SUCCESS && i < m->nrails; i++) {
        dr_comm_t* c = m->rail[i];
        r = check_peer(c, peer);
        if (r == KCCL_SUCCESS && c->unsignaled[peer]) {
            struct ibv_sge sge;
            struct ibv_send_wr wr = {
                .wr_id = WR_ID(peer, WR_FENCE), .opcode = IBV_WR_RDMA_WRITE,
                .send_flags = IBV_SEND_SIGNALED,
            };
            sig_byte_wr(c, peer, &wr, &sge);
            r = post_send(c, peer, &wr);
        }
    }
    for (int i = 0; r == KCCL_SUCCESS && i < m->nrails; i++)
        r = drain(m->rail[i], peer, 0, WR_FENCE);
    if (r != KCCL_SUCCESS && r != KCCL_ERR_INVALID_ARGUMENT) abort_sends(m);
    return r;
}

_Static_assert(DR_MAX_RAILS <= DPU_RDMA_MAX_RAILS, "dpu_rdma_mark_t too small");

void dpu_rdma_mark(void* vcomm, int peer, dpu_rdma_mark_t* mark) {
    dr_mcomm_t* m = vcomm;
    memset(mark, 0, sizeof(*mark));
    if (peer < 0 || peer >= m->rail[0]->nranks) return;
    for (int i = 0; i < m->nrails; i++) mark->posted[i] = m->rail[i]->posted[peer];
}

/* Wait until every WR to peer up to the seq-th has completed.  A signaled WR
 * completes those posted before it; post one if none in flight does. */
static kccl_result_t wait_posted(dr_comm_t* c, int peer, uint64_t seq) {
    if (c->retired[peer] >= seq) return KCCL_SUCCESS;
    const uint64_t* mk = &c->marks[(size_t)peer * DR_SQ_DEPTH];
    if (c->inflight[peer] == 0 || mk[c->inflight[peer] - 1] < seq) {
        struct ibv_sge sge;
        struct ibv_send_wr wr = {
            .wr_id = WR_ID(peer, WR_FENCE), .opcode = IBV_WR_RDMA_WRITE,
            .send_flags = IBV_SEND_SIGNALED,
        };
        sig_byte_wr(c, peer, &wr, &sge);
        kccl_result_t r = post_send(c, peer, &wr);
        if (r != KCCL_SUCCESS) return r;
        if (c->retired[peer] >= seq) return KCCL_SUCCESS;
    }
    /* Marks are in posting order; retiring the first one at or past seq
     * retires everything up to seq. */
    int j = 0;
    while (mk[j] < seq) j++;
    return drain(c, peer, c->inflight[peer] - (j + 1), WR_FENCE);
}

kccl_result_t dpu_rdma_wait_mark(void* vcomm, int peer, const dpu_rdma_mark_t* mark) {
    dr_mcomm_t* m = vcomm;
    kccl_result_t r = KCCL_SUCCESS;
    for (int i = 0; r == KCCL_SUCCESS && i < m->nrails; i++) {
        r = check_peer(m->rail[i], peer);
        if (r == KCCL_SUCCESS) r = wait_posted(m->rail[i], peer, mark->posted[i]);
    }
    if (r != KCCL_SUCCESS && r != KCCL_ERR_INVALID_ARGUMENT) abort_sends(m);
    return r;
}

kccl_result_t dpu_rdma_signal(void* vcomm, int peer) {
    dr_mcomm_t* m = vcomm;
    kccl_result_t r = dpu_rdma_signal_post(vcomm, peer);
    for (int i = 0; r == KCCL_SUCCESS && i < m->nrails; i++)
        r = drain(m->rail[i], peer, 0, WR_SIGNAL);
    return r;
}

void dpu_rdma_dump(void* vcomm, int peer) {
    dump_peer(((dr_mcomm_t*)vcomm)->rail[0], peer);
}

kccl_result_t dpu_rdma_signal_count(void* vcomm, int peer, uint64_t* count) {
    dr_mcomm_t* m = vcomm;
    if (peer < 0 || peer >= m->rail[0]->nranks || !count) return KCCL_ERR_INVALID_ARGUMENT;
    kccl_result_t r = progress_all(m->rail[0]);
    uint64_t n = m->rail[0]->recv_count[peer];
    for (int i = 1; i < m->nrails; i++)
        if (m->rail[i]->recv_count[peer] < n) n = m->rail[i]->recv_count[peer];
    *count = n;
    return r;
}

kccl_result_t dpu_rdma_quiesce(void* vcomm) {
    dr_mcomm_t* m = vcomm;
    for (int p = 0; p < m->rail[0]->nranks; p++) {
        for (int i = 0; i < m->nrails; i++) {
            dr_comm_t* c = m->rail[i];
            kccl_result_t r = comm_error(c);
            if (r != KCCL_SUCCESS) return r;
            if (!c->qp[p] || c->unsignaled[p] == 0) continue;
            struct ibv_sge sge;
            struct ibv_send_wr wr = {
                .wr_id = WR_ID(p, WR_FENCE), .opcode = IBV_WR_RDMA_WRITE,
                .send_flags = IBV_SEND_SIGNALED,
            };
            sig_byte_wr(c, p, &wr, &sge);
            r = post_send(c, p, &wr);
            if (r != KCCL_SUCCESS) return r;
        }
        for (int i = 0; i < m->nrails; i++) {
            kccl_result_t r = m->rail[i]->qp[p] ? drain(m->rail[i], p, 0, WR_FENCE)
                                                : KCCL_SUCCESS;
            if (r != KCCL_SUCCESS) return r;
        }
    }
    return KCCL_SUCCESS;
}

static void rail_comm_close(dr_comm_t* c) {
    if (!c) return;
    pthread_mutex_lock(&c->v->comm_lock);
    for (dr_comm_t** pp = &c->v->comms; *pp; pp = &(*pp)->next)
        if (*pp == c) { *pp = c->next; break; }
    pthread_mutex_unlock(&c->v->comm_lock);
    for (int p = 0; c->qp && p < c->nranks; p++)
        if (c->qp[p]) ibv_destroy_qp(c->qp[p]);
    if (c->scq) ibv_destroy_cq(c->scq);
    if (c->rcq) ibv_destroy_cq(c->rcq);
    free(c->qp);
    free(c->unsignaled);
    free(c->inflight);
    free(c->posted);
    free(c->retired);
    free(c->marks);
    free(c->recv_count);
    free(c->win);
    if (c->sig_mr) ibv_dereg_mr(c->sig_mr);
    free(c->sig_buf);
    free(c->sig_win);
    free(c);
}

/* Bootstrap record: fixed-width fields in network byte order. */
typedef struct {
    uint32_t version;
    uint32_t mtu;
    uint8_t  gid[16];
    uint64_t sig_addr;
    uint32_t sig_rkey;
    uint32_t pad;
    uint32_t qp[];               /* qpn[nranks] then psn[nranks] */
} dr_conn_rec_t;

static kccl_result_t connect_qp(dr_comm_t* c, int peer, enum ibv_mtu mtu,
                                const uint8_t gid[16], uint32_t dest_qpn,
                                uint32_t rq_psn, uint32_t sq_psn) {
    dr_ctx_t* v = c->v;
    struct ibv_qp_attr a = {
        .qp_state = IBV_QPS_RTR, .path_mtu = mtu, .dest_qp_num = dest_qpn,
        .rq_psn = rq_psn, .max_dest_rd_atomic = 1, .min_rnr_timer = 12,
        .ah_attr = {
            .is_global = 1, .port_num = (uint8_t)v->port,
            .sl = (uint8_t)env_uint("KCCL_DPU_SL", 0),
            .grh = { .sgid_index = (uint8_t)v->gid_index, .hop_limit = 255,
                     .traffic_class = (uint8_t)env_uint("KCCL_DPU_TC", 0) },
        },
    };
    memcpy(a.ah_attr.grh.dgid.raw, gid, 16);
    if (ibv_modify_qp(c->qp[peer], &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                      IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC |
                      IBV_QP_MIN_RNR_TIMER)) {
        fprintf(stderr, "[KCCL:dpu] rdma: QP to peer %d -> RTR failed: %s\n",
                peer, strerror(errno));
        return KCCL_ERR_TRANSPORT;
    }
    memset(&a, 0, sizeof(a));
    a.qp_state      = IBV_QPS_RTS;
    a.timeout       = (uint8_t)env_uint("KCCL_DPU_IB_TIMEOUT", 16);
    a.retry_cnt     = (uint8_t)env_uint("KCCL_DPU_IB_RETRY_CNT", 7);
    a.rnr_retry     = 7;
    a.sq_psn        = sq_psn;
    a.max_rd_atomic = 1;
    if (ibv_modify_qp(c->qp[peer], &a, IBV_QP_STATE | IBV_QP_TIMEOUT |
                      IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                      IBV_QP_MAX_QP_RD_ATOMIC)) {
        fprintf(stderr, "[KCCL:dpu] rdma: QP to peer %d -> RTS failed: %s\n",
                peer, strerror(errno));
        return KCCL_ERR_TRANSPORT;
    }
    return KCCL_SUCCESS;
}

static kccl_result_t create_qp(dr_comm_t* c, int peer) {
    dr_ctx_t* v = c->v;
    struct ibv_qp_init_attr ia = {
        .send_cq = c->scq, .recv_cq = c->rcq, .qp_type = IBV_QPT_RC,
        .cap = { .max_send_wr = DR_SQ_DEPTH, .max_recv_wr = (uint32_t)c->rq_depth,
                 .max_send_sge = 1, .max_recv_sge = 1 },
    };
    c->qp[peer] = ibv_create_qp(v->pd, &ia);
    if (!c->qp[peer]) {
        fprintf(stderr, "[KCCL:dpu] rdma: ibv_create_qp for peer %d failed: %s\n",
                peer, strerror(errno));
        return KCCL_ERR_TRANSPORT;
    }
    struct ibv_qp_attr a = {
        .qp_state = IBV_QPS_INIT, .pkey_index = 0, .port_num = (uint8_t)v->port,
        .qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                           IBV_ACCESS_REMOTE_READ,
    };
    if (ibv_modify_qp(c->qp[peer], &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX |
                      IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) {
        fprintf(stderr, "[KCCL:dpu] rdma: QP to peer %d -> INIT failed: %s\n",
                peer, strerror(errno));
        return KCCL_ERR_TRANSPORT;
    }
    return post_recvs(c, peer, c->rq_depth);
}

/* Ranks that share a port reach each other through NIC loopback, which the
 * plugin does not support (see README, Limitations). */
static void warn_shared_port(const dr_ctx_t* v, int rank, int nranks,
                             const char* all, size_t rec_size) {
    int shared = 0;
    for (int p = 0; p < nranks; p++) {
        const dr_conn_rec_t* pr = (const dr_conn_rec_t*)(all + (size_t)p * rec_size);
        if (p == rank || memcmp(pr->gid, v->gid.raw, 16) != 0) continue;
        if (p < rank) return;    /* the lowest rank on the port reports */
        shared++;
    }
    if (shared)
        fprintf(stderr, "[KCCL:dpu] rdma: warning: rank %d and %d other rank(s) of "
                        "this communicator share %s port %d; ranks sharing a port "
                        "are not supported and collectives may time out\n",
                rank, shared, v->dev_name, v->port);
}

static kccl_result_t rail_comm_open(dr_ctx_t* v, int nranks, int rank,
                                    kccl_bootstrap_allgather_fn allgather,
                                    void* allgather_ctx, dr_comm_t** out) {

    dr_comm_t* c = calloc(1, sizeof(*c));
    if (!c) return KCCL_ERR_OUT_OF_MEMORY;
    c->v = v;
    c->rank = rank;
    c->nranks = nranks;
    c->qp         = calloc((size_t)nranks, sizeof(*c->qp));
    c->unsignaled = calloc((size_t)nranks, sizeof(*c->unsignaled));
    c->inflight   = calloc((size_t)nranks, sizeof(*c->inflight));
    c->posted     = calloc((size_t)nranks, sizeof(*c->posted));
    c->retired    = calloc((size_t)nranks, sizeof(*c->retired));
    c->marks      = calloc((size_t)nranks * DR_SQ_DEPTH, sizeof(*c->marks));
    c->recv_count = calloc((size_t)nranks, sizeof(*c->recv_count));
    c->win        = calloc((size_t)nranks, sizeof(*c->win));
    c->sig_win    = calloc((size_t)nranks, sizeof(*c->sig_win));
    c->sig_buf    = calloc(1, 64);
    c->timeout_ns = (uint64_t)env_uint("KCCL_DPU_SEND_TIMEOUT_MS", 20000) * 1000000ull;
    /* Large WRs halve bidirectional throughput on some NICs. */
    c->wr_bytes   = (uint32_t)env_uint("KCCL_DPU_WR_BYTES", DR_PUT_WR_BYTES);
    if (c->wr_bytes == 0 || c->wr_bytes > DR_MAX_WR_BYTES) c->wr_bytes = DR_PUT_WR_BYTES;

    const size_t rec_size = sizeof(dr_conn_rec_t) + 2 * sizeof(uint32_t) * (size_t)nranks;
    dr_conn_rec_t* mine = calloc(1, rec_size);
    char* all = calloc((size_t)nranks, rec_size);
    uint32_t* psn = calloc((size_t)nranks, sizeof(uint32_t));
    kccl_result_t r = KCCL_ERR_OUT_OF_MEMORY;
    if (!c->qp || !c->unsignaled || !c->inflight || !c->posted || !c->retired ||
        !c->marks || !c->recv_count || !c->win || !c->sig_win || !c->sig_buf ||
        !mine || !all || !psn)
        goto out;

    struct ibv_device_attr da;
    r = KCCL_ERR_TRANSPORT;
    if (ibv_query_device(v->ctx, &da)) goto out;
    c->sig_mr = ibv_reg_mr(v->pd, c->sig_buf, 64,
                           IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!c->sig_mr) {
        fprintf(stderr, "[KCCL:dpu] rdma: ibv_reg_mr failed: %s\n", strerror(errno));
        goto out;
    }
    c->rq_depth = env_uint("KCCL_DPU_RECV_DEPTH", 512);
    if (c->rq_depth < 1) c->rq_depth = 1;
    if (c->rq_depth > da.max_qp_wr) c->rq_depth = da.max_qp_wr;
    const int npeers = nranks > 1 ? nranks - 1 : 1;
    long scq = (long)npeers * DR_SQ_DEPTH, rcq = (long)npeers * c->rq_depth;
    if (scq > da.max_cqe || rcq > da.max_cqe) {
        fprintf(stderr, "[KCCL:dpu] rdma: %d peers need CQs of %ld/%ld entries; "
                        "%s allows %d (lower KCCL_DPU_RECV_DEPTH)\n",
                npeers, scq, rcq, v->dev_name, da.max_cqe);
        r = KCCL_ERR_NOT_SUPPORTED;
        goto out;
    }
    c->scq = ibv_create_cq(v->ctx, (int)scq, NULL, NULL, 0);
    c->rcq = ibv_create_cq(v->ctx, (int)rcq, NULL, NULL, 0);
    if (!c->scq || !c->rcq) {
        fprintf(stderr, "[KCCL:dpu] rdma: ibv_create_cq failed: %s\n", strerror(errno));
        goto out;
    }

    unsigned seed = (unsigned)(now_ns() ^ ((uint64_t)getpid() << 16) ^ (uint64_t)rank);
    mine->version = htonl(DR_REC_VERSION);
    mine->mtu     = htonl((uint32_t)v->active_mtu);
    memcpy(mine->gid, v->gid.raw, 16);
    mine->sig_addr = htobe64((uint64_t)(uintptr_t)c->sig_buf);
    mine->sig_rkey = htonl(c->sig_mr->rkey);
    for (int p = 0; p < nranks; p++) {
        if (p == rank) continue;
        r = create_qp(c, p);
        if (r != KCCL_SUCCESS) goto out;
        psn[p] = (uint32_t)rand_r(&seed) & 0xffffff;
        mine->qp[p]          = htonl(c->qp[p]->qp_num);
        mine->qp[nranks + p] = htonl(psn[p]);
    }

    r = allgather(allgather_ctx, mine, all, rec_size, nranks, rank);
    if (r != KCCL_SUCCESS) goto out;
    for (int p = 0; p < nranks; p++) {
        if (p == rank) continue;
        const dr_conn_rec_t* pr = (const dr_conn_rec_t*)(all + (size_t)p * rec_size);
        if (ntohl(pr->version) != DR_REC_VERSION) {
            fprintf(stderr, "[KCCL:dpu] rdma: rank %d speaks bootstrap version %u, "
                            "this rank %u\n", p, ntohl(pr->version), DR_REC_VERSION);
            r = KCCL_ERR_INVALID_ARGUMENT;
            goto out;
        }
        c->sig_win[p].addr = be64toh(pr->sig_addr);
        c->sig_win[p].len  = 1;
        c->sig_win[p].rkey = ntohl(pr->sig_rkey);
        const uint32_t peer_mtu = ntohl(pr->mtu);
        const enum ibv_mtu mtu = peer_mtu < (uint32_t)v->active_mtu
                               ? (enum ibv_mtu)peer_mtu : v->active_mtu;
        r = connect_qp(c, p, mtu, pr->gid, ntohl(pr->qp[rank]),
                       ntohl(pr->qp[nranks + rank]), psn[p]);
        if (r != KCCL_SUCCESS) goto out;
    }
    warn_shared_port(v, rank, nranks, all, rec_size);

    /* No rank may send before every peer's QP has reached RTR. */
    uint32_t token = 0;
    r = allgather(allgather_ctx, &token, psn, sizeof(token), nranks, rank);

out:
    free(mine);
    free(all);
    free(psn);
    if (r != KCCL_SUCCESS) {
        rail_comm_close(c);
        return r;
    }
    pthread_mutex_lock(&v->comm_lock);
    c->next  = v->comms;
    v->comms = c;
    pthread_mutex_unlock(&v->comm_lock);
    *out = c;
    return KCCL_SUCCESS;
}

void dpu_rdma_comm_close(void* vcomm) {
    dr_mcomm_t* m = vcomm;
    if (!m) return;
    for (int i = 0; i < m->nrails; i++) rail_comm_close(m->rail[i]);
    free(m);
}

kccl_result_t dpu_rdma_comm_open(void* vset, int nranks, int rank,
                                 kccl_bootstrap_allgather_fn allgather,
                                 void* allgather_ctx, void** vcomm) {
    dr_set_t* set = vset;
    if (nranks < 1 || rank < 0 || rank >= nranks || !allgather)
        return KCCL_ERR_INVALID_ARGUMENT;

    /* Agree on the rail count before any exchange whose size depends on it. */
    uint32_t mine = htonl((uint32_t)set->nrails);
    uint32_t* all = calloc((size_t)nranks, sizeof(*all));
    if (!all) return KCCL_ERR_OUT_OF_MEMORY;
    kccl_result_t r = allgather(allgather_ctx, &mine, all, sizeof(mine), nranks, rank);
    for (int p = 0; r == KCCL_SUCCESS && p < nranks; p++) {
        if (ntohl(all[p]) != (uint32_t)set->nrails) {
            fprintf(stderr, "[KCCL:dpu] rdma: rank %d uses %u devices, this rank %d\n",
                    p, ntohl(all[p]), set->nrails);
            r = KCCL_ERR_INVALID_ARGUMENT;
        }
    }
    free(all);
    if (r != KCCL_SUCCESS) return r;

    dr_mcomm_t* m = calloc(1, sizeof(*m));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;
    for (int i = 0; i < set->nrails; i++) {
        r = rail_comm_open(set->rail[i], nranks, rank, allgather, allgather_ctx, &m->rail[i]);
        if (r != KCCL_SUCCESS) {
            dpu_rdma_comm_close(m);
            return r;
        }
        m->rail[i]->m = m;
        m->nrails = i + 1;
    }
    *vcomm = m;
    return KCCL_SUCCESS;
}

typedef struct {
    uint64_t addr;
    uint64_t len;
    uint32_t rkey;
    uint32_t pad;
} dr_window_rec_t;

static kccl_result_t rail_expose(dr_comm_t* c, void* ptr, size_t size,
                                 const struct ibv_mr* mr,
                                 kccl_bootstrap_allgather_fn allgather,
                                 void* allgather_ctx) {
    if (!mr || (char*)ptr < (char*)mr->addr || size > mr->length ||
        (size_t)((char*)ptr - (char*)mr->addr) > mr->length - size)
        return KCCL_ERR_INVALID_ARGUMENT;
    dr_window_rec_t mine = { .addr = htobe64((uint64_t)(uintptr_t)ptr),
                                .len = htobe64(size), .rkey = htonl(mr->rkey) };
    dr_window_rec_t* all = calloc((size_t)c->nranks, sizeof(*all));
    if (!all) return KCCL_ERR_OUT_OF_MEMORY;
    kccl_result_t r = allgather(allgather_ctx, &mine, all, sizeof(mine),
                                c->nranks, c->rank);
    if (r == KCCL_SUCCESS) {
        for (int p = 0; p < c->nranks; p++) {
            c->win[p].addr = be64toh(all[p].addr);
            c->win[p].len  = be64toh(all[p].len);
            c->win[p].rkey = ntohl(all[p].rkey);
        }
    }
    free(all);
    return r;
}

kccl_result_t dpu_rdma_expose(void* vcomm, void* ptr, size_t size, void* mh,
                              kccl_bootstrap_allgather_fn allgather,
                              void* allgather_ctx) {
    dr_mcomm_t* m = vcomm;
    const dr_mh_t* h = mh;
    if (!h || h->nrails != m->nrails) return KCCL_ERR_INVALID_ARGUMENT;
    for (int i = 0; i < m->nrails; i++) {
        kccl_result_t r = rail_expose(m->rail[i], ptr, size, h->mr[i],
                                      allgather, allgather_ctx);
        if (r != KCCL_SUCCESS) return r;
    }
    return KCCL_SUCCESS;
}
