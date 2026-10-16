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
 *   dev=<name>[:<port>]   KCCL_DPU_IB_DEV      RDMA device and port
 *   gid=<n>               KCCL_DPU_GID_INDEX   GID table index
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static kccl_result_t parse_options(const char* options, char* name,
                                   size_t name_len, int* port, int* gid_index) {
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
            if (parse_dev(v, name, name_len, port) != KCCL_SUCCESS)
                return KCCL_ERR_INVALID_ARGUMENT;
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

/* Take from KCCL_DPU_IB_DEV what the options left open.  Its port applies
 * only to the device it names. */
static kccl_result_t env_dev(char* name, size_t name_len, int* port) {
    const char* s = getenv("KCCL_DPU_IB_DEV");
    if (!s || !*s) return KCCL_SUCCESS;
    char env_name[IBV_SYSFS_NAME_MAX];
    int env_port = -1;
    if (parse_dev(s, env_name, sizeof(env_name), &env_port) != KCCL_SUCCESS)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (!name[0]) snprintf(name, name_len, "%s", env_name);
    if (*port <= 0 && strcmp(name, env_name) == 0) *port = env_port;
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

void dpu_rdma_close(void* bctx) {
    dr_ctx_t* v = bctx;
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

kccl_result_t dpu_rdma_open(const char* options, void** bctx) {
    char name[IBV_SYSFS_NAME_MAX] = "";
    int  port = -1, gid_index = -1;
    kccl_result_t r = parse_options(options, name, sizeof(name), &port, &gid_index);
    if (r == KCCL_SUCCESS) r = env_dev(name, sizeof(name), &port);
    if (r != KCCL_SUCCESS) return r;

    dr_ctx_t* v = calloc(1, sizeof(*v));
    if (!v) return KCCL_ERR_OUT_OF_MEMORY;
    pthread_mutex_init(&v->mr_lock, NULL);

    r = open_device(v, name, port);
    if (r == KCCL_SUCCESS) r = select_port_and_gid(v, gid_index);
    if (r == KCCL_SUCCESS) {
        v->pd = ibv_alloc_pd(v->ctx);
        if (!v->pd) {
            fprintf(stderr, "[KCCL:dpu] rdma: ibv_alloc_pd failed: %s\n",
                    strerror(errno));
            r = KCCL_ERR_TRANSPORT;
        }
    }
    if (r != KCCL_SUCCESS) {
        dpu_rdma_close(v);
        return r;
    }

    char gid_str[INET6_ADDRSTRLEN];
    inet_ntop(AF_INET6, v->gid.raw, gid_str, sizeof(gid_str));
    fprintf(stderr, "[KCCL:dpu] rdma: %s port %d gid[%d]=%s mtu=%d\n",
            v->dev_name, v->port, v->gid_index, gid_str, 128 << v->active_mtu);
    *bctx = v;
    return KCCL_SUCCESS;
}

kccl_result_t dpu_rdma_mem_reg(void* bctx, void* ptr, size_t size, void** mh) {
    dr_ctx_t* v = bctx;
    if (!ptr || size == 0 || !mh) return KCCL_ERR_INVALID_ARGUMENT;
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
    *mh = mr;
    return KCCL_SUCCESS;
}

void dpu_rdma_mem_dereg(void* bctx, void* mh) {
    dr_ctx_t* v = bctx;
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
