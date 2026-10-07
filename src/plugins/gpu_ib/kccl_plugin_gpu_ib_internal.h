/**
 * kccl_plugin_gpu_ib_internal.h — GPU inter-node (InfiniBand) transport internal structures and extended API
 *
 * IB-plugin-specific functions called directly by upper layers such as
 * allreduce_hier.cu.  They live outside the kccl_plugin_ops_t interface,
 * so use them with care.
 *
 * Bootstrap call sequence:
 *   1. ib_plugin_init_ib(dev, port)          — initialize the IB device
 *   2. ib_plugin_pre_create_qp(peer, &qpn, &psn) — create the QP (INIT state)
 *   3. ib_plugin_get_local_lid_gid(&lid, gid) — query local lid/gid
 *   4. [exchange qpn/psn/lid/gid via MPI allgather]
 *   5. ib_plugin_set_peer_qp(peer, &info)    — register peer QP info
 *   6. [exchange recvbuf DMA addr/rkey via MPI allgather]
 *   7. ib_plugin_set_peer_rbuf(peer, raddr, rkey, virt) — register peer buffer
 *   8. kccl_comm_setup_p2p_channels(inter_comm)
 *      → ops->channel_create() → QP RTR/RTS + pre-post RECV
 */

#pragma once

#include "kccl/kccl_types.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Structure the IB plugin stores in peer_bufs[] ─────────────────────── */
typedef struct {
    uint64_t raddr;   /* GPU memory DMA address (from ibv_reg_mr) */
    uint32_t rkey;
    void*    virt;    /* GPU virtual address base (for offset computation) */
} ib_peer_buf_t;

/* Upper bound on QPs per peer pair.  The actual count is chosen by
 * KCCL_IB_QPS_PER_CONN (default 1). */
#define IB_MAX_QP_PER_CONN 8

/* ── QP connection info (exchanged via MPI allgather) ──────────────────── */
typedef struct {
    uint16_t lid;
    uint8_t  gid[16];
    /* First QP.  These two fields are kept for the single-QP path; they are
     * copies of qpn_v[0]/psn_v[0]. */
    uint32_t qpn;
    uint32_t psn;
    /* Multi-QP.  If 0, only the two fields above are valid (structure filled
     * by the single-QP entry point) and there is exactly one QP. */
    uint32_t nqp;
    uint32_t qpn_v[IB_MAX_QP_PER_CONN];
    uint32_t psn_v[IB_MAX_QP_PER_CONN];
} ib_qp_connect_t;

/* ── Functions called from allreduce_hier.cu ───────────────────────────── */

/**
 * Initialize the IB device (ibv_context + pd + global rcq).
 * @param dev_name  IB device name (NULL = auto-select the first device)
 * @param port_num  IB port number (usually 1)
 */
kccl_result_t ib_plugin_init_ib(const char* dev_name, int port_num);

/**
 * Pre-create a QP (INIT state).  Call before the MPI allgather to obtain
 * qpn/psn.
 *
 * **Creates exactly one QP.**  The caller exchanges only a single qpn/psn
 * pair, so the peer could not learn about a second QP.  To use multiple QPs,
 * use ib_plugin_pre_create_qps().  If KCCL_IB_QPS_PER_CONN is greater than 1
 * and this entry point is called, a warning is printed once.
 *
 * @param peer_rank  peer rank to connect to
 * @param qpn_out    output: QP number of this QP
 * @param psn_out    output: initial PSN of this QP
 */
kccl_result_t ib_plugin_pre_create_qp(int peer_rank,
                                       uint32_t* qpn_out,
                                       uint32_t* psn_out);

/**
 * Pre-create QPs — KCCL_IB_QPS_PER_CONN per peer pair (default 1).
 *
 * Fills the exchange structure **completely** (including lid/gid), so the
 * caller can allgather it as-is and pass the peer's copy to
 * ib_plugin_set_peer_qp().  QP i pairs with the peer's QP i — both sides must
 * open the same count; a mismatch fails at channel creation.
 *
 * With a count of one, the QP, PSN and connection procedure are identical to
 * ib_plugin_pre_create_qp().
 */
kccl_result_t ib_plugin_pre_create_qps(int peer_rank,
                                        ib_qp_connect_t* local_out);

/** Number of QPs this process opens per peer pair (KCCL_IB_QPS_PER_CONN, default 1). */
int ib_plugin_qps_per_conn(void);

/** Query the local LID/GID. */
kccl_result_t ib_plugin_get_local_lid_gid(uint16_t* lid_out,
                                           uint8_t   gid_out[16]);

/**
 * Register peer QP connection info.  Call after the MPI allgather.
 * channel_create uses this to transition the QP to RTR/RTS.
 */
kccl_result_t ib_plugin_set_peer_qp(int peer_rank,
                                     const ib_qp_connect_t* info);

/**
 * Register peer remote buffer info.
 * Used by put() to compute the offset: raddr + (remote_buf->ptr - virt).
 * @param raddr  DMA address of the peer recvbuf (ibv_reg_mr → mr->addr)
 * @param rkey   rkey of the peer recvbuf MR
 * @param virt   virtual address of the peer recvbuf (cudaMalloc return value)
 */
kccl_result_t ib_plugin_set_peer_rbuf(int      peer_rank,
                                       uint64_t raddr,
                                       uint32_t rkey,
                                       void*    virt);

/**
 * Peer remote buffer — register multiple windows.
 *
 * Level-selective pipelining scatters the region touched by a level into K
 * strided windows.  Each window has its own MR and therefore its own rkey, so
 * put/get locate the window containing the destination and pick its
 * (raddr, rkey).  If no window is registered, the single-window path of
 * ib_plugin_set_peer_rbuf() is used unchanged.
 *
 * Window order must match on both ranks —
 * kccl_allreduce_hier_level_windows() yields the same list on both sides.
 *
 * @param virt  peer virtual address (window start)
 * @param len   window length (bytes)
 * @param raddr DMA address of that window's MR
 * @param rkey  rkey of that window's MR
 */
kccl_result_t ib_plugin_add_peer_rbuf_window(int      peer_rank,
                                             void*    virt,
                                             size_t   len,
                                             uint64_t raddr,
                                             uint32_t rkey);

/** Clear the registered window list (revert to the single-window path). */
kccl_result_t ib_plugin_clear_peer_rbuf_windows(int peer_rank);

/**
 * Query the MR address and rkey from a kccl_memory_t handle.
 * Used by allreduce_hier.cu when exchanging recvbuf/chunk MR info.
 */
kccl_result_t ib_plugin_get_mr_info(kccl_memory_t handle,
                                     uint64_t* addr_out,
                                     uint32_t* rkey_out);

/**
 * Set my_rank of a kccl_semaphore_t.
 * allreduce_hier.cu sets the inter_comm semaphore's rank after bootstrap.
 */
kccl_result_t ib_plugin_set_sem_rank(kccl_semaphore_t sem, int rank);

/* ── Benchmark only: expose a channel's raw ibverbs handles ─────────────
 * Lets tests/bench_primitive_overhead_ib.cu run the same verbs sequence that
 * ib_put() executes internally, directly on the same QP, so that only the
 * function-pointer dispatch overhead is isolated and measured.  The direct
 * reference implementation then need not register a separate 128 MB MR,
 * halving GPU BAR1 consumption. */
struct ibv_qp;
struct ibv_cq;
typedef struct {
    struct ibv_qp* qp;
    struct ibv_cq* scq;
    uint64_t       peer_raddr;
    uint32_t       peer_rkey;
    void*          peer_virt;
} ib_channel_raw_t;

/** Query QP/SCQ/peer buffer info from a channel handle. */
kccl_result_t ib_plugin_get_channel_raw(kccl_channel_t ch, ib_channel_raw_t* out);

/** Look up the lkey of a registered local pointer (for put's local SGE). */
kccl_result_t ib_plugin_lkey_for(const void* ptr, uint32_t* lkey_out);

/** Return the kccl_plugin_ops_t pointer (plugin load entry point). */
kccl_plugin_ops_t* kccl_plugin_register(void);

#ifdef __cplusplus
}
#endif
