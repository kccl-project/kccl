# K-DPU plugin

`libkccl_plugin_dpu.so` attaches DPUs and RDMA NICs to KCCL as
`KCCL_DEVICE_KDPU`. It moves data over RDMA (RoCE v2) with libibverbs, and
falls back to an in-process CPU path when RDMA is not enabled.

```
KCCL core ── kccl_plugin_ops_t ── kccl_plugin_dpu.c   common layer, CPU fallback
                                        └── dpu_rdma.c  RDMA transport (libibverbs)
```

| File | Role |
|------|------|
| `kccl_plugin_dpu.c` | KCCL primitives, communicator state, staging, CPU fallback |
| `dpu_rdma.c`, `dpu_rdma.h` | RDMA transport and its contract (internal) |
| `kccl_plugin_dpu_ext.h` | Application API: `kccl_dpu_init/bootstrap/finalize` (installed) |

## Usage

Host setup (RoCE ports, congestion control), running the examples and
troubleshooting are in the user guide, [docs/dpu_plugin.md](../../../docs/dpu_plugin.md)
(Korean). In short:

```c
#include <kccl/kccl.h>
#include <kccl/kccl_plugin_dpu_ext.h>
extern kccl_plugin_ops_t* kccl_plugin_register(void);   /* link -lkccl_plugin_dpu */

kccl_dpu_init("dev=mlx5_0");                             /* 1. before any DPU comm */
kccl_comm_create(&comm, nranks, rank, kccl_plugin_register(), &cfg);
kccl_dpu_bootstrap(comm, recvbuf, bytes, allgather, ctx); /* 2. on every rank */
kccl_allreduce(recvbuf, recvbuf, count, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL);
kccl_comm_destroy(comm);
kccl_dpu_finalize();
```

- Build with `-DKCCL_BUILD_DPU_PLUGIN=ON`. The RDMA transport is included when
  libibverbs (rdma-core v32+) is found; `-DKCCL_DPU_WITH_RDMA=OFF` leaves it
  out, and without `kccl_dpu_init()` the plugin runs its in-process CPU
  fallback.
- `recvbuf` becomes the window peers write into; collectives receive into it
  (AllGather/AllToAll: `nranks * count` elements; ReduceScatter: a separate
  output buffer). Set `cfg.max_buffer_size` to at least the largest message.
- Take the ops from the linked plugin, not `kccl_plugin_load()`, so that both
  refer to the same loaded copy.

## RDMA transport

| `kccl_dpu_init` option | Environment | Default |
|------------------------|-------------|---------|
| `dev=<name>[:<port>][+<name>...]` | `KCCL_DPU_IB_DEV` (`,` or `+` between devices) | first device with an active RoCE port |
| `gid=<n>` | `KCCL_DPU_GID_INDEX` | first RoCE v2 IPv4 GID |
| | `KCCL_DPU_TC`, `KCCL_DPU_SL` | 0 |
| | `KCCL_DPU_IB_TIMEOUT` (local ACK timeout exponent) | 16 |
| | `KCCL_DPU_IB_RETRY_CNT` | 7 |
| | `KCCL_DPU_RECV_DEPTH` (receive WRs posted per peer) | 512 |
| | `KCCL_DPU_SEND_TIMEOUT_MS` | 20000 |
| | `KCCL_DPU_WR_BYTES` (largest RDMA write per work request) | 262144 |
| | `KCCL_DPU_HUGE_PAGES` (`0`: leave buffers on their pages; see Large buffers) | 1 |

`kccl_dpu_init(NULL)` reads its options from `KCCL_DPU_OPTS`.

`KCCL_DPU_IB_TIMEOUT` is the local ACK timeout exponent (4.096 us x 2^n,
about 268 ms at 16); a lost packet can cost one such timeout. Keep the
NIC's retry budget (that timeout x (`KCCL_DPU_IB_RETRY_CNT` + 1)) below
`KCCL_DPU_SEND_TIMEOUT_MS`, which stays below the 30 s collective wait
timeout, so that a stuck transfer is reported by the rank that posted it.

The transport adapts to what each device reports (its RoCE v2 GID, the
smaller active MTU of the two ports, queue and CQ limits) and has no
vendor-specific code. Every device takes the same data path: signals are
`RDMA_WRITE_WITH_IMM`, because not every RoCE NIC supports atomics.
Signals and fences write one byte rather than zero bytes, because some NICs
can stall a QP that retransmits a zero-length write after a lost packet.

### Several ports per rank

A rank can drive several ports or NICs at once, e.g. both ports of a
2 × 200 Gb/s NIC (`KCCL_DPU_IB_DEV=mlx5_0,mlx5_1`). Puts are striped
across them in work-request-sized pieces, and every signal goes out on each
of them. Up to four devices per rank; every rank must list the same number,
and the n-th devices of two ranks must reach each other.

### Host ring tuning

Collectives reduce and copy on the host. The plugin's posted signals let a
ring step keep several pieces on the wire, so the defaults reach about
355 Gb/s on two 200 Gb/s ports.

| Environment (KCCL core) | Default |
|-------------------------|---------|
| `KCCL_RING_PIECE_BYTES` (ring piece size) | 1048576 |
| `KCCL_RING_WINDOW` (pieces in flight per ring step) | 8 |
| `KCCL_HOST_THREADS` (host reduce/copy threads) | 4 |

### Large buffers

A registered region that contains any 4 KiB page is translated in 4 KiB
pages by the NIC, which limits bandwidth once a few hundred MiB are in use
in both directions (two 200 Gb/s ports: about 360 Gb/s AllReduce up to
128 MiB, about 230 Gb/s from 256 MiB). Either

- allocate windows and send buffers of 64 MiB and more from hugetlb pages,
  2 MiB or 1 GiB (`mmap` with `MAP_HUGETLB`), or
- allocate them on 2 MiB boundaries with a size that is a multiple of 2 MiB
  (`aligned_alloc(2 << 20, n)`) and call `madvise(MADV_HUGEPAGE)` on them
  before first writing them, so the kernel backs them with transparent huge
  pages (THP `enabled` set to `madvise` or `always`), or
- allocate them with `kccl_mem_alloc()`, which does this for 64 MiB and more.

Before registering a buffer of 64 MiB or more that is still on 4 KiB pages,
the plugin tries to move it to transparent huge pages (`MADV_HUGEPAGE`, then
`MADV_COLLAPSE`, Linux 6.1 or later) if it covers whole 2 MiB pages, and
warns once if it stays on 4 KiB pages. This is skipped when THP is turned off
for the buffer (`MADV_NOHUGEPAGE`) or the process (`PR_SET_THP_DISABLE`). With
`KCCL_DPU_HUGE_PAGES=0` the plugin does not move buffers or print this
warning, and
`kccl_mem_alloc()` returns page-aligned buffers. Check `AnonHugePages` in
`/proc/<pid>/smaps`.

With 4 KiB pages, start the window on a page boundary (`aligned_alloc`,
`posix_memalign` or `mmap`, not `malloc`/`calloc`). On some NICs a window
that starts mid-page runs far slower when packets are lost, as on a fabric
without congestion control; enable ECN-based congestion control (DCQCN) on
the NICs and switches. The plugin warns once when it registers such a
buffer of 16 MiB or more.

### Send buffers

A put from memory the NIC has not registered is copied through a 4 MiB
staging buffer first.  Register send buffers that are reused, such as the
`sendbuf` of `kccl_alltoall`, with `kccl_mem_register(&h, buf, size,
KCCL_MEM_HOST, comm)` (or allocate them with `kccl_mem_alloc`) after
`kccl_dpu_init`, so that puts read them directly.

Measured bandwidth and the effect of each setting are in
[performance.md](performance.md).

### Verified devices

- MangoBoost RoCE AI NIC (2 × 200 Gb/s)
- NVIDIA BlueField-3 (2 × 200 Gb/s)
- NVIDIA ConnectX-7 (2 × 200 Gb/s)

## Adding device support

1. **The device has a libibverbs provider.** It works as is.
2. **It needs a device-specific optimization.** Add it to `dpu_rdma.c`,
   gated on what the device reports (`ibv_query_device`, `ibv_query_port`),
   never on its name, so that mixed pairs keep working. Example: atomic
   signals when both ends support atomics (not implemented yet).
3. **It has features outside libibverbs**, reached through a vendor
   user-level library (e.g. MangoBoost's `libmango`). The plugin loads that
   library at run time with `dlopen`, checks its version, and uses it only
   when it is installed and the device supports the feature; otherwise it
   stays on plain RDMA. The plugin must keep building without the library.
   (No such feature is wired up yet.)
4. **It does not use RDMA at all.** Write a separate KCCL plugin; see
   [Writing a plugin](../../../README.md#writing-a-plugin).

The contract the transport keeps for the common layer (put completion,
signal ordering, per-source signal counts, progress and timeouts) is stated
at the top of `dpu_rdma.h`.

## Limitations

- RoCE v2 only; native InfiniBand is not supported.
- Host memory only: KCCL core reduces and copies on the host for non-GPU
  devices, so device memory and in-device reduction are not used by
  collectives.
- One QP per peer on each device.
- One rank per NIC port in a communicator. Ranks that share a port reach
  each other through NIC loopback, which is not supported and can make a
  collective time out. Give each rank its own port, or keep the ranks of a
  host in another plugin's level of `kccl_allreduce_hier` and use the DPU
  communicator across hosts only (`examples/allreduce_hier_cpu_dpu.c`).
- A collective that fails or times out (30 s, e.g. a peer that stopped)
  leaves the communicator unusable; destroy it.
- RDMA needs a large locked-memory limit (`ulimit -l unlimited`).
