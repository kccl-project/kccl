# LPU plugin

`libkccl_plugin_lpu.so` attaches HyperAccel LPUs to KCCL as
`KCCL_DEVICE_KNPU`. It implements the KCCL primitives over HART, the
HyperAccel runtime: copies are HART copies, reductions are Legato kernels,
and signal/wait are host atomics between rank threads. Its communicators
declare `KCCL_PLUGIN_CAP_DEVICE_MEM` (`kccl_plugin_ext_t` v2), so the KCCL
core never touches their buffers on the host.

```
KCCL core ── kccl_plugin_ops_t / kccl_plugin_ext_t ── kccl_plugin_lpu.cpp   ops, handles, semaphores, API
                                                          └── lpu_hal.cpp    HART: buffers, copies, reductions
```

| File | Role |
|------|------|
| `kccl_plugin_lpu.cpp` | Ops table, ext v2, handles, signal/wait, `kccl_lpu_*` API |
| `lpu_hal.h`, `lpu_hal.cpp` | Every HART call: device binding, buffer table, copies, reduce modes (internal) |
| `kccl_plugin_lpu_ext.h` | Application API (installed) |

This is a prototype of the design in which the plugin sits on HART next to
LCCL, rather than handing whole collectives to LCCL. Scope: one process, one
thread per rank, any number of ranks per LPU.

## Build

The plugin needs a built HART CMake package — the directory that holds
`cmake/hartConfig.cmake`, e.g. `runtime/hart` of an SDK checkout after
`uv sync --package hart`. Build HART elsewhere; never run CMake inside the SDK
tree for KCCL.

```sh
cmake -S . -B build -DKCCL_BUILD_LPU_PLUGIN=ON \
  -DHART_PACKAGE_DIR=<sdk>/runtime/hart \
  -DKCCL_LPU_LEGATO_BIN_DIR=<sdk>/communication/tests/cpp/test_data/legato
cmake --build build -j
```

| CMake variable | Meaning | Default |
|----------------|---------|---------|
| `KCCL_BUILD_LPU_PLUGIN` | Build the plugin | `OFF` |
| `HART_PACKAGE_DIR` | HART prefix (required with the plugin) | none |
| `KCCL_LPU_LEGATO_BIN_DIR` | Directory of `recvReduceCopy{,Bf16,Prod,ProdBf16}.bin`, embedded with `hart_add_kernel_library` | empty: no embedded kernels |
| `KCCL_LPU_KERNEL_CHIP` | `HaDeviceVersion` the embedded kernels were built for | `BerthaCloudEVT0` |

A HART prefix built with `HART_BUILD_BACKEND=host` links the host-mock
runtime and can only run on host-mock. For hardware or FSim, point
`HART_PACKAGE_DIR` at a prefix built for `hw`, `sim` or `all`; `HA_BACKEND`
then picks the backend at run time.

## Quick start

```c
#include <kccl/kccl.h>
#include <kccl/kccl_plugin_lpu_ext.h>     /* link -lkccl_plugin_lpu */

/* On each rank's own thread: */
kccl_config_t cfg = { .device_type = KCCL_DEVICE_KNPU, .device_id = lpu,
                      .max_buffer_size = 16u << 20 };
kccl_comm_create(&comm, nranks, rank, kccl_plugin_register(), &cfg);
kccl_mem_alloc(&mem, &recvbuf, bytes, KCCL_MEM_DEVICE, comm);
kccl_lpu_bootstrap(comm, recvbuf, bytes, allgather, ctx);   /* every rank */
kccl_lpu_memcpy_h2d(recvbuf, 0, host, bytes);
kccl_allreduce(recvbuf, recvbuf, count, KCCL_DTYPE_FLOAT16, KCCL_REDUCE_SUM, comm, NULL);
kccl_lpu_memcpy_d2h(host, recvbuf, 0, bytes);
```

- Pass the plugin's own `kccl_plugin_register()` table to `kccl_comm_create`.
  The core finds the plugin's extensions through it. A copy of the table in
  another binary gets none, and `kccl_comm_create` then fails (the core asks
  for host scratch, which the plugin refuses).
- `kccl_comm_create` binds the calling thread to `cfg.device_id`
  (`HaSetDevice`). Create, allocate and run collectives on that thread:
  `kccl_mem_alloc` allocates on the LPU of the thread's last communicator.
  Copies, frees and `kccl_lpu_memcpy_*` also work from other threads; the
  plugin binds the thread to the buffer's LPU for the call and restores it.
- Several ranks can share an LPU: give them the same `device_id` and set
  `kccl_comm_set_rank_device()` for every rank before `kccl_lpu_bootstrap`.
- Set `cfg.max_buffer_size`: it is the scratch allocated on the LPU per
  communicator (256 MiB if left 0).

## Buffer contract

- Every buffer is an interleaved HART allocation — `kccl_mem_alloc` with
  `KCCL_MEM_DEVICE`, or `HaMemAlloc(..., true)` followed by
  `kccl_mem_register` — and holds its bytes in the **DramWordInterleaved**
  order: logical 64-byte word *w* is in DRAM channel *w* % 8. That is the
  order of LCCL, torch_ha tensors and Legato kernels. A plain `HaMemCpy`
  writes a different order; use `kccl_lpu_memcpy_h2d/d2h` or `HaMemCpyNd`
  with `HaBuildDeviceTensorLayout(DramWordInterleaved, ...)`.
- Logical byte *off* of a buffer at device address *b* is at
  *b* + *off* / 8 for multiples of 512 (`kccl_lpu_ptr`).
- Copies and reductions move whole 512-byte rows. Collectives take sizes
  that are multiples of 512 bytes (per rank for AllGather, ReduceScatter and
  AllToAll) and return `KCCL_ERR_NOT_SUPPORTED` on every rank otherwise.
- The plugin checks every access against the buffers it knows and refuses
  one that does not lie inside, because HART checks only where a copy starts.
- `KCCL_MEM_HOST` allocations are refused.

## Reduction and copies

| Mode (`KCCL_LPU_REDUCE`) | How | dtype × op |
|--------------------------|-----|------------|
| `auto` (default) | `kernel` on hw and sim; `host` on host-mock, limited to what the kernels take | fp16/bf16 × SUM, PROD |
| `kernel` | Legato `recvReduceCopy*` kernels, at most 1024 rows per launch | fp16/bf16 × SUM, PROD |
| `host` | Host-mock only: combines the channel images in place | every dtype × SUM, PROD, MAX, MIN |
| `staged` | Any backend: both operands to the host, combine, result back | every dtype × SUM, PROD, MAX, MIN |

In `kernel` mode the plugin decides at `kccl_comm_create`, per LPU, whether
the kernels can run there: the embedded set must be for the LPU's chip
(`KCCL_LPU_KERNEL_CHIP`), the four files must be readable when
`KCCL_LPU_KERNEL_DIR` is set, and HART must build Legato launch arguments
(`HA_TOOLCHAIN=1`). If not, it says why and every reducing collective returns
`KCCL_ERR_NOT_SUPPORTED` on every rank before any data moves.

On FSim (EVT0) the kernels round each fp16/bf16 addition to nearest even, as
the `host` and `staged` modes do.

AVG is refused by the core (its final scaling would read device memory), as
are `kccl_reduce` and the hierarchical AllReduce. One-shot AllReduce on such a
communicator adds the operands in rank order on every rank, so all ranks get
the same bits.

Copies between buffers on one LPU are a single `HaMemCpyNd`. Copies between
LPUs go through host memory (`KCCL_LPU_P2P=relay`): HART refuses them on
host-mock and sim, and on hardware its synchronous form is the same relay.
`KCCL_LPU_P2P=direct` (hw only) hands them to HART instead.

## Environment

| Variable | Meaning | Default |
|----------|---------|---------|
| `HA_BACKEND` | HART backend: `host` (host-mock), `sim`, `hw` | the prefix's backend if it has one; required with a prefix serving several (`HART_BUILD_BACKEND=all`) |
| `HA_MOCK_DEVICE_COUNT` | Host-mock LPUs (1-8) | HART's default |
| `HA_MOCK_MAX_CHANNEL_DRAM_SIZE` | Host-mock bytes per DRAM channel (×8 per LPU) | 64 MiB |
| `HA_TOOLCHAIN` | HART launch-argument toolchain; `1` = Legato (needed on debug HART builds) | Legato on release builds |
| `KCCL_LPU_REDUCE` | `auto`, `kernel`, `host`, `staged` (table above) | `auto` |
| `KCCL_LPU_P2P` | `relay` or `direct` | `relay` |
| `KCCL_LPU_MAX_ROWS` | Rows per kernel launch, 1-1024 | 1024 |
| `KCCL_LPU_KERNEL_DIR` | Load `<name>.bin` from this directory instead of the embedded kernels | unset |
| `KCCL_LPU_STAGE_BYTES` | Host staging per piece of a relayed copy or staged reduce, a multiple of 512 | 4 MiB |

The plugin prints one line at the first `kccl_comm_create` with the backend,
the reduce mode, the kernels and the DRAM geometry. A combination that cannot
work (for example `KCCL_LPU_REDUCE=kernel` on host-mock, where a launch fails
and leaves the thread's stream failed) makes `kccl_comm_create` fail.

## Tests

`tests/test_lpu_plugin.c` runs every collective on host-mock with one LPU per
rank (relayed copies) and with all ranks on one LPU (same-device copies), in
three ctest variants: the device contract, `KCCL_LPU_REDUCE=staged` with a
64 KiB stage, and the ring only with a 128 KiB stage (so relays go in many
pieces). The command line tells each run what the plugin must report, and
every knob is set in each variant. They are registered when the HART prefix
ships the host backend:

```sh
ctest --test-dir build -L lpu --output-on-failure
```

`tests/test_device_layout.c` checks the core's device-memory path without HART,
on a test-only plugin that models the interleaved layout.

## Limits and open points

- One process. HART has no IPC, so ranks in other processes would need a
  staging transport (the design's M5).
- Every primitive is synchronous; streams passed to collectives are ignored
  and `kccl_stream_adopt` is not supported.
- Verified on host-mock, on FSim (EVT0, kernel reduce, 2 ranks on one device)
  and on 4 LPUs (EVT0, one LPU per rank and all ranks on one LPU). Not yet
  measured: the cost of relayed copies. `KCCL_LPU_P2P=direct` has not run on
  hardware.
- Several ranks may share an LPU; launches on one LPU are serialized.
- The embedded kernels are built for one chip (`KCCL_LPU_KERNEL_CHIP`); on
  another, a launch fails with `HaKernelNoBinaryForDevice`.
