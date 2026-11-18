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
LCCL, rather than handing whole collectives to LCCL. Scope: LPU hardware
only, one process, one thread per rank, any number of ranks per LPU.

## Build

The plugin needs HART's CMake package with the hw backend: the directory of
the installed `hart` Python package, which holds `cmake/hartConfig.cmake`.

```sh
HART_DIR=$(python3 -c "import importlib.util, pathlib; \
print(pathlib.Path(importlib.util.find_spec('hart').origin).parent)")
cmake -S . -B build -DKCCL_BUILD_LPU_PLUGIN=ON -DHART_PACKAGE_DIR=$HART_DIR \
  -DKCCL_LPU_LEGATO_BIN_DIR=<directory of the reduce kernels>
cmake --build build -j
```

| CMake variable | Meaning | Default |
|----------------|---------|---------|
| `KCCL_BUILD_LPU_PLUGIN` | Build the plugin | `OFF` |
| `HART_PACKAGE_DIR` | HART package directory, with the hw backend (required with the plugin) | none |
| `KCCL_LPU_LEGATO_BIN_DIR` | Directory of `recvReduceCopy{,Bf16,Prod,ProdBf16}.bin`, embedded with `hart_add_kernel_library` | empty: no embedded kernels |
| `KCCL_LPU_KERNEL_CHIP` | `HaDeviceVersion` the embedded kernels were built for | `BerthaCloudEVT0` |

If the HART package has backends besides hw, set `HA_BACKEND=hw` at run time.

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
| `kernel` (default) | Legato `recvReduceCopy*` kernels on the LPU, at most 1024 rows per launch | fp16/bf16 × SUM, PROD |
| `staged` | Both operands to the host, combined there, the result back | every dtype × SUM, PROD, MAX, MIN |

In `kernel` mode the plugin decides at `kccl_comm_create`, per LPU, whether
the kernels can run there: the embedded set must be for the LPU's chip
(`KCCL_LPU_KERNEL_CHIP`), the four files must be readable when
`KCCL_LPU_KERNEL_DIR` is set, and HART must build Legato launch arguments
(`HA_TOOLCHAIN=1`). If not, it says why and every reducing collective returns
`KCCL_ERR_NOT_SUPPORTED` on every rank before any data moves.

The kernels round each fp16/bf16 addition to nearest even, as the `staged`
mode does.

AVG is refused by the core (its final scaling would read device memory), as
are `kccl_reduce` and the hierarchical AllReduce. One-shot AllReduce on such a
communicator adds the operands in rank order on every rank, so all ranks get
the same bits.

Copies between buffers on one LPU are a single `HaMemCpyNd`. Copies between
LPUs go through host memory in pieces of `KCCL_LPU_STAGE_BYTES`
(`KCCL_LPU_P2P=relay`), as HART's own synchronous cross-device copy does.
`KCCL_LPU_P2P=direct` hands them to HART instead.

## Environment

| Variable | Meaning | Default |
|----------|---------|---------|
| `HA_BACKEND` | HART backend; the plugin runs only with `hw` | unset: needed only when the HART package has backends besides hw |
| `HA_TOOLCHAIN` | HART launch-argument toolchain; `1` = Legato (needed on debug HART builds) | Legato on release builds |
| `KCCL_LPU_REDUCE` | `kernel` or `staged` (table above) | `kernel` |
| `KCCL_LPU_P2P` | `relay` or `direct` | `relay` |
| `KCCL_LPU_MAX_ROWS` | Rows per kernel launch, 1-1024 | 1024 |
| `KCCL_LPU_KERNEL_DIR` | Load `<name>.bin` from this directory instead of the embedded kernels | unset |
| `KCCL_LPU_STAGE_BYTES` | Host staging per piece of a relayed copy or staged reduce, a multiple of 512 | 4 MiB |

The plugin prints one line at the first `kccl_comm_create` with the reduce
mode, the kernels and the DRAM geometry. A setting it cannot use (an unknown
value, or `HA_BACKEND` other than `hw`) makes `kccl_comm_create` fail.

## Tests

`tests/test_lpu_plugin.c` runs every collective with one LPU per rank (copies
relayed between LPUs) and with all ranks on one LPU (same-device copies). It
needs LPUs, so ctest does not run it. On a host with 4 LPUs, run it in three
configurations; each command line tells the test what the plugin must report:

```sh
build/tests/test_lpu_plugin --reduce=kernel --contract=1 --min-devices=4
KCCL_ONESHOT_MAX=0 KCCL_TWOSHOT_MAX=0 KCCL_LPU_STAGE_BYTES=131072 \
  build/tests/test_lpu_plugin --reduce=kernel --contract=1 --min-devices=4
KCCL_LPU_REDUCE=staged KCCL_LPU_STAGE_BYTES=65536 \
  build/tests/test_lpu_plugin --reduce=staged --contract=0 --min-devices=4
```

The second forces AllReduce onto the ring and the third reduces on the host;
both shrink the staging, so copies between LPUs go in many pieces.

`tests/test_device_layout.c` checks the core's device-memory path without HART,
on a test-only plugin that models the interleaved layout.

## Limits and open points

- One process. HART has no IPC, so ranks in other processes would need a
  staging transport.
- Every primitive is synchronous; streams passed to collectives are ignored
  and `kccl_stream_adopt` is not supported.
- Verified on 4 LPUs (EVT0) in the three test configurations above. Not yet
  measured: the cost of relayed copies. `KCCL_LPU_P2P=direct` has not been
  run.
- Several ranks may share an LPU; launches on one LPU are serialized.
- The embedded kernels are built for one chip (`KCCL_LPU_KERNEL_CHIP`); on
  another, a launch fails with `HaKernelNoBinaryForDevice`.
