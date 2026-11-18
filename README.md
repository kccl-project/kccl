# KCCL — Korean Collective Communication Library

KCCL is a vendor-neutral, plugin-based collective communication library for
heterogeneous AI accelerators. It is developed by a consortium of the
Electronics and Telecommunications Research Institute (ETRI), HyperAccel and
MangoBoost:

| Consortium member | Role |
|---------|------|
| **ETRI** | Framework core (collective algorithms, plugin interface, hierarchical AllReduce), CPU and GPU plugins, Python and PyTorch bindings |
| **HyperAccel** | K-NPU plugin that attaches HyperAccel's NPU to KCCL |
| **MangoBoost** | K-DPU plugin that attaches MangoBoost's DPU to KCCL |

The framework separates *algorithms* from *transports*. A small set of eight
primitives (`put`, `get`, `signal`, `wait`, `read`, `write`, `reduce`,
`broadcast`) is the only contract between the hardware-independent collective
algorithms and a device plugin. The repository ships two plugins:

| Plugin | Transport | Library |
|--------|-----------|---------|
| CPU    | POSIX shared memory + C11 atomics (reference implementation) | `libkccl_plugin_cpu.so` |
| GPU    | Intra-node: CUDA peer-to-peer (NVLink / PCIe) and CUDA IPC across processes | `libkccl_plugin_gpu.so` |
|        | Inter-node: GPUDirect RDMA over InfiniBand (RC queue pairs, `libibverbs`) | `libkccl_plugin_gpu_ib.so` |

The GPU plugin's inter-node transport is built as its own shared object
(`KCCL_BUILD_GPU_IB_PLUGIN=ON`) because it needs `libibverbs`; InfiniBand is not a
device of its own, it is the link the GPU plugin uses between nodes.

On top of the primitives KCCL provides ring and direct-exchange AllReduce,
AllGather, ReduceScatter, Broadcast, Reduce, AllToAll and Barrier, plus a
**topology-aware hierarchical AllReduce** that composes several
communicators (NVLink clique → cross-clique PCIe → inter-node InfiniBand) so
that only 1/(n₀·…·n_{l-1}) of the data crosses level *l*.

This is the implementation evaluated in the paper
*"HACCL: A Plugin-Based Heterogeneous AI Accelerator Collective Communication
Library"* (IEEE Computer Architecture Letters, 2026, early access, doi:10.1109/LCA.2026.3749609). The library, its
plugins, the micro-benchmarks and the measurement scripts used for the
evaluation are all in this repository, including the vLLM all-reduce
backend used for the end-to-end inference experiment (see
[vLLM integration](#vllm-integration)). The release that
reproduces the paper's results is tagged `cal2026`; `main` has changed since.
To reproduce the paper, follow [reproduce/cal2026](reproduce/cal2026/README.md).

For contribution instructions, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Contents

- [KCCL — Korean Collective Communication Library](#kccl--korean-collective-communication-library)
  - [Contents](#contents)
  - [Architecture](#architecture)
  - [Repository layout](#repository-layout)
  - [Requirements](#requirements)
  - [Building](#building)
  - [Installing](#installing)
  - [Running the tests](#running-the-tests)
  - [Examples](#examples)
    - [C examples (CPU)](#c-examples-cpu)
    - [C/CUDA examples (GPU)](#ccuda-examples-gpu)
    - [Multi-node examples (MPI + InfiniBand)](#multi-node-examples-mpi--infiniband)
    - [Python examples](#python-examples)
    - [PyTorch backend](#pytorch-backend)
  - [Benchmark scripts](#benchmark-scripts)
  - [vLLM integration](#vllm-integration)
  - [Environment variables](#environment-variables)
  - [Writing a plugin](#writing-a-plugin)
  - [Documentation](#documentation)
  - [Contributing](#contributing)
  - [License](#license)
  - [Acknowledgement](#acknowledgement)
  - [Citation](#citation)
  - [Consortium](#consortium)
  - [Contact](#contact)

---

## Architecture

KCCL is organised in four software layers between the AI framework and the
vendor SDKs. Layer numbers follow the paper.

```
┌───────────────────────────────────────────────────────────────────────────────┐
│  AI Framework     PyTorch (torch.distributed backend) · vLLM · SGLang · …     │
├───────────────────────────────────────────────────────────────────────────────┤
│  KCCL  (this repository)                                                      │
│                                                                               │
│  L4  CCL API          allreduce · reducescatter · allgather · alltoall        │
│                       broadcast · reduce · barrier                            │
│  ───────────────────────────────────────────────────────────────────────────  │
│  L3  CCL Algorithm    Ring · Recursive Halving · Recursive Doubling · Tree    │
│      (hardware-       Pairwise · Direct exchange · Topology-aware             │
│       agnostic)       hierarchical (reduce-scatter down, all-gather up)       │
│  ───────────────────────────────────────────────────────────────────────────  │
│  L2  CCL Abstraction  put · get · signal · wait · read · write · reduce ·     │
│      Framework        broadcast  —  the 8 primitives are the entire           │
│                       hardware abstraction layer (kccl_plugin_ops_t)          │
├────────────┬──────────┬──────────┬──────────┬──────────┬──────────┬───────────┤
│  L1  CCL   │   CPU    │   GPU    │   NPU    │   DPU    │   PIM    │ 3rd-party │
│      Plugin│  plugin  │  plugin  │  plugin  │  plugin  │  plugin  │   plugin  │
│            │          │          │ template │ template │  · · ·   │   · · ·   │
├────────────┼──────────┼──────────┼──────────┼──────────┼──────────┼───────────┤
│  Vendor SDK│POSIX shm │ CUDA P2P │ NPU SDK  │ DPU SDK  │ PIM SDK  │   vendor  │
│            │C11 atomic│ CUDA IPC │HyperAccel│MangoBoost│  · · ·   │    SDK    │
│            │ pthreads │ IB Verbs │  · · ·   │  · · ·   │          │   · · ·   │
├────────────┼──────────┼──────────┼──────────┼──────────┼──────────┼───────────┤
│  Hardware  │ x86 CPU  │NVIDIA GPU│  K-NPU   │  K-DPU   │   PIM    │   · · ·   │
├────────────┴──────────┴──────────┴──────────┴──────────┴──────────┴───────────┤
│  Interconnect         PCIe · NVLink · InfiniBand · Ethernet · vendor link · … │
└───────────────────────────────────────────────────────────────────────────────┘
      · · ·  planned or vendor-supplied
```

- **L4, CCL API** (`include/kccl/kccl.h`): the seven collectives an
  application or framework calls; a drop-in replacement for a vendor CCL.
- **L3, CCL Algorithm** (`src/core/kccl_collectives.c`): each collective as a
  hardware-agnostic algorithm family, written only against the primitives
  below. Choosing the family here rather than in the plugin lets one
  interface serve both latency-bound and bandwidth-bound message sizes:
  ring or direct exchange for the flat case, and the topology-aware
  hierarchical AllReduce that reduce-scatters down a level hierarchy
  (NVLink clique → cross-clique PCIe → inter-node InfiniBand) and
  all-gathers back up, so only 1/(n₀·…·n_{l-1}) of the data crosses level *l*.
- **L2, CCL Abstraction Framework** (`include/kccl/kccl_primitives.h`,
  `src/core/kccl_core.c`): the eight primitives (`put`, `get`, `signal`,
  `wait`, `read`, `write`, `reduce`, `broadcast`) plus lifecycle, memory,
  channel and semaphore hooks, exposed as plain C function pointers in
  `kccl_plugin_ops_t`. This table is the entire hardware abstraction layer;
  dispatch through it costs one indirect call.
- **L1, CCL Plugin** (`src/plugins/`): one implementation of the table per
  device type through its vendor SDK. The CPU and GPU plugins are complete;
  the GPU plugin has an intra-node CUDA path and an inter-node GPUDirect
  RDMA path (`gpu_ib`). The NPU and DPU plugins are templates with CPU
  fallbacks that HyperAccel and MangoBoost fill in with their SDKs; PIM and
  further third-party devices attach the same way.

A plugin exports one symbol, `kccl_plugin_register()`, returning its ops
table. The framework loads it with `dlopen`, creates a communicator over it,
and every collective is then expressed purely in terms of the eight
primitives. The plugin never sees the algorithm; the algorithm never sees
the hardware. A multi-node AllReduce is composed at L3 from several
communicators, each level possibly served by a different plugin or
transport, so L4 still issues one call.

---

## Repository layout

```
kccl/
├── include/kccl/
│   ├── kccl_types.h            Result codes, device / data types, config
│   ├── kccl_primitives.h       The 8 primitives and the plugin ops table
│   ├── kccl.h                  Public API: lifecycle, communicators, collectives
│   └── kccl_hier.h             Legacy 3-step hierarchical AllReduce helper API
├── src/
│   ├── core/
│   │   ├── kccl_core.c         Plugin loading, communicators, bootstrap
│   │   ├── kccl_collectives.c  Hardware-independent collective algorithms
│   │   └── kccl_hier.c         Legacy hierarchical AllReduce helper
│   └── plugins/
│       ├── cpu/kccl_plugin_cpu.c      CPU reference plugin
│       ├── gpu/kccl_plugin_gpu.cpp    CUDA plugin (compiled as CUDA when available)
│       ├── gpu_ib/kccl_plugin_gpu_ib.cu  GPU inter-node transport (GPUDirect RDMA)
│       ├── npu/kccl_plugin_npu.c      K-NPU plugin template (CPU fallback until an SDK is linked)
│       └── dpu/kccl_plugin_dpu.c      K-DPU plugin template (CPU fallback until an SDK is linked)
├── bindings/python/
│   ├── kccl.py                 ctypes bindings
│   └── kccl_torch.py           torch.distributed backend ("kccl")
├── integrations/vllm/          vLLM tensor-parallel all-reduce backend + installer
├── examples/                   C / CUDA / Python examples and benchmarks
├── tests/                      Unit tests and micro-benchmarks (ctest)
├── scripts/                    Sweep scripts that reproduce the evaluation
├── reproduce/cal2026/          One-shot reproduction of the paper: driver, plotters, recorded results
├── docs/
│   ├── plugin_guide.md                 Plugin developer guide (Korean)
│   ├── primitives_and_collectives.md   Primitive semantics and algorithms (Korean)
│   ├── usage_manual_ko.md              C / Python usage manual (Korean)
│   └── examples/                       Minimal ctypes / torchrun programs
├── hostfile.example            Template for the two-node runs
└── CMakeLists.txt
```

---

## Requirements

| Component | Version | Needed for |
|-----------|---------|-----------|
| Linux (x86-64) | — | all builds (the CPU plugin uses POSIX shm, `eventfd` and `librt`) |
| GCC / G++ | ≥ 9 | all builds |
| CMake | ≥ 3.18 | all builds |
| CUDA Toolkit | ≥ 12.0 | GPU plugin, GPU examples and tests |
| NVIDIA driver | matching the toolkit | GPU plugin at run time |
| Open MPI | ≥ 4.0 | multi-process and multi-node examples |
| `libibverbs-dev` (rdma-core / MLNX OFED) | — | GPU inter-node transport (`KCCL_BUILD_GPU_IB_PLUGIN`) |
| `nvidia-peermem` kernel module | — | GPUDirect RDMA at run time |
| Python 3.8+, NumPy | — | Python bindings |
| PyTorch (CUDA build) | ≥ 2.0 | `torch.distributed` backend and GPU Python examples |

The default CUDA architectures are `80-real;86-real` (A100 / RTX A5000 class).
For other GPUs pass `-DCMAKE_CUDA_ARCHITECTURES=<sm>` or edit the
`CUDA_ARCHITECTURES` properties in the CMake files.

---

## Building

```bash
git clone https://github.com/kccl-project/kccl.git kccl
cd kccl
mkdir build && cd build

# CPU plugin only
cmake .. -DCMAKE_BUILD_TYPE=Release -DKCCL_BUILD_GPU_PLUGIN=OFF

# CPU + GPU plugins (default when a CUDA toolkit is found)
cmake .. -DCMAKE_BUILD_TYPE=Release

# CPU + GPU plugins with the GPU inter-node (InfiniBand) transport (needs libibverbs-dev)
cmake .. -DCMAKE_BUILD_TYPE=Release -DKCCL_BUILD_GPU_IB_PLUGIN=ON

make -j"$(nproc)"
```

CMake options:

| Option | Default | Description |
|--------|---------|-------------|
| `KCCL_BUILD_GPU_PLUGIN` | `ON` | Build the CUDA plugin (falls back to a stub if CUDA is missing) |
| `KCCL_BUILD_GPU_IB_PLUGIN`  | `OFF` | Build the GPU plugin's inter-node GPUDirect RDMA transport (requires CUDA and libibverbs) |
| `KCCL_BUILD_NPU_PLUGIN` | `OFF` | Build the K-NPU plugin template; links the vendor SDK from `NPU_SDK_ROOT` if present, otherwise CPU fallback |
| `KCCL_BUILD_DPU_PLUGIN` | `OFF` | Build the K-DPU plugin template; links the vendor SDK from `DPU_SDK_ROOT` if present, otherwise CPU fallback |
| `KCCL_BUILD_TESTS`      | `ON` | Build the tests under `tests/` |
| `KCCL_BUILD_EXAMPLES`   | `ON` | Build the examples under `examples/` |
| `KCCL_BUILD_SHARED_LIBS`| `ON` | Build `libkccl` as a shared library |

Build products:

```
build/libkccl.so                 core framework
build/libkccl_plugin_cpu.so      CPU plugin
build/libkccl_plugin_gpu.so      GPU plugin           (KCCL_BUILD_GPU_PLUGIN=ON)
build/libkccl_plugin_gpu_ib.so   GPU inter-node transport (KCCL_BUILD_GPU_IB_PLUGIN=ON)
build/examples/*                 example binaries
build/tests/*                    test binaries
```

MPI-based examples are built automatically when `find_package(MPI)` succeeds.

---

## Installing

```bash
cd build
sudo cmake --install . --prefix /usr/local
sudo ldconfig
```

This installs the headers to `/usr/local/include/kccl/` and the libraries
to `/usr/local/lib/kccl/`. Programs that use the build tree directly should
set `LD_LIBRARY_PATH=/path/to/kccl/build` instead.

To compile your own program against an installed KCCL:

```bash
gcc  myapp.c  -I/usr/local/include -L/usr/local/lib/kccl -lkccl -lkccl_plugin_cpu -lpthread -o myapp
nvcc myapp.cu -I/usr/local/include -L/usr/local/lib/kccl -lkccl -lkccl_plugin_gpu -lcudart -o myapp_gpu
```

Minimal C and CUDA programs are provided in `docs/examples/myapp.c` and
`docs/examples/myapp.cu`.

---

## Running the tests

```bash
cd build
ctest --output-on-failure          # everything that was built

./tests/test_primitives            # the 8 primitives, CPU plugin
./tests/test_collectives           # collective correctness, CPU plugin
./tests/test_plugin_load           # dlopen / symbol lookup
./tests/test_allreduce_multirank   # 2-rank AllReduce / AllGather / Barrier
./tests/test_bandwidth             # CPU put/get bandwidth
./tests/test_gpu_primitives        # GPU plugin primitives, single GPU (self-loopback)
./tests/test_gpu_p2p               # GPU P2P bandwidth matrix (2+ GPUs)
```

---

## Examples

All examples are built into `build/examples/`. Unless stated otherwise they
run without arguments. Positional arguments are shown with their defaults.

### C examples (CPU)

```bash
cd build/examples

./hello_kccl                         # walks through the 8 primitives on one rank
./allreduce_example                  # 2-rank AllReduce (pthreads)
./kccl_all_collectives               # AllReduce/AllGather/ReduceScatter/Broadcast/Barrier
./allreduce_bench [nranks=4] [nelem=1048576] [iters=100]
```

Expected output of `allreduce_example`:

```
[rank 0] AllReduce SUM: 3.0  (expected: 3)  PASS
[rank 1] AllReduce SUM: 3.0  (expected: 3)  PASS
```

### C/CUDA examples (GPU)

Requires at least two NVIDIA GPUs in one node. Rank *r* uses CUDA device *r*.

```bash
cd build/examples

./allreduce_example_gpu              # 2-GPU AllReduce through the public API
./kccl_all_collectives_gpu           # every collective on 2 GPUs
./allreduce_fp16_test                # FP16 / BF16 AllReduce correctness
./allreduce_gpu [nelem=1048576] [iters=100] [warmup=20]
                                     # ring AllReduce driven directly with primitives

# Flat ring AllReduce bandwidth, multi-channel, N GPUs in one process
./allreduce_gpu_api [nelem=1048576] [iters=100] [warmup=20] [n_chan=4] [nranks=2]

# Topology-aware hierarchical AllReduce (NVLink clique -> cross-clique PCIe).
# Picks the flat path below KCCL_TOPO_HIER_MIN bytes and the hierarchy above it.
./allreduce_topo_intra [nelem=1048576] [iters=50] [warmup=15] [nranks=4]
```

Every bandwidth benchmark prints `Avg latency`, `AlgoBW` and `BusBW`, the same
definitions as `nccl-tests`, so the numbers are directly comparable.

### Multi-node examples (MPI + InfiniBand)

These need Open MPI and, for the GPU ones, the GPU inter-node transport
(`-DKCCL_BUILD_GPU_IB_PLUGIN=ON`), `libibverbs` and the `nvidia-peermem` module on
every node. Copy `hostfile.example` to `hostfile` and enter your nodes.

```bash
# CPU plugin AllReduce over POSIX shm inside each node, MPI only for bootstrap.
# Prints KCCL and MPI_Allreduce side by side.
mpirun -np 4 --map-by core --bind-to core \
    ./allreduce_cpu_shm [nelem=262144] [iters=100] [warmup=20]

# 2 nodes x 4 GPUs, three-level hierarchy: NVLink -> PCIe -> InfiniBand.
# One MPI process per GPU; world size must be 8.
mpirun -np 8 --hostfile hostfile --map-by ppr:4:node --bind-to none \
    -x LD_LIBRARY_PATH -x KCCL_IB_DEV=mlx5_0 \
    ./allreduce_topo_inter [nelem=1048576] [iters=50] [warmup=15]

# 2 nodes x 1 GPU, legacy 3-step hierarchy (intra RS -> inter AR -> intra AG)
mpirun -np 2 -H node0:1,node1:1 --map-by node -x LD_LIBRARY_PATH \
    ./allreduce_hier [nelem=1048576] [iters=200] [warmup=50] [ib_dev] [ib_port=1]

# Stand-alone GPUDirect RDMA ring AllReduce written directly on libibverbs
# (no KCCL plugin), useful for validating the fabric: N ranks, 2 <= N <= 8.
mpirun -np 2 --hostfile hostfile --map-by slot \
    ./allreduce_ib_nranks [nelem=4194304] [iters=100] [warmup=20] [ib_dev=mlx5_0] [ib_port=1]

# CPU plugin + MPI transport hybrid (reduce in KCCL, transfer in MPI);
# sweep=1 runs a size sweep instead of a single size
mpirun -np 4 --hostfile hostfile ./allreduce_mpi [nelem=1048576] [iters=50] [warmup=10] [sweep=0]
```

`allreduce_topo_inter` selects the IB device with `KCCL_IB_DEV`
(default `mlx5_0`). Both nodes must run the same binary and the same
environment.

### Python examples

The bindings are plain `ctypes`; nothing needs to be compiled. Point
`PYTHONPATH` at `bindings/python` and `LD_LIBRARY_PATH` at the build tree
(or install KCCL system-wide).

```bash
export PYTHONPATH=$PWD/bindings/python
export LD_LIBRARY_PATH=$PWD/build:$LD_LIBRARY_PATH

python3 examples/allreduce_example.py          # 2 ranks, NumPy, CPU plugin
python3 examples/kccl_all_collectives.py       # every collective, CPU plugin
python3 examples/allreduce_example_gpu.py      # 2 GPUs, PyTorch tensors, GPU plugin
python3 examples/kccl_all_collectives_gpu.py   # every collective on 2 GPUs

python3 docs/examples/hello_ctypes.py          # smallest possible program
python3 docs/examples/hello_ctypes_gpu.py
```

A minimal program:

```python
import threading, numpy as np
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap, OP_SUM

nranks = 2
boot   = ThreadBootstrap(nranks)

def worker(rank):
    buf  = np.full(1024, rank + 1, dtype=np.float32)
    comm = KCCLComm.setup_intraprocess(nranks, rank, KCCLPlugin("cpu"),
                                       buf.ctypes.data, buf.nbytes, boot)
    comm.allreduce_numpy(buf, op=OP_SUM)      # in place
    print(f"rank{rank}: {buf[0]}")            # 3.0 on both ranks
    comm.destroy()

ts = [threading.Thread(target=worker, args=(r,)) for r in range(nranks)]
for t in ts: t.start()
for t in ts: t.join()
```

### PyTorch backend

`bindings/python/kccl_torch.py` registers KCCL as a `torch.distributed`
backend named `"kccl"`. Processes are launched with `torchrun`; GPU memory is
shared between processes through CUDA IPC.

```bash
export PYTHONPATH=$PWD/bindings/python
export LD_LIBRARY_PATH=$PWD/build:$LD_LIBRARY_PATH

# GPU plugin, 2 GPUs, one process per GPU
torchrun --nproc_per_node=2 docs/examples/hello_torchrun_gpu.py
torchrun --nproc_per_node=2 examples/kccl_torch_allreduce.py

# CPU plugin inside one process (thread per rank), no torchrun needed
python3 docs/examples/hello_torch_pg.py
```

Multi-process operation is supported for the GPU plugin (CUDA IPC). For the
CPU plugin the backend currently supports the single-process, thread-per-rank
mode only; multi-process CPU jobs should use the MPI examples instead.

```python
import torch, torch.distributed as dist
from kccl_torch import register_kccl_backend, DEVICE_GPU

register_kccl_backend(plugin_name="gpu", device=DEVICE_GPU)
dist.init_process_group(backend="kccl")

t = torch.ones(1024, device=f"cuda:{dist.get_rank()}")
dist.all_reduce(t, op=dist.ReduceOp.SUM)
```

Supported operations: `all_reduce`, `all_gather`, `all_gather_into_tensor`,
`reduce_scatter`, `reduce_scatter_tensor`, `broadcast`, `barrier`.

---

## Benchmark scripts

`scripts/` contains the drivers that produced the evaluation. Each script
prints a table and writes a timestamped CSV under `results/`. Configurable
variables are documented in each script header; the common ones are
`KCCL_ROOT` (repository root, auto-detected), `BUILD` (build directory,
default `$KCCL_ROOT/build`), `KCCL_CSV_DIR` (default `$KCCL_ROOT/results`),
`KCCL_HOSTFILE` (default `$KCCL_ROOT/hostfile`), `KCCL_ITERS` and
`KCCL_WARMUP`. The NCCL baseline script additionally takes the location of
`nccl-tests` builds through `NCCL_TESTS_*` variables.

| Script | What it measures |
|--------|------------------|
| `bench_cpu_shm_sweep.sh [BUILD] [NP] [intra\|inter]` | CPU plugin vs `MPI_Allreduce`, 1 KB – 128 MB, one node or two |
| `bench_kccl_topo_sweep.sh [BUILD] [NRANKS]` | Intra-node hierarchical AllReduce sweep (`allreduce_topo_intra`) |
| `bench_kccl_topo_inter_sweep.sh [BUILD]` | 2 × 4 GPU three-level hierarchy sweep (`allreduce_topo_inter`) |
| `bench_nccl_baseline.sh [intra\|inter\|all]` | NCCL baseline with `nccl-tests` on the same shapes |
| `bench_primitive_overhead.sh` / `_avg.sh` | Dispatch cost of the plugin function-pointer table vs direct calls (CPU) |
| `bench_primitive_overhead_ib.sh` | Same comparison on the GPU inter-node transport vs raw `libibverbs` |
| `profile_hier_levels.sh [BUILD] [NELEM] [PROXY]` | One `allreduce_topo_inter` run with `KCCL_HIER_PROFILE=1`, printing the per-level time breakdown |
| `bench_fig4_bestof.sh` + `fig4_bestof.py` | CPU plugin vs the best of several Open MPI configurations per size (paper Fig. 4) |
| `bench_vllm_e2e.sh` | End-to-end vLLM inference, KCCL backend vs NCCL (needs `integrations/vllm` installed) |
| `bench_vllm_graphmode.sh` | NCCL baseline of the vLLM sweep with CUDA graphs on, as a reference |
| `run_fig6a_instances.sh` | vLLM prefill throughput across 9 fresh engine instances |
| `check_hier_correctness.sh` | Pushes mixed tensor shapes through the vLLM backend on 4 GPUs and counts wrong results (needs `integrations/vllm` installed) |
| `cleanup_cpu_shm.sh` | Removes stale processes and `/dev/shm` segments after an aborted CPU run |

Example:

```bash
KCCL_HOSTFILE=$PWD/hostfile bash scripts/bench_kccl_topo_inter_sweep.sh $PWD/build
```

To reproduce every figure and table of the paper in one go, with the exact
settings and the mapping from script to figure, see
[reproduce/cal2026/README.md](reproduce/cal2026/README.md).

---

## vLLM integration

`integrations/vllm/` routes vLLM's tensor-parallel AllReduce through KCCL
instead of NCCL, leaving every other collective on NCCL. It consists of a
backend module, an installer that inserts three hooks into an installed vLLM
(0.8.5 validated, revertible with `--revert`), examples, and a pinned
requirements file. The backend, module and environment variables carry the
paper's name for the library, HACCL.

```bash
$HOME/venv-vllm/bin/pip install -r integrations/vllm/requirements-vllm-0.8.5.txt
$HOME/venv-vllm/bin/python integrations/vllm/patch_vllm.py

export VLLM_USE_HACCL_ALLREDUCE=1 VLLM_HACCL_STRICT=1 \
       VLLM_HACCL_PYTHON_PATH=$PWD/bindings/python LD_LIBRARY_PATH=$PWD/build
cd integrations/vllm
torchrun --nproc-per-node=2 examples/test_tp_allreduce.py        # all-reduce only, ~10 s
python examples/demo_infer.py --tp 2 --prompt "San Francisco is" # end-to-end demo
```

`scripts/bench_vllm_e2e.sh` runs the prefill / decode throughput comparison
against NCCL for the single-node (TP=4) and two-node (TP=4, PP=2)
configurations. See [integrations/vllm/README.md](integrations/vllm/README.md)
for installation, environment variables, the two-node Ray setup and the
constraints (eager mode, TP group within one node).

---

## Environment variables

Core library (`libkccl`):

| Variable | Default | Effect |
|----------|---------|--------|
| `KCCL_HIER_ALGO` | `auto` | Large-message schedule of the hierarchical AllReduce: `auto`, `ring`, `2shot` |
| `KCCL_HIER_2SHOT_MIN` | `8388608` (8 MB) | Smallest message, in bytes, for which the two-shot schedule is considered |
| `KCCL_HIER_PIPELINE` | (auto) | Number of slices (1–16) used to pipeline consecutive hierarchy levels; `0` disables |
| `KCCL_HIER_PIPELINE_LEVELS` | (auto) | Number of leading levels that are pipelined; the tail levels run once per slice |
| `KCCL_HIER_PIPELINE_MIXED` | `0` | Allow pipelining across levels served by different plugins |
| `KCCL_HIER_LEVEL_FLUSH` | `1` | Flush the plugin's op stream at every level boundary (`0` disables, for experiments only) |
| `KCCL_HIER_HANDOFF_FLUSH` | `1` | Quiesce a plugin before handing buffers to the next plugin (`0` disables, for experiments only) |
| `KCCL_HIER_PROFILE` | `0` | Collect the per-level time breakdown returned by `kccl_hier_profile_get()` |
| `KCCL_PIPELINE_MB` | `0` | Piece size, in MB, for overlapping reduce with transfer inside a ring step; `0` disables |
| `KCCL_RING_PROFILE` | `0` | Print per-step timing of the ring AllReduce |
| `KCCL_RH_DEBUG` | unset | Trace the recursive-halving small-message path |
| `KCCL_ALLTOALL_PAIRWISE_MIN` | `1048576` (1 MiB) | Smallest AllToAll chunk, in bytes, sent to one peer per step on three or more ranks when the plugin posts signals; `0` disables. Pacing avoids incast on large chunks but can cost about 10% near the threshold |

GPU plugin:

| Variable | Default | Effect |
|----------|---------|--------|
| `KCCL_GPU_DEVICE_SYNC` | `0` | Use stream-ordered (device-side) signal/wait instead of host-blocking ones (experimental) |
| `KCCL_GPU_VRAM_FLAGS` | `1` | With device sync, place the flags in device memory instead of host-mapped memory |
| `KCCL_GPU_ASYNC_COMPLETE` | `0` | Return from a collective without waiting for completion when the caller supplied its own stream |
| `KCCL_GPU_SKIP_SYNC_READY` | `0` | Diagnostic only; not safe for correct results |

GPU plugin, inter-node (InfiniBand) transport:

| Variable | Default | Effect |
|----------|---------|--------|
| `KCCL_IB_DEV` | `mlx5_0` | HCA device name (read by the examples) |
| `KCCL_IB_QPS_PER_CONN` | `1` | Number of RC queue pairs per peer; transfers are striped across them |
| `KCCL_IB_QP_STRIPE_MIN_KIB` | `64` | Smallest transfer, in KiB, that is striped across several queue pairs |
| `KCCL_IB_PUT_SYNC` | `1` | Synchronise the device before posting an RDMA write (`0` is for experiments only) |

Examples and tests:

| Variable | Used by | Effect |
|----------|---------|--------|
| `KCCL_PLUGIN_PATH` | `allreduce_mpi` | Explicit path of the plugin shared library |
| `KCCL_TOPO_HIER_MIN` | `allreduce_topo_intra` | Message size in bytes above which the hierarchy is used instead of the flat path (default 262144) |
| `KCCL_HIER_PROXY` | `allreduce_topo_inter` | `1` (default) makes the cross-clique level a proxy level, `0` keeps it reduce-scatter/all-gather (see `KCCL_HIER_LEVEL_PROXY` in `kccl.h`) |
| `KCCL_CPU_SLICE`, `KCCL_CPU_SLICE_MIN_KIB` | `allreduce_cpu_shm` | Inter-node path of the CPU benchmark: `0` sequential, `1` sliced, `2` auto by size (default) |
| `KCCL_CUDA_AWARE`, `KCCL_FORCE_RDMA` | `allreduce_gpu_mpi` | Use CUDA-aware MPI for the GPU buffers instead of host staging |
| `KCCL_USE_P2P` | torchrun examples | Use direct P2P mappings instead of CUDA IPC |

---

## Writing a plugin

KCCL is designed so that an accelerator vendor can attach its device without
touching the framework. The two other consortium members build their plugins
on this code base this way:

| Device | Vendor | Plugin | `device_type` |
|--------|--------|--------|---------------|
| K-NPU | HyperAccel | `libkccl_plugin_npu.so` | `KCCL_DEVICE_KNPU` |
| K-DPU | MangoBoost | `libkccl_plugin_dpu.so` | `KCCL_DEVICE_KDPU` |

Both start from the templates in `src/plugins/npu/` and `src/plugins/dpu/`.
A template registers all eight primitives and the lifecycle hooks; without
a vendor SDK it compiles in CPU-fallback mode (host memory, `memcpy`, C11
atomics), so the collective algorithms and the test suite run against it
unchanged. The vendor replaces the placeholder `npu_sdk_*` / `dpu_sdk_*`
calls with its SDK and defines `KCCL_HAVE_NPU_SDK` / `KCCL_HAVE_DPU_SDK`
(the CMake blocks do this when `NPU_SDK_ROOT` / `DPU_SDK_ROOT` point at an
SDK). Attaching any other device takes the same five steps:

1. **Implement the ops table.** Start from a template or create
   `src/plugins/<name>/kccl_plugin_<name>.c` and fill a `kccl_plugin_ops_t` (`include/kccl/kccl_primitives.h`): the
   eight primitives, `init`/`finalize`, `mem_alloc`/`mem_free`/
   `mem_register`/`mem_deregister`, `channel_create`/`channel_destroy`,
   `sem_create`/`sem_destroy`/`sem_get_value`, `mem_copy` and `stream_sync`.
   Map each primitive onto the vendor SDK: `put`/`get` to DMA or RDMA
   transfers, `signal`/`wait` to a doorbell or flag the peer can poll,
   `reduce` to the device's vector or in-memory reduction, `broadcast` to a
   DMA fan-out. The optional hooks (`mem_ipc_*`, `sem_*_ipc`, `device_sync`,
   `stream_adopt`) enable multi-process use and stream ordering and may be
   left `NULL` at first.
2. **Export the entry point.** Return the table from
   `kccl_plugin_ops_t* kccl_plugin_register(void)` with `.name` set to the
   plugin name and `.device_type` to the reserved value for the device.
3. **Build it as a shared library.** Add a CMake option next to the
   existing plugins, for example:

   ```cmake
   option(KCCL_BUILD_MYACCEL_PLUGIN "Build the myaccel plugin" OFF)
   if(KCCL_BUILD_MYACCEL_PLUGIN)
       add_library(kccl_plugin_myaccel SHARED src/plugins/myaccel/kccl_plugin_myaccel.c)
       target_include_directories(kccl_plugin_myaccel PRIVATE ${CMAKE_SOURCE_DIR}/include ${VENDOR_SDK_INCLUDE})
       target_link_libraries(kccl_plugin_myaccel PRIVATE kccl Threads::Threads ${VENDOR_SDK_LIB})
       install(TARGETS kccl_plugin_myaccel LIBRARY DESTINATION lib/kccl)
   endif()
   ```
   The NPU and DPU templates already have such blocks in the top-level
   `CMakeLists.txt` (`KCCL_BUILD_NPU_PLUGIN`, `KCCL_BUILD_DPU_PLUGIN`).

4. **Verify with the existing tests.** Link `tests/test_plugin_load.c`,
   `tests/test_primitives.c` and `tests/test_collectives.c` against the new
   plugin instead of `kccl_plugin_cpu`; they exercise every primitive and
   every collective and must pass unchanged. The CPU plugin
   (`src/plugins/cpu/kccl_plugin_cpu.c`) is the reference for the exact
   semantics each hook must provide, in particular the per-source semaphore
   counting that `signal`/`wait` rely on.
5. **Use it.** Applications load the library with `kccl_plugin_load()` and
   pass the returned ops to `kccl_comm_create()`; nothing else changes. In a
   hierarchical AllReduce each level can be served by a different plugin, so
   an NPU plugin can handle the intra-node level while a DPU plugin or the
   GPU plugin's InfiniBand transport handles the inter-node level.

The full specification of every hook, a complete scaffold and a test
checklist are in `docs/plugin_guide.md`.

A minimal plugin skeleton:

```c
#include <kccl/kccl_primitives.h>

static kccl_result_t my_put(kccl_channel_t ch, int dst,
                            kccl_buffer_t* lb, kccl_buffer_t* rb,
                            size_t size, kccl_stream_t st) {
    my_sdk_dma_write(lb->ptr, rb->ptr, size);   /* vendor SDK call */
    return KCCL_SUCCESS;
}
/* ... get, signal, wait, read, write, reduce, broadcast ... */

static kccl_plugin_ops_t my_ops = {
    .name        = "npu",
    .version     = "1.0.0",
    .device_type = KCCL_DEVICE_KNPU,     /* KCCL_DEVICE_KDPU for the DPU plugin */
    .init        = my_init,
    .finalize    = my_finalize,
    .mem_alloc   = my_mem_alloc,
    /* ... */
    .put         = my_put,
    /* ... */
};

kccl_plugin_ops_t* kccl_plugin_register(void) { return &my_ops; }
```

Build it as a shared library and load it explicitly:

```c
kccl_plugin_ops_t* ops;
kccl_plugin_load("/usr/local/lib/kccl/libkccl_plugin_npu.so", &ops);
kccl_comm_create(&comm, nranks, rank, ops, &cfg);
```

---

## Documentation

| Document | Contents |
|----------|----------|
| `docs/plugin_guide.md` | Plugin developer guide: interface, primitive semantics, lifecycle, testing (Korean) |
| `docs/primitives_and_collectives.md` | How each primitive is implemented per plugin and how each collective is built from them (Korean) |
| `docs/usage_manual_ko.md` | Step-by-step C and Python usage manual with expected outputs (Korean) |
| `docs/examples/` | Minimal ctypes, torchrun and standalone C/CUDA programs |
| `include/kccl/kccl.h` | API reference in the header comments |

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution workflow,
PR guidance, and review and merge process. Small fixes, plugin improvements,
and documentation contributions are welcome.

---

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Copyright (c) 2025-2026 Electronics and Telecommunications Research Institute (ETRI).

---

## Acknowledgement

This work was supported by the Institute of Information & Communications
Technology Planning & Evaluation (IITP) grant funded by the Korea government
(MSIT) (No. RS-2026-25507654).

---

## Citation

> **Note:** The paper is published as an early access article in IEEE
> Computer Architecture Letters ([IEEE Xplore](https://ieeexplore.ieee.org/document/11770298)).
> This entry will be updated with the volume, issue and pages once they are assigned.

If you use KCCL in your research, please cite:

```bibtex
@article{haccl2026,
  author  = {Hooyoung Ahn and Sookwang Lee and Shinyoung Ahn},
  title   = {{HACCL}: A Plugin-Based Heterogeneous {AI} Accelerator Collective
             Communication Library},
  journal = {IEEE Computer Architecture Letters},
  year    = {2026},
  doi     = {10.1109/LCA.2026.3749609},
  note    = {Early access}
}
```

---

## Consortium

- **Electronics and Telecommunications Research Institute (ETRI)** — framework, CPU and GPU plugins, bindings
- **HyperAccel** — K-NPU plugin
- **MangoBoost** — K-DPU plugin

## Contact

Electronics and Telecommunications Research Institute (ETRI)

- Hooyoung Ahn (ahnhy@etri.re.kr)
- Sookwang Lee (2sookwang@etri.re.kr)
