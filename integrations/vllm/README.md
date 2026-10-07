# KCCL all-reduce backend for vLLM

This directory integrates KCCL into [vLLM](https://github.com/vllm-project/vllm)
as the backend of the **tensor-parallel AllReduce**, replacing NCCL on the
one collective that sits on the inference critical path. It is the setup
used for the end-to-end inference evaluation in the paper, where the
library is called HACCL; that is why the module, the class and the
environment variables carry the `HACCL` name.

The integration is deliberately narrow. Only `all_reduce` on the TP group is
redirected. AllGather, ReduceScatter, Broadcast, pipeline send/recv and every
non-TP group (PP, DP, EP, the CPU group used for control-plane metadata) keep
using NCCL. When the backend is disabled, or when a tensor does not pass its
gate, vLLM's own dispatch chain runs unchanged.

```
model layer (RowParallelLinear, ...)
  └─ tensor_model_parallel_all_reduce()
       └─ GroupCoordinator.all_reduce()
            └─ CudaCommunicator.all_reduce()     <- three inserted hooks
                 ├─ KCCL   (TP group, enabled, tensor passes the gate)
                 ├─ vLLM custom all-reduce       (original path)
                 └─ NCCL                          (original path)
```

## Contents

| Path | What |
|------|------|
| `patch_vllm.py` | Installer. Copies the backend into the installed vLLM package and inserts three hooks into `cuda_communicator.py`; `--status` reports, `--revert` restores |
| `lib/haccl_all_reduce.py` | The backend: bootstrap over vLLM's gloo group, CUDA-IPC scratch buffers, NVLink-clique detection, flat or hierarchical `kccl_allreduce` |
| `examples/demo_infer.py` | Smallest end-to-end demo: prompt in, completion out, backend reported |
| `examples/test_tp_allreduce.py` | Correctness and latency of the TP all-reduce alone, no model needed (~10 s) |
| `examples/test_generate_equiv.py` | Greedy decoding on fixed prompts, dumped to JSON and diffed between backends |
| `examples/probe_hier_corr.py` | Checks every call of the hierarchical path and reports the first mismatching byte range |
| `examples/bench_vllm_e2e.py` | Llama-2-7B prefill / decode throughput sweep over batch sizes |
| `scripts/ray_up.sh`, `scripts/ray_down.sh` | Two-node Ray cluster for the TP=4 / PP=2 configuration |
| `requirements-vllm-0.8.5.txt` | Pinned vLLM environment the integration was validated with |

The sweep driver that runs the whole comparison is
[`scripts/bench_vllm_e2e.sh`](../../scripts/bench_vllm_e2e.sh) at the
repository root.

## How it works

KCCL's ring AllReduce PUTs directly into a peer's receive buffer, so that
buffer must be registered at bootstrap. vLLM activations come from the
PyTorch caching allocator at addresses that change per call, so each rank
instead registers one persistent CUDA-IPC scratch buffer once and every
all-reduce becomes

```
kccl_allreduce(sendbuf=input, recvbuf=scratch)   on the caller's CUDA stream
scratch -> new output tensor                     D2D copy on the same stream
```

Only the receive side has to be the registered buffer; the input is read in
place, so KCCL reduces straight out of vLLM's tensor. The backend adopts
vLLM's compute stream (`kccl_stream_adopt`), so the operand and the result
are ordered by the stream alone, with no host synchronisation on either side.

Bootstrap rides on vLLM's existing CPU (gloo) process group: CUDA IPC memory
handles for the scratch buffers and the POSIX-shm names of KCCL's IPC
semaphores are exchanged with `all_gather_object`. This is the same
technique as `bindings/python/kccl_torch.py`.

With four or more GPUs the backend inspects the NVLink topology. If the TP
group spans more than one NVLink clique, messages of at least
`VLLM_HACCL_HIER_MIN_KIB` are reduced with `kccl_allreduce_hier` over a
two-level hierarchy (NVLink clique, then cross-clique PCIe); smaller ones
take the flat path.

## Requirements

| Component | Validated with |
|-----------|----------------|
| vLLM | 0.8.5 (V1 engine); the hooks also apply to 0.7.3 (V0) |
| PyTorch | 2.6.0+cu124 (pulled in by vLLM 0.8.5) |
| CUDA driver | 12.x |
| GPUs | 2–4 NVIDIA GPUs per node, NVLink between them recommended |
| Python | 3.10 |
| KCCL | built with the GPU plugin (`libkccl.so`, `libkccl_plugin_gpu.so`) |

Newer vLLM releases move to CUDA 13 runtimes and change
`cuda_communicator.py`; the installer refuses to patch a file it does not
recognise rather than guessing. Long-term, a vLLM platform plugin or an
upstream contribution is the right way to carry this backend; the source
patch is what the evaluation used.

## Installation

```bash
# 1. Build KCCL with the GPU plugin
cd <kccl-root> && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DKCCL_BUILD_GPU_PLUGIN=ON
make -j"$(nproc)"

# 2. Create the vLLM environment (every pin in the file is load-bearing)
python3 -m venv $HOME/venv-vllm
$HOME/venv-vllm/bin/pip install -r <kccl-root>/integrations/vllm/requirements-vllm-0.8.5.txt

# 3. Install the backend into that vLLM
$HOME/venv-vllm/bin/python <kccl-root>/integrations/vllm/patch_vllm.py
$HOME/venv-vllm/bin/python <kccl-root>/integrations/vllm/patch_vllm.py --status

# 4. Download the model used by the examples (13 GB)
$HOME/venv-vllm/bin/python -c "from huggingface_hub import snapshot_download as s; \
  s('NousResearch/Llama-2-7b-hf', allow_patterns=['*.json','*.model','*.safetensors'])"
```

The vLLM that gets patched is the one importable by the interpreter that
runs `patch_vllm.py`, so running it with a venv's Python patches that venv
and nothing else. Nothing is deleted from vLLM; `patch_vllm.py --revert`
restores the original file from the `.orig` backup. On a multi-node setup
without a shared filesystem, repeat steps 1–4 on every node.

## Environment variables

The backend is off unless `VLLM_USE_HACCL_ALLREDUCE=1` is set; vLLM then
behaves exactly as unpatched.

| Variable | Default | Meaning |
|----------|---------|---------|
| `VLLM_USE_HACCL_ALLREDUCE` | `0` | `1` enables the KCCL TP all-reduce |
| `VLLM_HACCL_PYTHON_PATH` | unset | Directory holding `kccl.py`, i.e. `<kccl-root>/bindings/python` |
| `VLLM_HACCL_STRICT` | `0` | `1` makes the engine fail to start instead of silently falling back to NCCL. Set it for every measurement |
| `VLLM_HACCL_MAX_SIZE_MB` | `128` | Per-rank IPC scratch size; larger tensors fall through to NCCL |
| `VLLM_HACCL_USE_P2P` | `1` | Use `cudaMemcpyPeerAsync` (NVLink DMA) for peer PUTs |
| `VLLM_HACCL_HIER` | `1` | Use the hierarchical AllReduce when the TP group spans several NVLink cliques |
| `VLLM_HACCL_HIER_MIN_KIB` | `8192` | Smallest message, in KiB, that takes the hierarchical path |
| `VLLM_HACCL_ADOPT_STREAM` | `1` | Run KCCL on vLLM's compute stream; `0` drains the host around each call instead |

At shutdown the backend logs
`HACCL all-reduce: N calls via HACCL, M fell back to NCCL`. A non-zero `M`
means a prefill tensor exceeded `VLLM_HACCL_MAX_SIZE_MB`; raise the limit or
report the split.

## Running

All commands assume the venv's Python and the following exports:

```bash
export VLLM_HACCL_PYTHON_PATH=<kccl-root>/bindings/python
export LD_LIBRARY_PATH=<kccl-root>/build:$LD_LIBRARY_PATH
cd <kccl-root>/integrations/vllm
```

**1. All-reduce only, no model (run this first).** Exercises the same
`tensor_model_parallel_all_reduce` path the model uses and checks the result
of every shape.

```bash
torchrun --nproc-per-node=2 examples/test_tp_allreduce.py                       # NCCL
VLLM_USE_HACCL_ALLREDUCE=1 VLLM_HACCL_STRICT=1 \
torchrun --nproc-per-node=2 examples/test_tp_allreduce.py                       # KCCL
# options: --iters 200 --warmup 50 --dtype float16 --tokens 1 8 32 128 512 --out out.csv
```

**2. Single-node inference demo, TP=2.** Pick two GPUs in the same NVLink
clique (`nvidia-smi topo -m`).

```bash
CUDA_VISIBLE_DEVICES=0,1 VLLM_USE_HACCL_ALLREDUCE=1 VLLM_HACCL_STRICT=1 \
python examples/demo_infer.py --tp 2 --prompt "San Francisco is"
```

The run is self-evidencing: the engine log shows
`HACCL all-reduce enabled: KCCL 1.0.0, gpu plugin, world_size=2, ...` once
per worker, the completion is printed, and the call tally appears at
shutdown. Drop the two environment variables to run the same prompt on NCCL.

**3. Output equivalence.**

```bash
python examples/test_generate_equiv.py --out /tmp/gen_nccl.json
VLLM_USE_HACCL_ALLREDUCE=1 VLLM_HACCL_STRICT=1 \
python examples/test_generate_equiv.py --out /tmp/gen_haccl.json
python examples/test_generate_equiv.py --compare /tmp/gen_nccl.json /tmp/gen_haccl.json
```

**4. Throughput sweep (prefill and decode), single node.**

```bash
python examples/bench_vllm_e2e.py --label nccl  --tp 4 --out /tmp/vllm_nccl.csv
VLLM_USE_HACCL_ALLREDUCE=1 VLLM_HACCL_STRICT=1 \
python examples/bench_vllm_e2e.py --label haccl --tp 4 --out /tmp/vllm_haccl.csv
# options: --batch-sizes 1 2 4 8 16 32 --input-len 512 --output-len 128 --reps 3
```

`scripts/bench_vllm_e2e.sh` at the repository root runs steps 1 and 4 for
both backends, single-node and two-node, and writes timestamped CSVs.

**5. Two nodes, TP=4 / PP=2.** Each TP group stays inside one node, so KCCL
still reduces intra-node only; the cross-node traffic is pipeline
send/recv on NCCL. The cluster is started with Ray from the head node.

```bash
export VENV=$HOME/venv-vllm NODE2=<worker-host> RAY_HEAD=<head-ip>
bash scripts/ray_up.sh haccl          # or: nccl
source /tmp/kccl_vllm_env.sh          # the driver must use the same backend as the workers
python examples/demo_infer.py --tp 4 --pp 2 --prompt "San Francisco is"
bash scripts/ray_down.sh              # always tear down; workers keep their environment
```

The backend is fixed when `ray start` runs, because the workers inherit its
environment. Switching between KCCL and NCCL means tearing the cluster down
and bringing it up again.

## Constraints

- **`enforce_eager=True` is required.** KCCL's signal/wait block and spin on
  the host and cannot be captured into a CUDA graph. The examples set it,
  and the NCCL baseline runs eager as well so the two are comparable.
- **A TP group cannot span nodes.** The backend uses CUDA IPC and NVLink, so
  all ranks of a TP group must be on one node. TP=4 / PP=2 with four GPUs per
  node works; TP=8 across two nodes does not.
- **`disable_custom_all_reduce=True` in both runs.** Otherwise vLLM's own
  all-reduce kernel serves the small tensors and the "NCCL" baseline is not
  NCCL.
- **Same `CUDA_VISIBLE_DEVICES` on every rank.** Per-process remapping makes
  each rank report device 0 and breaks the IPC device mapping; the backend
  detects this and refuses to initialise.
- **Memory.** The scratch buffer plus KCCL's internal scratch add roughly
  0.7 GiB of non-PyTorch GPU memory per rank, which shrinks the KV cache
  slightly at a fixed `gpu_memory_utilization`.

## License

Apache License 2.0, the same as the rest of the repository and as vLLM. No
vLLM source is included here; the installer inserts hooks into an installed
copy and can remove them again.
