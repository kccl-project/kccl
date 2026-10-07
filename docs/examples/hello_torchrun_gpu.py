"""
hello_torchrun_gpu.py — GPU AllReduce via torchrun (multi-process)

Shares GPU memory across processes via CUDA IPC and runs the KCCL ring AllReduce.
Set the environment variable KCCL_USE_P2P=1 to switch to GPUDirect P2P (direct NVLink path) mode.

Run (2 GPUs):
    cd ~/kccl
    LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \\
    PYTHONPATH=bindings/python \\
    torchrun --nproc_per_node=2 docs/examples/hello_torchrun_gpu.py

    # P2P (forced NVLink) mode:
    KCCL_USE_P2P=1 \\
    LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \\
    PYTHONPATH=bindings/python \\
    torchrun --nproc_per_node=2 docs/examples/hello_torchrun_gpu.py
"""

import os
import torch
import torch.distributed as dist
from kccl_torch import register_kccl_backend, DEVICE_GPU

local_rank = int(os.environ.get("LOCAL_RANK", 0))
use_p2p    = os.environ.get("KCCL_USE_P2P", "0") == "1"

torch.cuda.set_device(local_rank)

register_kccl_backend(
    plugin_name      = "gpu",
    device           = DEVICE_GPU,
    use_p2p          = use_p2p,
    max_buffer_bytes = 64 * 1024 * 1024,   # 64 MB scratch per rank
)
dist.init_process_group(backend="kccl")

rank       = dist.get_rank()
world_size = dist.get_world_size()
transport  = "GPUDirect P2P (NVLink)" if use_p2p else "CUDA IPC (cudaMemcpyDefault)"

# ── AllReduce SUM ─────────────────────────────────────────────────────────────
tensor = torch.ones(1024, dtype=torch.float32, device=f"cuda:{local_rank}") * (rank + 1)
# rank 0 → [1.0, ...], rank 1 → [2.0, ...]

dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
# Expected: 1 + 2 + ... + world_size
expected = world_size * (world_size + 1) / 2
assert tensor[0].item() == expected, \
    f"[rank{rank}] AllReduce SUM mismatch: expected {expected}, got {tensor[0].item()}"
print(f"[rank{rank}/{world_size}] [{transport}] AllReduce SUM OK: {tensor[0].item()}")

# ── AllReduce MAX ─────────────────────────────────────────────────────────────
tensor2 = torch.full((256,), float(rank), dtype=torch.float32, device=f"cuda:{local_rank}")
dist.all_reduce(tensor2, op=dist.ReduceOp.MAX)
expected2 = float(world_size - 1)
assert tensor2[0].item() == expected2, \
    f"[rank{rank}] AllReduce MAX mismatch: expected {expected2}, got {tensor2[0].item()}"
print(f"[rank{rank}/{world_size}] [{transport}] AllReduce MAX OK: {tensor2[0].item()}")

dist.destroy_process_group()
