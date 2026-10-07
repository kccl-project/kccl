"""
bench_torchrun_gpu.py — KCCL GPU AllReduce performance comparison
  IPC mode:  CUDA IPC pointer sharing + cudaMemcpyDefault (driver-selected path)
  P2P mode:  CUDA IPC pointer sharing + cudaDeviceEnablePeerAccess + cudaMemcpyPeer (forced NVLink)

How to run:
    cd ~/kccl

    # IPC mode (default):
    LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH PYTHONPATH=bindings/python \\
    torchrun --nproc_per_node=2 docs/examples/bench_torchrun_gpu.py

    # P2P mode (NVLink):
    KCCL_USE_P2P=1 LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH PYTHONPATH=bindings/python \\
    torchrun --nproc_per_node=2 docs/examples/bench_torchrun_gpu.py

Baseline for comparing the results (IPC vs P2P) — intra-process version:
    python3 docs/examples/bench_intraproc_gpu.py
"""

import os
import time
import torch
import torch.distributed as dist
from kccl_torch import register_kccl_backend, DEVICE_GPU

# ── Setup ──────────────────────────────────────────────────────────────────────
local_rank = int(os.environ.get("LOCAL_RANK", 0))
use_p2p    = os.environ.get("KCCL_USE_P2P", "0") == "1"
torch.cuda.set_device(local_rank)

MAX_BUF_BYTES = 256 * 1024 * 1024  # 256 MB scratch

register_kccl_backend(
    plugin_name      = "gpu",
    device           = DEVICE_GPU,
    use_p2p          = use_p2p,
    max_buffer_bytes = MAX_BUF_BYTES,
)
dist.init_process_group(backend="kccl")

rank       = dist.get_rank()
world_size = dist.get_world_size()
mode_name  = "Torchrun-P2P (NVLink)" if use_p2p else "Torchrun-IPC (cudaMemcpyDefault)"
gpu_name   = torch.cuda.get_device_name(local_rank)

# ── Benchmark config ───────────────────────────────────────────────────────────
SIZES_MB = [0.001, 0.01, 0.1, 1, 4, 16, 64, 128]
WARMUP   = 5
ITERS    = 20

if rank == 0:
    p2p_ok = torch.cuda.can_device_access_peer(0, 1) if world_size >= 2 else False
    print(f"\n{'='*70}")
    print(f"  KCCL GPU AllReduce Benchmark")
    print(f"  Mode       : {mode_name}")
    print(f"  world_size : {world_size}")
    print(f"  GPU        : {gpu_name}")
    print(f"  P2P avail  : {'YES (NVLink/PCIe)' if p2p_ok else 'NO'}")
    print(f"{'='*70}")
    print(f"  {'Size':>8}   {'Latency(ms)':>12}   {'BW (GB/s)':>10}")
    print(f"  {'-'*8}   {'-'*12}   {'-'*10}")

for size_mb in SIZES_MB:
    nelems = int(size_mb * 1024 * 1024 / 4)  # float32
    tensor = torch.ones(nelems, dtype=torch.float32, device=f"cuda:{local_rank}")

    # Warmup
    for _ in range(WARMUP):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()

    # Timed iterations
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    dist.barrier()
    elapsed = (time.perf_counter() - t0) / ITERS

    latency_ms = elapsed * 1e3
    data_bytes  = nelems * 4
    # Ring AllReduce bus bandwidth = 2*(N-1)/N * data / time
    bw_gbps = (2.0 * (world_size - 1) / world_size * data_bytes / elapsed) / 1e9

    if rank == 0:
        print(f"  {size_mb:>6.3f}MB   {latency_ms:>12.3f}   {bw_gbps:>10.2f}")

if rank == 0:
    print(f"{'='*70}\n")

dist.destroy_process_group()
