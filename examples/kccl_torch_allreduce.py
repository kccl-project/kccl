"""
kccl_torch_allreduce.py — KCCL PyTorch integration example

Registers KCCL as a torch.distributed backend and runs a 2-GPU AllReduce.

How to run (with torchrun):
    PYTHONPATH=/path/to/kccl/bindings/python \\
    LD_LIBRARY_PATH=/path/to/kccl/build \\
    torchrun --nproc_per_node=2 kccl_torch_allreduce.py

    # Enable NVLink P2P mode (best performance):
    KCCL_USE_P2P=1 \\
    PYTHONPATH=/path/to/kccl/bindings/python \\
    LD_LIBRARY_PATH=/path/to/kccl/build \\
    torchrun --nproc_per_node=2 kccl_torch_allreduce.py

Expected output:
    [rank 0] AllReduce SUM: 3.0  (expected: 3)  PASS
    [rank 1] AllReduce SUM: 3.0  (expected: 3)  PASS

Performance comparison:
    Mode                  128 MB throughput   Notes
    IPC (default)         ~26 GB/s            multi-process, CUDA IPC
    P2P (KCCL_USE_P2P=1)  ~33 GB/s            direct NVLink access, single-process multi-thread
"""

import os
import torch
import torch.distributed as dist
from kccl_torch import register_kccl_backend, DEVICE_GPU


def main():
    # GPU plugin, one process per GPU; buffers are shared through CUDA IPC.
    # KCCL_USE_P2P=1 switches the peer transfers to direct NVLink P2P copies.
    register_kccl_backend(
        plugin_name      = "gpu",
        device           = DEVICE_GPU,
        use_p2p          = os.environ.get("KCCL_USE_P2P", "0") == "1",
        max_buffer_bytes = 64 * 1024 * 1024,
    )

    dist.init_process_group(
        backend     = "kccl",
        init_method = "env://",
    )

    rank   = dist.get_rank()
    nranks = dist.get_world_size()
    device = torch.device(f"cuda:{rank}")

    # Each rank: tensor initialized to (rank+1)
    tensor = torch.full((1024,), float(rank + 1), device=device)

    # AllReduce SUM
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    expected = sum(range(1, nranks + 1))
    ok = torch.allclose(tensor, torch.full_like(tensor, expected))
    print(f"[rank {rank}] AllReduce SUM: {tensor[0].item():.1f}  "
          f"(expected: {expected})  {'PASS' if ok else 'FAIL'}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
