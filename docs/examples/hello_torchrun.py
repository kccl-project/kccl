"""
hello_torchrun.py — ProcessGroupKCCL + torchrun example (reference)

torchrun launches a separate process per rank, so buffers must be shared
across processes:
  - CPU: POSIX shared memory (shm_open / mmap)
  - GPU: CUDA IPC handles (cudaIpcGetMemHandle / cudaIpcOpenMemHandle)

The GPU path of register_kccl_backend() exchanges CUDA IPC handles through
the torch store, so the GPU plugin works under torchrun. The CPU path
exchanges raw pointers, which are only valid inside a single process;
dereferencing them from another process fails (SIGSEGV).

Alternatives:
  Single-process (thread) test:    hello_torch_pg.py
  Multi-process C AllReduce:       examples/allreduce_mpi.c (MPI-based)
  Multi-process GPU via torchrun:  hello_torchrun_gpu.py

Limitation: the CPU plugin does not provide a shared-memory bootstrap for
multi-process (torchrun) use.
"""

import torch
import torch.distributed as dist
from kccl_torch import register_kccl_backend

# Pin each rank to its own GPU
import os
local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local_rank)

# Register the GPU plugin
# (the GPU bootstrap path exchanges CUDA IPC handles through the store)
register_kccl_backend(plugin_name="gpu")
dist.init_process_group(backend="kccl")

rank       = dist.get_rank()
world_size = dist.get_world_size()
tensor     = torch.ones(1024, device=f"cuda:{local_rank}") * (rank + 1)

dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

print(f"rank{rank}/{world_size}: tensor[0] = {tensor[0].item()}")
dist.destroy_process_group()

import torch
import torch.distributed as dist
from kccl_torch import register_kccl_backend

# GPU plugin: works across torchrun processes via CUDA IPC
# CPU plugin is single-process (thread) only → see hello_torch_pg.py
register_kccl_backend(plugin_name="gpu")
dist.init_process_group(backend="kccl")

rank       = dist.get_rank()
world_size = dist.get_world_size()

tensor = torch.ones(1024) * (rank + 1)
# rank 0 → [1.0, ...], rank 1 → [2.0, ...]

dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
# Result: 1.0 + 2.0 = 3.0

print(f"rank{rank}/{world_size}: tensor[0] = {tensor[0].item()}")
dist.destroy_process_group()
