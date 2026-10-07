"""
hello_torch_pg_gpu.py — ProcessGroupKCCL GPU single-process test

Two threads (rank 0 → GPU 0, rank 1 → GPU 1) perform a GPU AllReduce SUM
through the standard PyTorch ProcessGroup API.

Run:
    cd ~/kccl
    LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \\
    PYTHONPATH=bindings/python \\
    python3 docs/examples/hello_torch_pg_gpu.py

Expected output:
    [KCCL:gpu] initialized device 0: NVIDIA RTX A5000
    [KCCL:gpu] initialized device 1: NVIDIA RTX A5000
    GPU AllReduce SUM OK
"""

import torch
import threading
from kccl_torch import _ThreadGroupBuilder
from kccl import DEVICE_GPU

if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise SystemExit(f"At least 2 GPUs required. Found: {torch.cuda.device_count()}")

nranks  = 2
builder = _ThreadGroupBuilder(nranks=nranks, plugin_name="gpu", device=DEVICE_GPU)


def worker(rank):
    torch.cuda.set_device(rank)
    t  = torch.ones(256, dtype=torch.float32, device=f"cuda:{rank}") * (rank + 1)
    # rank 0 → [1.0, ...], rank 1 → [2.0, ...]

    # build(): blocks until every rank has called it, then bootstraps and returns a ProcessGroupKCCL
    pg = builder.build(rank=rank, recvbuf=t)
    pg.allreduce([t])          # SUM: 1.0 + 2.0 = 3.0
    torch.cuda.synchronize(rank)
    assert t[0].item() == 3.0, f"rank{rank}: expected 3.0, got {t[0].item()}"
    pg.barrier()


threads = [threading.Thread(target=worker, args=(r,)) for r in range(nranks)]
for t in threads: t.start()
for t in threads: t.join()
print("GPU AllReduce SUM OK")
