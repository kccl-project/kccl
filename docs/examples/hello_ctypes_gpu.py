"""
hello_ctypes_gpu.py — Minimal KCCL GPU ctypes binding example

Two threads (rank 0 → GPU 0, rank 1 → GPU 1) perform a
GPU AllReduce SUM.

Run:
    cd ~/kccl
    LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \\
    PYTHONPATH=bindings/python \\
    python3 docs/examples/hello_ctypes_gpu.py

Expected output:
    [KCCL:gpu] initialized device 0: NVIDIA RTX A5000
    [KCCL:gpu] initialized device 1: NVIDIA RTX A5000
    rank0 (GPU 0): result[0] = 3.0
    rank1 (GPU 1): result[0] = 3.0
"""

import torch
import threading
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap, DTYPE_FLOAT32, OP_SUM, DEVICE_GPU

if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise SystemExit(f"At least 2 GPUs required. Found: {torch.cuda.device_count()}")

nranks = 2
boot   = ThreadBootstrap(nranks)


def worker(rank):
    torch.cuda.set_device(rank)           # rank 0 → GPU 0, rank 1 → GPU 1
    plugin = KCCLPlugin("gpu")
    t      = torch.ones(1024, dtype=torch.float32, device=f"cuda:{rank}") * (rank + 1)
    # rank 0 → [1.0, ...], rank 1 → [2.0, ...]

    comm = KCCLComm.setup_intraprocess(
        nranks        = nranks,
        rank          = rank,
        plugin        = plugin,
        recvbuf_ptr   = t.data_ptr(),               # GPU device pointer
        recvbuf_bytes = t.numel() * t.element_size(),
        boot          = boot,
        device        = DEVICE_GPU,
        device_id     = rank,                        # GPU index used by each rank
    )
    # in-place GPU AllReduce SUM
    # Ring Phase 1 (ReduceScatter): send chunks via cudaMemcpyPeer, accumulate with a CUDA kernel
    # Ring Phase 2 (AllGather):     distribute the accumulated result
    # Result: 1.0 + 2.0 = 3.0
    comm.allreduce(t.data_ptr(), t.data_ptr(), t.numel(), DTYPE_FLOAT32, OP_SUM)
    torch.cuda.synchronize(rank)           # wait for the CUDA stream to finish
    print(f"rank{rank} (GPU {rank}): result[0] = {t[0].item()}")   # → 3.0
    comm.destroy()


threads = [threading.Thread(target=worker, args=(r,)) for r in range(nranks)]
for t in threads: t.start()
for t in threads: t.join()
