"""
allreduce_example_gpu.py — KCCL AllReduce GPU Python example

Runs a SUM AllReduce across 2 GPU ranks (PyTorch CUDA tensors).
Each rank is initialized to (rank+1) in GPU memory; after the AllReduce
the result must be 1+2 = 3.0.

Requirements:
    - PyTorch (CUDA-enabled build)
    - KCCL GPU plugin (-DKCCL_BUILD_GPU_PLUGIN=ON)

Run:
    PYTHONPATH=/path/to/kccl/bindings/python \\
    LD_LIBRARY_PATH=/path/to/kccl/build \\
    python allreduce_example_gpu.py

Expected output:
    [rank 0 / GPU 0] AllReduce SUM: 3.0  (expected: 3)  PASS
    [rank 1 / GPU 1] AllReduce SUM: 3.0  (expected: 3)  PASS
"""

import threading
import numpy as np
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap, DTYPE_FLOAT32, OP_SUM, DEVICE_GPU

try:
    import torch
    _TORCH_OK = torch.cuda.is_available()
except ImportError:
    _TORCH_OK = False

NRANKS = 2
N      = 4096


def allreduce_gpu_worker(rank, boot, tensors, results, errors):
    try:
        torch.cuda.set_device(rank)
        plugin = KCCLPlugin("gpu")

        t = tensors[rank]   # CUDA tensor on cuda:{rank}

        comm = KCCLComm.setup_intraprocess(
            nranks        = NRANKS,
            rank          = rank,
            plugin        = plugin,
            recvbuf_ptr   = t.data_ptr(),
            recvbuf_bytes = t.numel() * t.element_size(),
            boot          = boot,
            device        = DEVICE_GPU,
            device_id     = rank,
        )

        # SUM AllReduce (in-place, GPU memory)
        comm.allreduce(t.data_ptr(), t.data_ptr(), t.numel(), DTYPE_FLOAT32, OP_SUM)
        torch.cuda.synchronize(rank)

        results[rank] = t.clone().cpu()
        comm.destroy()
    except Exception as e:
        errors[rank] = e


def main():
    if not _TORCH_OK:
        print("ERROR: PyTorch CUDA is not available. Check the GPU environment.")
        return

    if torch.cuda.device_count() < NRANKS:
        print(f"ERROR: {NRANKS} GPUs required (found: {torch.cuda.device_count()})")
        return

    # Create a CUDA tensor on each GPU (rank r → cuda:r, value = rank+1)
    tensors = {
        r: torch.full((N,), float(r + 1), dtype=torch.float32).cuda(r)
        for r in range(NRANKS)
    }

    boot    = ThreadBootstrap(NRANKS)
    results = {}
    errors  = {}

    threads = [threading.Thread(target=allreduce_gpu_worker,
                                args=(r, boot, tensors, results, errors))
               for r in range(NRANKS)]
    for t in threads: t.start()
    for t in threads: t.join()

    for r in range(NRANKS):
        if r in errors:
            print(f"[rank {r} / GPU {r}] ERROR: {errors[r]}")
        else:
            expected = sum(range(1, NRANKS + 1))   # 1+2 = 3
            ok = torch.allclose(results[r], torch.tensor(expected, dtype=torch.float32))
            print(f"[rank {r} / GPU {r}] AllReduce SUM: {results[r][0].item():.1f}  "
                  f"(expected: {expected})  {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
