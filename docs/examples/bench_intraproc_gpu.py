"""
bench_intraproc_gpu.py — KCCL GPU AllReduce intra-process (thread) baseline

Measures ring AllReduce performance with multiple threads in a single process.
Serves as the baseline for comparison against the torchrun version (bench_torchrun_gpu.py).

Run:
    cd ~/kccl
    LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH PYTHONPATH=bindings/python \\
    python3 docs/examples/bench_intraproc_gpu.py
"""

import time
import threading
import torch
from kccl import (KCCLComm, KCCLPlugin, ThreadBootstrap,
                   DTYPE_FLOAT32, OP_SUM, DEVICE_GPU,
                   comm_setup_p2p_channels)

NRANKS   = 2
WARMUP   = 5
ITERS    = 20
SIZES_MB = [0.001, 0.01, 0.1, 1, 4, 16, 64, 128]

print(f"\n{'='*70}")
print(f"  KCCL GPU AllReduce Benchmark")
print(f"  Mode       : Intraprocess-Threads (single process)")
print(f"  nranks     : {NRANKS}")
print(f"  GPU        : {torch.cuda.get_device_name(0)}")
p2p = torch.cuda.can_device_access_peer(0, 1) if NRANKS >= 2 else False
print(f"  P2P avail  : {'YES (NVLink/PCIe)' if p2p else 'NO'}")
print(f"{'='*70}")
print(f"  {'Size':>8}   {'Latency(ms)':>12}   {'BW (GB/s)':>10}")
print(f"  {'-'*8}   {'-'*12}   {'-'*10}")

for size_mb in SIZES_MB:
    nelems = int(size_mb * 1024 * 1024 / 4)
    tensors = {r: torch.ones(nelems, dtype=torch.float32, device=f"cuda:{r}")
               for r in range(NRANKS)}

    boot   = ThreadBootstrap(NRANKS)
    comms  = {}
    errors = {}

    def setup_worker(r):
        try:
            torch.cuda.set_device(r)
            plugin = KCCLPlugin("gpu")
            t = tensors[r]
            comm = KCCLComm.setup_intraprocess(
                nranks        = NRANKS,
                rank          = r,
                plugin        = plugin,
                recvbuf_ptr   = t.data_ptr(),
                recvbuf_bytes = t.numel() * t.element_size(),
                boot          = boot,
                device        = DEVICE_GPU,
                device_id     = r,
            )
            # Enable cudaDeviceEnablePeerAccess so ring uses NVLink, not PCIe fallback
            comm_setup_p2p_channels(comm._comm)
            comms[r] = comm
        except Exception as e:
            errors[r] = e

    setup_threads = [threading.Thread(target=setup_worker, args=(r,))
                     for r in range(NRANKS)]
    for th in setup_threads: th.start()
    for th in setup_threads: th.join()

    if errors:
        print(f"  [ERROR] Setup failed: {list(errors.values())[0]}")
        break

    timings = {}
    barrier = threading.Barrier(NRANKS)

    def bench_worker(r):
        torch.cuda.set_device(r)  # new thread needs its own CUDA device context
        t = tensors[r]
        comm = comms[r]
        for _ in range(WARMUP):
            comm.allreduce(t.data_ptr(), t.data_ptr(), nelems, DTYPE_FLOAT32, OP_SUM)
        torch.cuda.synchronize(r)
        barrier.wait()
        t0 = time.perf_counter()
        for _ in range(ITERS):
            comm.allreduce(t.data_ptr(), t.data_ptr(), nelems, DTYPE_FLOAT32, OP_SUM)
        torch.cuda.synchronize(r)
        barrier.wait()
        timings[r] = time.perf_counter() - t0

    bench_threads = [threading.Thread(target=bench_worker, args=(r,))
                     for r in range(NRANKS)]
    for th in bench_threads: th.start()
    for th in bench_threads: th.join()

    for comm in comms.values():
        comm.destroy()

    elapsed    = max(timings.values()) / ITERS
    latency_ms = elapsed * 1e3
    bw_gbps    = (2.0 * (NRANKS-1) / NRANKS * nelems * 4 / elapsed) / 1e9
    print(f"  {size_mb:>6.3f}MB   {latency_ms:>12.3f}   {bw_gbps:>10.2f}")

print(f"{'='*70}\n")
