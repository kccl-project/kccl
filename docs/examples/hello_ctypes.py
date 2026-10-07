"""
hello_ctypes.py — Minimal KCCL ctypes binding example

Two threads (rank 0, rank 1) in a single process perform an
AllReduce SUM through the CPU plugin.

Run:
    cd ~/kccl
    LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \\
    PYTHONPATH=bindings/python \\
    python3 docs/examples/hello_ctypes.py

Expected output:
    [KCCL:cpu] Plugin initialized (device_id=0)
    [KCCL:cpu] Plugin initialized (device_id=0)
    rank0: recvbuf[0] = 3.0
    rank1: recvbuf[0] = 3.0
"""

import numpy as np
import threading
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap, OP_SUM

nranks = 2
boot   = ThreadBootstrap(nranks)


def worker(rank):
    plugin  = KCCLPlugin("cpu")
    recvbuf = np.ones(1024, dtype=np.float32) * (rank + 1)
    # rank 0 → [1.0, ...], rank 1 → [2.0, ...]

    comm = KCCLComm.setup_intraprocess(
        nranks        = nranks,
        rank          = rank,
        plugin        = plugin,
        recvbuf_ptr   = recvbuf.ctypes.data,
        recvbuf_bytes = recvbuf.nbytes,
        boot          = boot,
    )
    comm.allreduce_numpy(recvbuf, op=OP_SUM)
    # Expected: 1.0 + 2.0 = 3.0
    print(f"rank{rank}: recvbuf[0] = {recvbuf[0]}")
    comm.destroy()


threads = [threading.Thread(target=worker, args=(r,)) for r in range(nranks)]
for t in threads: t.start()
for t in threads: t.join()
