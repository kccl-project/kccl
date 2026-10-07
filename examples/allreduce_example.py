"""
allreduce_example.py — KCCL AllReduce CPU Python example

Runs a SUM AllReduce across 2 ranks (numpy float32).
Each rank is initialized to (rank+1); after the AllReduce the result must be 1+2 = 3.0.

Run:
    PYTHONPATH=/path/to/kccl/bindings/python \\
    LD_LIBRARY_PATH=/path/to/kccl/build \\
    python allreduce_example.py

Expected output:
    [rank 0] AllReduce SUM: 3.0  (expected: 3)  PASS
    [rank 1] AllReduce SUM: 3.0  (expected: 3)  PASS
"""

import numpy as np
import threading
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap
import kccl

NRANKS = 2
N      = 4096


def allreduce_worker(rank, boot, results, errors):
    try:
        plugin  = KCCLPlugin("cpu")
        recvbuf = np.full(N, float(rank + 1), dtype=np.float32)

        comm = KCCLComm.setup_intraprocess(
            NRANKS, rank, plugin,
            recvbuf.ctypes.data, recvbuf.nbytes, boot
        )

        # SUM AllReduce (in-place)
        comm.allreduce(
            recvbuf.ctypes.data,   # sendbuf
            recvbuf.ctypes.data,   # recvbuf (same pointer → in-place)
            N,
            kccl.DTYPE_FLOAT32,
            kccl.OP_SUM
        )

        results[rank] = recvbuf.copy()
        comm.destroy()
    except Exception as e:
        errors[rank] = e


def main():
    boot    = ThreadBootstrap(NRANKS)
    results = {}
    errors  = {}

    threads = [threading.Thread(target=allreduce_worker,
                                args=(r, boot, results, errors))
               for r in range(NRANKS)]
    for t in threads: t.start()
    for t in threads: t.join()

    for r in range(NRANKS):
        if r in errors:
            print(f"[rank {r}] ERROR: {errors[r]}")
        else:
            expected = sum(range(1, NRANKS + 1))   # 1+2 = 3
            ok = np.allclose(results[r], expected)
            print(f"[rank {r}] AllReduce SUM: {results[r][0]:.1f}  "
                  f"(expected: {expected})  {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
