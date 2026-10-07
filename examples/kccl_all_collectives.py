"""
kccl_all_collectives.py — KCCL all-collectives CPU Python example

Runs every collective in sequence across 2 ranks:
  AllReduce (SUM, MAX), AllGather, ReduceScatter, Broadcast, Barrier

Run:
    PYTHONPATH=/path/to/kccl/bindings/python \\
    LD_LIBRARY_PATH=/path/to/kccl/build \\
    python kccl_all_collectives.py

Expected output:
    ============================================================
     KCCL Python collective test results
    ============================================================

    [rank 0]
      AllReduce SUM : 3.0  (expected: 3)  PASS
      AllReduce MAX : 2.0  (expected: 2)  PASS
      AllGather     : [0, 1, 2, 3 ...]
      ReduceScatter : 3.0  (expected: 3)  PASS
      Broadcast     : 42.0  (expected: 42.0)  PASS
      Barrier       : PASS

    [rank 1]
      ...
"""

import threading
import numpy as np
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap
import kccl

NRANKS = 2
N      = 256
CHUNK  = N // NRANKS

results = {}
errors  = {}


def worker(rank, boot):
    try:
        plugin  = KCCLPlugin("cpu")
        recvbuf = np.zeros(N, dtype=np.float32)

        comm = KCCLComm.setup_intraprocess(
            NRANKS, rank, plugin,
            recvbuf.ctypes.data, recvbuf.nbytes, boot
        )

        local = {}

        # ─── AllReduce SUM ───
        arr = np.full(N, float(rank + 1), dtype=np.float32)
        np.copyto(recvbuf, arr)
        comm.allreduce(recvbuf.ctypes.data, recvbuf.ctypes.data,
                       N, kccl.DTYPE_FLOAT32, kccl.OP_SUM)
        local["allreduce_sum"] = float(recvbuf[0])

        # ─── AllReduce MAX ───
        arr = np.array([float(rank + 1)] * N, dtype=np.float32)
        np.copyto(recvbuf, arr)
        comm.allreduce(recvbuf.ctypes.data, recvbuf.ctypes.data,
                       N, kccl.DTYPE_FLOAT32, kccl.OP_MAX)
        local["allreduce_max"] = float(recvbuf[0])

        # ─── AllGather ───
        # AllGather delivers into the registered receive buffer (peers PUT
        # there), so gather into recvbuf and read the result back from it.
        send_ag = np.arange(rank * 10, rank * 10 + CHUNK, dtype=np.float32)
        recvbuf.fill(0.0)
        np.copyto(recvbuf[rank * CHUNK: rank * CHUNK + CHUNK], send_ag)
        comm.allgather(
            recvbuf.ctypes.data + rank * CHUNK * 4,
            recvbuf.ctypes.data,
            CHUNK, kccl.DTYPE_FLOAT32
        )
        local["allgather"] = recvbuf.tolist()

        # ─── ReduceScatter ───
        send_rs = np.full(N, float(rank + 1), dtype=np.float32)
        recv_rs = np.zeros(CHUNK, dtype=np.float32)
        comm.reducescatter(
            send_rs.ctypes.data,
            recv_rs.ctypes.data,
            CHUNK, kccl.DTYPE_FLOAT32, kccl.OP_SUM
        )
        local["reducescatter"] = float(recv_rs[0])

        # ─── Broadcast ───
        if rank == 0:
            recvbuf[:] = 42.0
        else:
            recvbuf[:] = 0.0
        comm.broadcast(recvbuf.ctypes.data, N, kccl.DTYPE_FLOAT32, root=0)
        local["broadcast"] = float(recvbuf[0])

        # ─── Barrier ───
        comm.barrier()
        local["barrier"] = True

        results[rank] = local
        comm.destroy()

    except Exception as e:
        errors[rank] = e


def main():
    boot = ThreadBootstrap(NRANKS)
    threads = [threading.Thread(target=worker, args=(r, boot))
               for r in range(NRANKS)]
    for t in threads: t.start()
    for t in threads: t.join()

    print("=" * 60)
    print(" KCCL Python collective test results")
    print("=" * 60)

    for r in range(NRANKS):
        if r in errors:
            print(f"\n[rank {r}] ERROR: {errors[r]}")
            continue
        local = results[r]
        expected_sum = sum(range(1, NRANKS + 1))   # 3
        expected_max = NRANKS                        # 2

        print(f"\n[rank {r}]")
        print(f"  AllReduce SUM : {local['allreduce_sum']:.1f}"
              f"  (expected: {expected_sum})  "
              f"{'PASS' if abs(local['allreduce_sum'] - expected_sum) < 1e-3 else 'FAIL'}")
        print(f"  AllReduce MAX : {local['allreduce_max']:.1f}"
              f"  (expected: {expected_max})  "
              f"{'PASS' if abs(local['allreduce_max'] - expected_max) < 1e-3 else 'FAIL'}")
        print(f"  AllGather     : [{', '.join(f'{v:.0f}' for v in local['allgather'][:4])} ...]")
        print(f"  ReduceScatter : {local['reducescatter']:.1f}"
              f"  (expected: {expected_sum})  "
              f"{'PASS' if abs(local['reducescatter'] - expected_sum) < 1e-3 else 'FAIL'}")
        print(f"  Broadcast     : {local['broadcast']:.1f}"
              f"  (expected: 42.0)  "
              f"{'PASS' if abs(local['broadcast'] - 42.0) < 1e-3 else 'FAIL'}")
        print(f"  Barrier       : {'PASS' if local['barrier'] else 'FAIL'}")

    print()


if __name__ == "__main__":
    main()
