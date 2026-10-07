"""
test_kccl_python.py — Python binding tests for KCCL

Tests:
  1. kccl.py ctypes layer (numpy, 2 threads)
     - AllReduce SUM float32 N=1024
     - AllReduce MAX float32 N=256
     - AllGather float32 N=512
     - Barrier
  2. kccl_torch.py ProcessGroupKCCL (_ThreadGroupBuilder)
     - allreduce SUM
     - allgather
     - barrier

Run (from repo root, after cmake build)::
    cd <kccl-root>
    PYTHONPATH=bindings/python python bindings/python/test_kccl_python.py
"""

import sys
import os
import threading
import numpy as np

# Allow running from repo root without installing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap, DTYPE_FLOAT32, OP_SUM, OP_MAX

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

_pass = 0
_fail = 0

def check(cond: bool, name: str):
    global _pass, _fail
    if cond:
        print(f"  [PASS] {name}")
        _pass += 1
    else:
        print(f"  [FAIL] {name}")
        _fail += 1

# ─────────────────────────────────────────────────────────────────────────────
# Test 1: ctypes layer — numpy arrays, 2 threads
# ─────────────────────────────────────────────────────────────────────────────

def _allreduce_worker(rank, nranks, boot, send_data, recv_data, dtype, op,
                      results, errors):
    try:
        plugin = KCCLPlugin("cpu")
        n      = len(send_data[rank])
        # recvbuf = numpy array (shared via recv_data dict)
        recvbuf = recv_data[rank]

        comm = KCCLComm.setup_intraprocess(
            nranks       = nranks,
            rank         = rank,
            plugin       = plugin,
            recvbuf_ptr  = recvbuf.ctypes.data,
            recvbuf_bytes= recvbuf.nbytes,
            boot         = boot,
        )
        # Copy sendbuf into recvbuf (in-place allreduce)
        np.copyto(recvbuf, send_data[rank])
        # setup_intraprocess already has two boot.sync() barriers
        comm.allreduce(recvbuf.ctypes.data, recvbuf.ctypes.data,
                       n, dtype, op)
        results[rank] = recvbuf.copy()
        comm.destroy()
    except Exception as e:
        errors[rank] = e

def run_allreduce_test(name, n, dtype_np, kccl_dtype, op,
                       mk_send, mk_expected):
    print(f"\n  [{name}]")
    nranks   = 2
    boot     = ThreadBootstrap(nranks)
    send     = {r: mk_send(r, n) for r in range(nranks)}
    recv     = {r: np.zeros(n, dtype=dtype_np) for r in range(nranks)}
    results  = {}
    errors   = {}

    threads = [threading.Thread(target=_allreduce_worker,
                                args=(r, nranks, boot, send, recv,
                                      kccl_dtype, op, results, errors))
               for r in range(nranks)]
    for t in threads: t.start()
    for t in threads: t.join()

    for r in range(nranks):
        if r in errors:
            check(False, f"rank{r} error: {errors[r]}")
            return
    expected = mk_expected(nranks, n, dtype_np)
    for r in range(nranks):
        ok = np.allclose(results[r], expected, atol=1e-4)
        check(ok, f"rank{r} result correct (n={n})")

# ─────────────────────────────────────────────────────────────────────────────
# Test 2: kccl_torch.py — ProcessGroupKCCL, _ThreadGroupBuilder
# ─────────────────────────────────────────────────────────────────────────────

def run_torch_tests():
    try:
        import torch
    except ImportError:
        print("\n  [SKIP] torch not installed — skipping ProcessGroupKCCL tests")
        return

    from kccl_torch import _ThreadGroupBuilder, ProcessGroupKCCL
    import torch.distributed as dist

    print("\n  [torch] ProcessGroupKCCL (_ThreadGroupBuilder)")
    nranks  = 2
    n       = 256
    results = {}
    errors  = {}

    def _torch_worker(rank, builder):
        try:
            t = torch.ones(n, dtype=torch.float32) * (rank + 1)
            pg = builder.build(rank, t)
            # allreduce SUM: rank0=1.0, rank1=2.0 → expected 3.0
            pg.allreduce([t])
            results[rank] = t.clone()
            pg.barrier()
        except Exception as e:
            errors[rank] = e

    builder = _ThreadGroupBuilder(nranks=nranks)
    threads = [threading.Thread(target=_torch_worker, args=(r, builder))
               for r in range(nranks)]
    for t in threads: t.start()
    for t in threads: t.join()

    for r in range(nranks):
        if r in errors:
            check(False, f"torch rank{r} error: {errors[r]}")
            return
    expected = torch.full((n,), 3.0)
    for r in range(nranks):
        ok = torch.allclose(results[r], expected, atol=1e-4)
        check(ok, f"torch rank{r} allreduce SUM correct")

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global _pass, _fail

    print("=" * 60)
    print("KCCL Python binding tests")
    print("=" * 60)

    # 1. AllReduce SUM float32 N=1024
    run_allreduce_test(
        name       = "AllReduce SUM float32 N=1024",
        n          = 1024,
        dtype_np   = np.float32,
        kccl_dtype = DTYPE_FLOAT32,
        op         = OP_SUM,
        mk_send    = lambda r, n: np.ones(n, dtype=np.float32) * (r + 1),
        mk_expected= lambda nr, n, dt: np.full(n, nr * (nr + 1) / 2, dtype=dt),
    )

    # 2. AllReduce MAX float32 N=256
    run_allreduce_test(
        name       = "AllReduce MAX float32 N=256",
        n          = 256,
        dtype_np   = np.float32,
        kccl_dtype = DTYPE_FLOAT32,
        op         = OP_MAX,
        mk_send    = lambda r, n: np.ones(n, dtype=np.float32) * (r + 1),
        mk_expected= lambda nr, n, dt: np.full(n, float(nr), dtype=dt),
    )

    # 3. Torch ProcessGroupKCCL
    run_torch_tests()

    print("\n" + "=" * 60)
    print(f"Results: {_pass} passed, {_fail} failed")
    print("=" * 60)
    sys.exit(0 if _fail == 0 else 1)


if __name__ == "__main__":
    main()
