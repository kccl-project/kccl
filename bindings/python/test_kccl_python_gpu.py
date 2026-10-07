"""
test_kccl_python_gpu.py — KCCL Python GPU binding tests

Tests:
  1. kccl.py ctypes layer (GPU, 2 threads)
     - AllReduce SUM float32 N=1024  (GPU 0 + GPU 1)
     - AllReduce MAX float32 N=256
  2. kccl_torch.py ProcessGroupKCCL GPU (_ThreadGroupBuilder)
     - allreduce SUM

Run (from repo root, after cmake build with -DKCCL_BUILD_GPU_PLUGIN=ON)::
    cd ~/kccl
    LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \\
    PYTHONPATH=bindings/python \\
    python3 bindings/python/test_kccl_python_gpu.py
"""

import sys
import os
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

# ── GPU availability check ──────────────────────────────────────────────────
try:
    import torch
    _CUDA_OK  = torch.cuda.is_available()
    _GPU_COUNT = torch.cuda.device_count() if _CUDA_OK else 0
except ImportError:
    _CUDA_OK   = False
    _GPU_COUNT = 0

from kccl import (KCCLComm, KCCLPlugin, ThreadBootstrap,
                   DTYPE_FLOAT32, OP_SUM, OP_MAX, DEVICE_GPU)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

_pass = 0
_fail = 0
_skip = 0

def check(cond: bool, name: str):
    global _pass, _fail
    if cond:
        print(f"  [PASS] {name}")
        _pass += 1
    else:
        print(f"  [FAIL] {name}")
        _fail += 1

def skip(name: str, reason: str = ""):
    global _skip
    msg = f"  [SKIP] {name}"
    if reason:
        msg += f" — {reason}"
    print(msg)
    _skip += 1

# ─────────────────────────────────────────────────────────────────────────────
# Test 1: ctypes GPU AllReduce
# ─────────────────────────────────────────────────────────────────────────────

def _gpu_allreduce_worker(rank, nranks, boot, tensors, kccl_dtype, op,
                          results, errors):
    try:
        torch.cuda.set_device(rank)
        plugin = KCCLPlugin("gpu")
        t      = tensors[rank]   # CUDA tensor on cuda:{rank}

        comm = KCCLComm.setup_intraprocess(
            nranks        = nranks,
            rank          = rank,
            plugin        = plugin,
            recvbuf_ptr   = t.data_ptr(),
            recvbuf_bytes = t.numel() * t.element_size(),
            boot          = boot,
            device        = DEVICE_GPU,
            device_id     = rank,
        )
        comm.allreduce(t.data_ptr(), t.data_ptr(), t.numel(), kccl_dtype, op)
        torch.cuda.synchronize(rank)
        results[rank] = t.clone().cpu()
        comm.destroy()
    except Exception as e:
        errors[rank] = e


def run_gpu_allreduce_test(name, n, kccl_dtype, op, mk_send, mk_expected):
    print(f"\n  [{name}]")
    nranks  = 2
    boot    = ThreadBootstrap(nranks)
    tensors = {r: mk_send(r, n).cuda(r) for r in range(nranks)}
    results = {}
    errors  = {}

    threads = [threading.Thread(target=_gpu_allreduce_worker,
                                args=(r, nranks, boot, tensors,
                                      kccl_dtype, op, results, errors))
               for r in range(nranks)]
    for t in threads: t.start()
    for t in threads: t.join()

    for r in range(nranks):
        if r in errors:
            check(False, f"rank{r} error: {errors[r]}")
            return
    expected = mk_expected(nranks, n)
    for r in range(nranks):
        ok = torch.allclose(results[r], expected, atol=1e-4)
        check(ok, f"rank{r} GPU result correct (n={n})")

# ─────────────────────────────────────────────────────────────────────────────
# Test 2: ProcessGroupKCCL GPU
# ─────────────────────────────────────────────────────────────────────────────

def run_gpu_torch_pg_test():
    try:
        from kccl_torch import _ThreadGroupBuilder
    except ImportError:
        skip("ProcessGroupKCCL GPU", "kccl_torch not available")
        return

    print("\n  [ProcessGroupKCCL GPU (_ThreadGroupBuilder)]")
    nranks  = 2
    n       = 256
    builder = _ThreadGroupBuilder(nranks=nranks, plugin_name="gpu", device=DEVICE_GPU)
    results = {}
    errors  = {}

    def _worker(rank):
        try:
            torch.cuda.set_device(rank)
            t  = torch.ones(n, dtype=torch.float32, device=f"cuda:{rank}") * (rank + 1)
            pg = builder.build(rank=rank, recvbuf=t)
            pg.allreduce([t])
            torch.cuda.synchronize(rank)
            results[rank] = t.clone().cpu()
            pg.barrier()
        except Exception as e:
            errors[rank] = e

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(nranks)]
    for t in threads: t.start()
    for t in threads: t.join()

    for r in range(nranks):
        if r in errors:
            check(False, f"torch GPU rank{r} error: {errors[r]}")
            return
    expected = torch.full((n,), 3.0)
    for r in range(nranks):
        ok = torch.allclose(results[r], expected, atol=1e-4)
        check(ok, f"torch GPU rank{r} allreduce SUM correct")

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("KCCL Python GPU binding tests")
    print("=" * 60)

    if not _CUDA_OK:
        skip("all GPU tests", "CUDA not available")
        print(f"\nResults: {_pass} passed, {_fail} failed, {_skip} skipped")
        return

    if _GPU_COUNT < 2:
        skip("all GPU tests", f"GPU count={_GPU_COUNT} < 2 (need at least 2)")
        print(f"\nResults: {_pass} passed, {_fail} failed, {_skip} skipped")
        return

    print(f"\n  GPU environment: {_GPU_COUNT} device(s) detected")
    for i in range(min(_GPU_COUNT, 4)):
        print(f"    GPU {i}: {torch.cuda.get_device_name(i)}")
    try:
        p2p = torch.cuda.can_device_access_peer(0, 1)
        print(f"    P2P (GPU0↔GPU1): {'ENABLED (NVLink)' if p2p else 'DISABLED (PCIe fallback)'}")
    except Exception:
        pass

    # 1. AllReduce SUM float32
    run_gpu_allreduce_test(
        name       = "GPU AllReduce SUM float32 N=1024",
        n          = 1024,
        kccl_dtype = DTYPE_FLOAT32,
        op         = OP_SUM,
        mk_send    = lambda r, n: torch.ones(n, dtype=torch.float32) * (r + 1),
        mk_expected= lambda nr, n: torch.full((n,), float(nr * (nr + 1) // 2)),
    )

    # 2. AllReduce MAX float32
    run_gpu_allreduce_test(
        name       = "GPU AllReduce MAX float32 N=256",
        n          = 256,
        kccl_dtype = DTYPE_FLOAT32,
        op         = OP_MAX,
        mk_send    = lambda r, n: torch.ones(n, dtype=torch.float32) * (r + 1),
        mk_expected= lambda nr, n: torch.full((n,), float(nr)),
    )

    # 3. ProcessGroupKCCL GPU
    run_gpu_torch_pg_test()

    print("\n" + "=" * 60)
    print(f"Results: {_pass} passed, {_fail} failed, {_skip} skipped")
    print("=" * 60)
    sys.exit(0 if _fail == 0 else 1)


if __name__ == "__main__":
    main()
