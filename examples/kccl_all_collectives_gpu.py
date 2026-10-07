"""
kccl_all_collectives_gpu.py — KCCL all-collectives GPU Python example

Runs every collective in sequence across 2 GPU ranks (PyTorch CUDA tensors):
  AllReduce (SUM, MAX), AllGather, ReduceScatter, Broadcast, Barrier

Requirements:
    - PyTorch (CUDA-enabled build)
    - KCCL GPU plugin (-DKCCL_BUILD_GPU_PLUGIN=ON)

Run:
    PYTHONPATH=/path/to/kccl/bindings/python \\
    LD_LIBRARY_PATH=/path/to/kccl/build \\
    python kccl_all_collectives_gpu.py

Expected output:
    ============================================================
     KCCL GPU Python collective test results
    ============================================================

    [rank 0 / GPU 0]
      AllReduce SUM : 3.0  (expected: 3)  PASS
      AllReduce MAX : 2.0  (expected: 2)  PASS
      AllGather     : [0, 1, 2, 3 ...]
      ReduceScatter : 3.0  (expected: 3)  PASS
      Broadcast     : 42.0  (expected: 42.0)  PASS
      Barrier       : PASS
    ...
"""

import threading
import torch
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap, DEVICE_GPU
import kccl

try:
    _TORCH_OK  = torch.cuda.is_available()
    _GPU_COUNT = torch.cuda.device_count() if _TORCH_OK else 0
except Exception:
    _TORCH_OK  = False
    _GPU_COUNT = 0

NRANKS = 2
N      = 256
CHUNK  = N // NRANKS

results = {}
errors  = {}


def worker(rank, boot):
    try:
        torch.cuda.set_device(rank)
        plugin = KCCLPlugin("gpu")

        # recvbuf: GPU memory (N float32), the buffer registered at bootstrap
        recvbuf = torch.zeros(N, dtype=torch.float32, device=f"cuda:{rank}")

        comm = KCCLComm.setup_intraprocess(
            nranks        = NRANKS,
            rank          = rank,
            plugin        = plugin,
            recvbuf_ptr   = recvbuf.data_ptr(),
            recvbuf_bytes = recvbuf.numel() * recvbuf.element_size(),
            boot          = boot,
            device        = DEVICE_GPU,
            device_id     = rank,
        )

        local = {}

        # Every collective below is preceded by torch.cuda.synchronize():
        # KCCL issues its transfers on its own CUDA streams, so the tensor
        # writes torch enqueued must be complete before the collective starts.

        # ─── AllReduce SUM ───
        recvbuf.fill_(float(rank + 1))
        torch.cuda.synchronize(rank)
        comm.allreduce(recvbuf.data_ptr(), recvbuf.data_ptr(),
                       N, kccl.DTYPE_FLOAT32, kccl.OP_SUM)
        torch.cuda.synchronize(rank)
        local["allreduce_sum"] = recvbuf[0].item()

        # ─── AllReduce MAX ───
        recvbuf.fill_(float(rank + 1))
        torch.cuda.synchronize(rank)
        comm.allreduce(recvbuf.data_ptr(), recvbuf.data_ptr(),
                       N, kccl.DTYPE_FLOAT32, kccl.OP_MAX)
        torch.cuda.synchronize(rank)
        local["allreduce_max"] = recvbuf[0].item()

        # ─── AllGather ───
        send_ag = torch.arange(rank * 10, rank * 10 + CHUNK,
                               dtype=torch.float32, device=f"cuda:{rank}")
        # AllGather delivers into the registered receive buffer (peers PUT
        # there), so gather into recvbuf and read the result back from it.
        recvbuf.fill_(0.0)
        recvbuf[rank * CHUNK: rank * CHUNK + CHUNK].copy_(send_ag)
        torch.cuda.synchronize(rank)
        comm.allgather(
            recvbuf.data_ptr() + rank * CHUNK * 4,
            recvbuf.data_ptr(),
            CHUNK, kccl.DTYPE_FLOAT32
        )
        torch.cuda.synchronize(rank)
        local["allgather"] = recvbuf.cpu().tolist()

        # ─── ReduceScatter ───
        send_rs = torch.full((N,), float(rank + 1),
                             dtype=torch.float32, device=f"cuda:{rank}")
        recv_rs = torch.zeros(CHUNK, dtype=torch.float32, device=f"cuda:{rank}")
        torch.cuda.synchronize(rank)
        comm.reducescatter(
            send_rs.data_ptr(),
            recv_rs.data_ptr(),
            CHUNK, kccl.DTYPE_FLOAT32, kccl.OP_SUM
        )
        torch.cuda.synchronize(rank)
        local["reducescatter"] = recv_rs[0].item()

        # ─── Broadcast ───
        if rank == 0:
            recvbuf.fill_(42.0)
        else:
            recvbuf.fill_(0.0)
        torch.cuda.synchronize(rank)
        comm.broadcast(recvbuf.data_ptr(), N, kccl.DTYPE_FLOAT32, root=0)
        torch.cuda.synchronize(rank)
        local["broadcast"] = recvbuf[0].item()

        # ─── Barrier ───
        comm.barrier()
        local["barrier"] = True

        results[rank] = local
        comm.destroy()

    except Exception as e:
        errors[rank] = e


def main():
    if not _TORCH_OK:
        print("ERROR: PyTorch CUDA is not available. Check the GPU environment.")
        return

    if _GPU_COUNT < NRANKS:
        print(f"ERROR: {NRANKS} GPUs required (found: {_GPU_COUNT})")
        return

    boot = ThreadBootstrap(NRANKS)
    threads = [threading.Thread(target=worker, args=(r, boot))
               for r in range(NRANKS)]
    for t in threads: t.start()
    for t in threads: t.join()

    print("=" * 60)
    print(" KCCL GPU Python collective test results")
    print("=" * 60)

    for r in range(NRANKS):
        if r in errors:
            print(f"\n[rank {r} / GPU {r}] ERROR: {errors[r]}")
            continue
        local = results[r]
        expected_sum = sum(range(1, NRANKS + 1))   # 3
        expected_max = NRANKS                        # 2

        print(f"\n[rank {r} / GPU {r}]")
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
