# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 ETRI (Electronics and Telecommunications Research Institute)
"""Verify and time vLLM's TP all-reduce, with HACCL or with NCCL.

Run this BEFORE the end-to-end model benchmark: it exercises exactly the
code path the end-to-end benchmark depends on
(``tensor_model_parallel_all_reduce`` -> ``CudaCommunicator.all_reduce``)
without needing to load a 7B model, so a bootstrap or correctness problem
shows up in seconds instead of minutes.

    # NCCL baseline
    torchrun --nproc-per-node=2 integrations/vllm/examples/test_tp_allreduce.py \
        --out /tmp/tp_ar_nccl.csv

    # HACCL
    VLLM_USE_HACCL_ALLREDUCE=1 \
    VLLM_HACCL_PYTHON_PATH=$HOME/kccl/bindings/python \
    torchrun --nproc-per-node=2 integrations/vllm/examples/test_tp_allreduce.py \
        --out /tmp/tp_ar_haccl.csv

Correctness check: rank r contributes (r + 1), so the SUM over N ranks must
be N(N+1)/2 in every element.  That catches a silently wrong reduction --
the failure mode that would otherwise show up only as garbage model output.
"""

import argparse
import csv
import os
import time

import torch

from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import (
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)

# Hidden size of LLaMA-2-7B: decode all-reduces are (num_tokens, 4096), so
# these token counts are the batch sizes the end-to-end benchmark sweeps,
# plus a couple of prefill-sized shapes.
HIDDEN = 4096
TOKEN_COUNTS = [1, 2, 4, 8, 16, 32, 64, 128, 512, 2048, 8192]


def backend_name(tp_group) -> str:
    """Which all-reduce backend will actually serve this group."""
    comm = tp_group.device_communicator
    haccl = getattr(comm, "haccl_ar_comm", None)
    if haccl is not None and not haccl.disabled:
        return "haccl"
    ca = getattr(comm, "ca_comm", None)
    if ca is not None and not ca.disabled:
        return "vllm-custom-ar"
    return "nccl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=None, help="CSV output path")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=None,
        help="override the token-count sweep (rows are num_tokens x 4096)",
    )
    parser.add_argument(
        "--disable-custom-ar",
        action="store_true",
        help="Turn off vLLM's custom all-reduce kernel so the baseline is "
        "genuinely NCCL (pynccl). Without this, vLLM serves small tensors "
        "with its own kernel and the run is NOT an NCCL measurement.",
    )
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)

    if args.disable_custom_ar:
        # Must happen before the TP group builds its device communicator.
        from vllm.distributed.parallel_state import set_custom_all_reduce

        set_custom_all_reduce(False)

    init_distributed_environment(
        world_size=world_size, rank=rank, local_rank=local_rank
    )
    initialize_model_parallel(tensor_model_parallel_size=world_size)

    tp = get_tp_group()
    backend = backend_name(tp)
    dtype = getattr(torch, args.dtype)
    if rank == 0:
        print(f"[tp_allreduce] backend={backend} world_size={world_size} "
              f"dtype={args.dtype}")
    if os.environ.get("VLLM_USE_HACCL_ALLREDUCE") == "1" and backend != "haccl":
        raise SystemExit(
            "VLLM_USE_HACCL_ALLREDUCE=1 but the TP group did not initialise "
            "HACCL -- check the engine log for the reason it was disabled."
        )
    if args.disable_custom_ar and backend == "vllm-custom-ar":
        raise SystemExit(
            "--disable-custom-ar was passed but vLLM's custom all-reduce is "
            "still serving this group; the run would be mislabelled."
        )

    expected = world_size * (world_size + 1) / 2
    rows = []

    for n_tok in (args.tokens or TOKEN_COUNTS):
        shape = (n_tok, HIDDEN)
        nbytes = n_tok * HIDDEN * torch.tensor([], dtype=dtype).element_size()

        # ── correctness ──────────────────────────────────────────────────
        inp = torch.full(shape, float(rank + 1), dtype=dtype, device="cuda")
        out = tensor_model_parallel_all_reduce(inp)
        torch.cuda.synchronize()
        max_err = (out.float() - expected).abs().max().item()
        # fp16 represents small integers exactly, so this must be exact.
        ok = max_err == 0.0
        if not ok:
            raise SystemExit(
                f"[tp_allreduce] WRONG RESULT at {shape} {args.dtype}: "
                f"expected {expected}, max abs error {max_err}"
            )

        # ── latency ──────────────────────────────────────────────────────
        buf = torch.randn(shape, dtype=torch.float32, device="cuda").to(dtype)
        for _ in range(args.warmup):
            tensor_model_parallel_all_reduce(buf)
        torch.cuda.synchronize()
        tp.barrier()

        t0 = time.perf_counter()
        for _ in range(args.iters):
            tensor_model_parallel_all_reduce(buf)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        avg_us = elapsed / args.iters * 1e6
        # Ring AllReduce bus bandwidth: 2(N-1)/N * size / time.
        bus_gbps = (
            2 * (world_size - 1) / world_size * nbytes / (avg_us * 1e-6) / 1e9
        )
        rows.append(
            {
                "backend": backend,
                "nranks": world_size,
                "num_tokens": n_tok,
                "hidden": HIDDEN,
                "dtype": args.dtype,
                "size_bytes": nbytes,
                "avg_us": round(avg_us, 3),
                "bus_gbps": round(bus_gbps, 4),
                "correct": "PASS",
            }
        )
        if rank == 0:
            print(f"  tokens={n_tok:<5d} {nbytes / 1024:9.1f} KiB  "
                  f"{avg_us:9.2f} us  {bus_gbps:7.3f} GB/s  PASS")

    if rank == 0:
        print(f"[tp_allreduce] all shapes correct on backend={backend}")
        if args.out:
            with open(args.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"[tp_allreduce] wrote {args.out}")


if __name__ == "__main__":
    main()
