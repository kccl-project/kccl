# SPDX-License-Identifier: Apache-2.0
"""Which call of the hierarchical path goes wrong, and where in the buffer.

test_tp_allreduce.py only checks the FIRST all-reduce at each shape, so a bug
that appears on the second call is invisible to it.  This checks every call and
prints the byte range of the first mismatch, which is what identifies the level
the corruption comes from.

    torchrun --nproc-per-node=4 integrations/vllm/examples/probe_hier_corr.py \
        --tokens 512 --reps 8
"""

import argparse
import os

import torch

from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import (
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
    set_custom_all_reduce,
)

HIDDEN = 4096


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[512])
    p.add_argument("--reps", type=int, default=8)
    p.add_argument("--dtype", type=str, default="float16")
    args = p.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    set_custom_all_reduce(False)
    init_distributed_environment(world_size=world, rank=rank, local_rank=local_rank)
    initialize_model_parallel(tensor_model_parallel_size=world)
    get_tp_group()

    dtype = getattr(torch, args.dtype)
    expected = world * (world + 1) / 2

    for n_tok in args.tokens:
        shape = (n_tok, HIDDEN)
        nbytes = n_tok * HIDDEN * torch.tensor([], dtype=dtype).element_size()
        for rep in range(args.reps):
            inp = torch.full(shape, float(rank + 1), dtype=dtype, device="cuda")
            out = tensor_model_parallel_all_reduce(inp)
            torch.cuda.synchronize()
            flat = out.float().reshape(-1)
            bad = (flat != expected).nonzero().reshape(-1)
            if bad.numel() == 0:
                tag = "ok"
                detail = ""
            else:
                lo, hi = int(bad[0]), int(bad[-1])
                esz = out.element_size()
                # distinct wrong values, most common first
                vals, cnts = torch.unique(flat[bad], return_counts=True)
                order = torch.argsort(cnts, descending=True)[:4]
                seen = ", ".join(
                    f"{vals[i].item():g}x{cnts[i].item()}" for i in order
                )
                tag = "BAD"
                detail = (
                    f" bytes[{lo * esz}..{(hi + 1) * esz}) of {nbytes}"
                    f"  frac={bad.numel() / flat.numel():.3f}  vals={{{seen}}}"
                )
            print(f"[r{rank}] tokens={n_tok:<5d} rep={rep:<3d} {tag}{detail}",
                  flush=True)
        torch.distributed.barrier()


if __name__ == "__main__":
    main()
