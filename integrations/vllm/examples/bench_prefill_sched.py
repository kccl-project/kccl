# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 ETRI (Electronics and Telecommunications Research Institute)
"""Prefill-only vLLM benchmark used for Fig. 6(a) of the CAL paper.

Run by scripts/run_fig6a_instances.sh once per engine instance.  Same
measurement as bench_vllm_e2e.py -- identical engine settings, the same
wall-clock-of-one-generate(max_tokens=1) definition of TTFT, the same
distinct-random-prompt construction -- with these additions:

  * every repetition is kept (column ttft_all_ms), not just the median, so the
    plotter can take each instance's fastest repetition: TTFT on PP=2 is
    multimodal, and the minimum is the one statistic that is mode-stable.
  * --instance N is recorded in the CSV so instances can be aggregated.
  * --max-num-batched-tokens is exposed.  vLLM V1 picks 8192 on GPUs with less
    than 70 GiB of memory, so 512-token prompts make BS=16 exactly one
    scheduler step and BS=32 exactly two; moving that boundary explains the
    prefill dip at BS=16.

The engine's effective scheduler settings are printed at start-up so the run
record says what was scheduled rather than what was asked for.
"""

import argparse
import csv
import json
import os
import random
import statistics
import time

from vllm import LLM, SamplingParams


# Same switch, same default, same reason as bench_vllm_e2e.py: prompts are random
# token ids, so greedy decoding emits arbitrary ids and vLLM 0.8.5's incremental
# detokenizer raises on some of them ("Invalid prefix encountered while decoding
# stream").  The chance grows with batch_size x output_len, so a grid reaching
# BS=64 needs it off.  This benchmark counts token ids and never reads text.
# The paper's BS<=64 sweep runs with it off (BENCH_DETOKENIZE=0).
DETOKENIZE = os.environ.get("BENCH_DETOKENIZE", "1") == "1"


def make_prompts(n, in_len, vocab, rng):
    """n distinct prompts of exactly in_len tokens each (no prefix sharing)."""
    return [
        {"prompt_token_ids": [rng.randrange(100, vocab - 100) for _ in range(in_len)]}
        for _ in range(n)
    ]


def _params(max_tokens):
    return SamplingParams(temperature=0.0, max_tokens=max_tokens,
                          min_tokens=max_tokens, ignore_eos=True,
                          detokenize=DETOKENIZE)


def timed(llm, prompts, max_tokens):
    t0 = time.perf_counter()
    outs = llm.generate(prompts, _params(max_tokens), use_tqdm=False)
    elapsed = time.perf_counter() - t0
    produced = sum(len(o.outputs[0].token_ids) for o in outs)
    want = len(prompts) * max_tokens
    if produced != want:
        raise RuntimeError(f"expected {want} tokens, got {produced}")
    return elapsed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="NousResearch/Llama-2-7b-hf")
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--pp", type=int, default=2)
    p.add_argument("--input-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=128)
    p.add_argument("--batch-sizes", type=int, nargs="+",
                   default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--dtype", default="float16")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-num-batched-tokens", type=int, default=None,
                   help="scheduler token budget per step; None = vLLM default")
    p.add_argument("--max-num-seqs", type=int, default=None,
                   help="default: max(batch_sizes), as in bench_vllm_e2e.py")
    p.add_argument("--instance", type=int, default=0,
                   help="index of this engine instance within a sweep; recorded "
                        "in the CSV so an instance-to-instance aggregate can "
                        "tell the draws apart")
    p.add_argument("--prefill-only", action="store_true",
                   help="skip the max_tokens=OUT run; TTFT is all Fig. 6(a) needs")
    args = p.parse_args()

    haccl_on = os.environ.get("VLLM_USE_HACCL_ALLREDUCE") == "1"
    print(f"[diag] label={args.label} instance={args.instance} "
          f"detokenize={DETOKENIZE} VLLM_USE_HACCL_ALLREDUCE={haccl_on}")
    if args.label.startswith("haccl") and not haccl_on:
        raise SystemExit("--label haccl* but VLLM_USE_HACCL_ALLREDUCE is not 1")
    if args.label.startswith("nccl") and haccl_on:
        raise SystemExit("--label nccl* but VLLM_USE_HACCL_ALLREDUCE=1 is set")

    kw = {}
    if args.max_num_batched_tokens is not None:
        kw["max_num_batched_tokens"] = args.max_num_batched_tokens

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        pipeline_parallel_size=args.pp,
        distributed_executor_backend="ray" if args.pp > 1 else None,
        dtype=args.dtype,
        enforce_eager=True,
        disable_custom_all_reduce=True,
        enable_prefix_caching=False,
        max_model_len=args.input_len + args.output_len + 8,
        max_num_seqs=args.max_num_seqs or max(args.batch_sizes),
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        **kw,
    )

    # What the engine actually scheduled with -- not what was requested.
    sc = llm.llm_engine.vllm_config.scheduler_config
    pc = llm.llm_engine.vllm_config.parallel_config
    eff = {
        "max_num_batched_tokens": sc.max_num_batched_tokens,
        "max_num_seqs": sc.max_num_seqs,
        "chunked_prefill_enabled": getattr(sc, "chunked_prefill_enabled", None),
        "long_prefill_token_threshold":
            getattr(sc, "long_prefill_token_threshold", None),
        "pipeline_parallel_size": pc.pipeline_parallel_size,
        "tensor_parallel_size": pc.tensor_parallel_size,
        "executor": type(llm.llm_engine.engine_core).__name__,
    }
    print("[diag] effective scheduler config: " + json.dumps(eff))

    vocab = llm.llm_engine.model_config.get_vocab_size()
    rng = random.Random(args.seed)
    rows = []

    budget = sc.max_num_batched_tokens
    for bs in args.batch_sizes:
        prompts = make_prompts(bs, args.input_len, vocab, rng)
        toks = bs * args.input_len
        # How many scheduler steps this prefill must take at the budget in
        # force.  Printed next to the timing because it is the whole point.
        chunks = -(-toks // budget)

        timed(llm, prompts, 1)                              # warm this shape
        timed(llm, prompts, min(8, args.output_len))

        ttfts = [timed(llm, prompts, 1) for _ in range(args.reps)]
        if args.prefill_only:
            totals = [float("nan")]
        else:
            totals = [timed(llm, prompts, args.output_len)
                      for _ in range(args.reps)]

        t_pre = statistics.median(ttfts)
        t_tot = statistics.median(totals)
        tpot_ms = ((t_tot - t_pre) / (args.output_len - 1) * 1e3
                   if args.prefill_only is False else float("nan"))
        pre_tps = toks / t_pre

        rows.append({
            "backend": args.label, "model": args.model,
            "tp": args.tp, "pp": args.pp, "batch_size": bs,
            "input_len": args.input_len, "output_len": args.output_len,
            "max_num_batched_tokens": budget,
            "prefill_tokens": toks, "prefill_chunks": chunks,
            "ttft_ms": round(t_pre * 1e3, 3),
            "ttft_min_ms": round(min(ttfts) * 1e3, 3),
            "ttft_max_ms": round(max(ttfts) * 1e3, 3),
            "prefill_tok_per_s": round(pre_tps, 1),
            "tpot_ms": round(tpot_ms, 4) if tpot_ms == tpot_ms else "",
            "total_s": round(t_tot, 4) if t_tot == t_tot else "",
            "output_tok_per_s": (round(bs * args.output_len / t_tot, 2)
                                 if t_tot == t_tot else ""),
            "reps": args.reps,
            "instance": args.instance,
            "detokenize": str(DETOKENIZE),
            "ttft_all_ms": ";".join(f"{t*1e3:.3f}" for t in ttfts),
        })
        print(f"  bs={bs:<3d} tok={toks:<6d} chunks={chunks}  "
              f"TTFT {t_pre*1e3:8.2f} ms "
              f"[{min(ttfts)*1e3:7.2f}..{max(ttfts)*1e3:7.2f}]  "
              f"prefill {pre_tps:9.0f} tok/s")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[diag] wrote {args.out}")


if __name__ == "__main__":
    main()
