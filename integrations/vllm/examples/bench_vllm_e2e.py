# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 ETRI (Electronics and Telecommunications Research Institute)
"""End-to-end vLLM inference benchmark: KCCL all-reduce backend vs NCCL.

Sweeps batch size at fixed input/output length and reports TTFT, TPOT
(decode latency per token) and throughput.  One process per backend -- the
backend is selected by environment variable at engine start, so run this
script twice and pass a different ``--label``/``--out``.

TTFT/TPOT split
---------------
TPOT is derived rather than read from engine metrics, so it does not depend
on which metrics this vLLM version exposes:

    run A: max_tokens=1        -> t_prefill  (= TTFT)
    run B: max_tokens=OUT      -> t_total
    TPOT = (t_total - t_prefill) / (OUT - 1)

Both runs use the same prompts and the same engine instance.

Fairness
--------
* ``--enforce-eager`` is mandatory: KCCL blocks on the host and spins on
  semaphores, so it cannot be captured into a CUDA graph.  The NCCL
  baseline is measured with the same setting.
* vLLM's own custom all-reduce is disabled in both runs, so the baseline is
  genuinely NCCL rather than vLLM's hand-written reduction kernel.
* Prefix caching is off and every request gets distinct random token ids,
  so no batch is served partly from cache.

Usage::

    # NCCL baseline
    python integrations/vllm/examples/bench_vllm_e2e.py \
        --model meta-llama/Llama-2-7b-hf --label nccl \
        --out /tmp/vllm_nccl.csv

    # KCCL all-reduce backend
    VLLM_USE_HACCL_ALLREDUCE=1 VLLM_HACCL_STRICT=1 \
    VLLM_HACCL_PYTHON_PATH=$HOME/kccl/bindings/python \
    python integrations/vllm/examples/bench_vllm_e2e.py \
        --model meta-llama/Llama-2-7b-hf --label haccl \
        --out /tmp/vllm_haccl.csv
"""

import argparse
import asyncio
import csv
import os
import random
import statistics
import time

from vllm import LLM, SamplingParams

# Prompts are random token ids, so greedy decoding emits arbitrary ids too, and
# vLLM 0.8.5's incremental detokenizer raises on some of them:
#
#   Exception: Invalid prefix encountered while decoding stream.
#   Token ID: 30569, Expected prefix: 'ए', Actual string: '...'
#
# The chance of hitting it grows with batch_size x output_len: a default sweep
# (BS<=32) rarely hits it, while a sweep reaching BS=48 dies partway through.
# This benchmark counts token ids and never reads the text, so turning
# detokenization off costs it nothing -- vLLM then keeps the ids and skips the
# text path entirely (v1/engine/output_processor.py: tokenizer=None ->
# IncrementalDetokenizer base class, which still exposes output_token_ids).
#
# Default ON, so the standard configuration is what runs unless a sweep asks
# otherwise, and the choice lands in the run record either way.
DETOKENIZE = os.environ.get("BENCH_DETOKENIZE", "1") == "1"

# Engine mode.  The KCCL backend's host-side wait cannot be captured into a
# CUDA graph, so both backends are measured eager with vLLM's custom
# all-reduce off (the defaults).  Setting BENCH_ENFORCE_EAGER=0 and/or
# BENCH_DISABLE_CUSTOM_AR=0 runs the NCCL baseline in vLLM's default
# configuration instead, which is how the CUDA-graph reference curve of the
# decode-throughput figure is measured (scripts/bench_vllm_graphmode.sh).
_EAGER = os.environ.get("BENCH_ENFORCE_EAGER", "1") == "1"
_NO_CUSTOM_AR = os.environ.get("BENCH_DISABLE_CUSTOM_AR", "1") == "1"


def make_prompts(n: int, in_len: int, vocab: int, rng: random.Random):
    """n distinct prompts of exactly in_len tokens each.

    Ids are drawn away from the low range so we do not accidentally emit
    special tokens, and every prompt is unique so prefix caching (even if
    something re-enables it) cannot shorten a prefill.
    """
    return [
        {"prompt_token_ids": [rng.randrange(100, vocab - 100) for _ in range(in_len)]}
        for _ in range(n)
    ]


def _params(max_tokens: int) -> SamplingParams:
    return SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        min_tokens=max_tokens,  # every sequence decodes exactly max_tokens
        ignore_eos=True,
        detokenize=DETOKENIZE,
    )


class AsyncRunner:
    """Same measurement through AsyncLLMEngine.

    vLLM 0.7.3 refuses pipeline parallelism on the offline ``LLM`` class
    ("only supported through AsyncLLMEngine"), so TP=4/PP=2 has to go this
    way.  Both configurations then use this runner, not just the PP one:
    measuring TP=2 through ``LLM`` and TP=4/PP=2 through the async engine
    would put a harness difference inside the very comparison being made
    between them.

    NOTE (V0 only).  ``vllm.engine.async_llm_engine.AsyncLLMEngine`` *is* the
    V0 engine.  On a V1 install (0.8.0+) it still imports, so taking this path
    there would silently measure V0 under a V1 package -- exactly the mistake
    this benchmark exists to avoid.  V1 supports PP on the offline ``LLM``
    class, so ``main()`` keeps both configurations on that path instead.
    """

    def __init__(self, args):
        from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: PLC0415
        from vllm.engine.async_llm_engine import AsyncLLMEngine  # noqa: PLC0415

        self.engine = AsyncLLMEngine.from_engine_args(
            AsyncEngineArgs(
                model=args.model,
                tensor_parallel_size=args.tp,
                pipeline_parallel_size=args.pp,
                dtype=args.dtype,
                enforce_eager=_EAGER,
                disable_custom_all_reduce=_NO_CUSTOM_AR,
                enable_prefix_caching=False,
                max_model_len=args.input_len + args.output_len + 8,
                max_num_seqs=max(args.batch_sizes),
                gpu_memory_utilization=args.gpu_memory_utilization,
                seed=args.seed,
                disable_log_requests=True,
            )
        )
        self._seq = 0

    async def vocab_size(self) -> int:
        cfg = await self.engine.get_model_config()
        return cfg.get_vocab_size()

    async def _one(self, prompt, max_tokens: int):
        self._seq += 1
        rid = f"bench-{self._seq}"
        final = None
        async for out in self.engine.generate(prompt, _params(max_tokens), rid):
            final = out
        return final

    async def timed(self, prompts, max_tokens: int) -> float:
        """Wall time for the whole batch, submitted concurrently."""
        t0 = time.perf_counter()
        outs = await asyncio.gather(
            *[self._one(p, max_tokens) for p in prompts]
        )
        elapsed = time.perf_counter() - t0
        produced = sum(len(o.outputs[0].token_ids) for o in outs)
        want = len(prompts) * max_tokens
        if produced != want:
            raise RuntimeError(
                f"expected {want} generated tokens, got {produced} -- "
                "the timing would not be comparable"
            )
        return elapsed


def timed_generate(llm: LLM, prompts, max_tokens: int) -> float:
    """Wall time of one generate() call, in seconds."""
    params = _params(max_tokens)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, params, use_tqdm=False)
    elapsed = time.perf_counter() - t0
    produced = sum(len(o.outputs[0].token_ids) for o in outs)
    want = len(prompts) * max_tokens
    if produced != want:
        raise RuntimeError(
            f"expected {want} generated tokens, got {produced} -- "
            "the timing would not be comparable"
        )
    return elapsed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--label", type=str, required=True, help="nccl | haccl")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument(
        "--pp",
        type=int,
        default=1,
        help="pipeline parallel size. With TP=4/PP=2 on two 4-GPU nodes vLLM "
        "puts each TP group inside one node (TP is the innermost dimension), "
        "so KCCL still only ever reduces intra-node; the cross-node traffic "
        "is PP send/recv on NCCL.",
    )
    p.add_argument("--input-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=128)
    p.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32]
    )
    p.add_argument("--reps", type=int, default=3, help="timed repetitions per point")
    p.add_argument("--dtype", type=str, default="float16")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--force-async",
        action="store_true",
        help="use AsyncLLMEngine even when PP=1, so a PP=1 and a PP>1 sweep "
        "are measured by the same harness and can be compared to each other. "
        "V0 ONLY -- AsyncLLMEngine is the V0 engine, so passing this on a V1 "
        "install measures V0. On V1 leave it off; PP works on `LLM` there.",
    )
    args = p.parse_args()

    haccl_on = os.environ.get("VLLM_USE_HACCL_ALLREDUCE") == "1"
    print(f"[bench] label={args.label}  VLLM_USE_HACCL_ALLREDUCE={haccl_on}")
    print(f"[bench] detokenize={DETOKENIZE}")
    print(f"[bench] enforce_eager={_EAGER}  disable_custom_all_reduce={_NO_CUSTOM_AR}")
    if args.label == "haccl" and not haccl_on:
        raise SystemExit("--label haccl but VLLM_USE_HACCL_ALLREDUCE is not 1")
    if args.label == "nccl" and haccl_on:
        raise SystemExit("--label nccl but VLLM_USE_HACCL_ALLREDUCE=1 is set")

    max_len = args.input_len + args.output_len + 8

    # V1 (default from vLLM 0.8.0) supports PP on the offline `LLM` class, and
    # its `AsyncLLMEngine` is still the V0 engine -- see AsyncRunner. So on V1
    # both configurations stay on `LLM`, which keeps the harness identical
    # between them for the same reason AsyncRunner's docstring gives for V0.
    try:
        import vllm.envs as vllm_envs  # noqa: PLC0415
        on_v1 = bool(getattr(vllm_envs, "VLLM_USE_V1", False))
    except Exception:
        on_v1 = False
    use_async = args.force_async or (args.pp > 1 and not on_v1)
    print(f"[bench] V1={on_v1}")

    if use_async:
        runner = AsyncRunner(args)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        vocab = loop.run_until_complete(runner.vocab_size())

        def measure(prompts, max_tokens):
            return loop.run_until_complete(runner.timed(prompts, max_tokens))
    else:
        llm = LLM(
            model=args.model,
            tensor_parallel_size=args.tp,
            # Must be passed explicitly: without it a --pp 2 sweep would
            # silently run PP=1 and the CSV would be mislabelled.
            pipeline_parallel_size=args.pp,
            # V1 gates PP on the Ray executor specifically
            # (arg_utils.py: `pp > 1 and distributed_executor_backend != "ray"`
            # -> "Falling back to V0"), and V0 then refuses PP on `LLM`. So
            # asking for PP without this crashes instead of measuring V1.
            distributed_executor_backend="ray" if args.pp > 1 else None,
            dtype=args.dtype,
            # KCCL cannot be captured into a CUDA graph; the NCCL baseline
            # runs eager too so the two are comparable.
            enforce_eager=_EAGER,
            # Keep the baseline on NCCL proper, not vLLM's custom AR kernel.
            disable_custom_all_reduce=_NO_CUSTOM_AR,
            enable_prefix_caching=False,
            max_model_len=max_len,
            max_num_seqs=max(args.batch_sizes),
            gpu_memory_utilization=args.gpu_memory_utilization,
            seed=args.seed,
        )
        vocab = llm.llm_engine.model_config.get_vocab_size()

        def measure(prompts, max_tokens):
            return timed_generate(llm, prompts, max_tokens)

    print(f"[bench] engine={'async' if use_async else 'offline LLM'} "
          f"TP={args.tp} PP={args.pp}")
    rng = random.Random(args.seed)
    rows = []

    for bs in args.batch_sizes:
        prompts = make_prompts(bs, args.input_len, vocab, rng)

        # Warm up this shape (allocator, kernel autotune, KCCL scratch).
        measure(prompts, 1)
        measure(prompts, min(8, args.output_len))

        ttfts, totals = [], []
        for _ in range(args.reps):
            ttfts.append(measure(prompts, 1))
            totals.append(measure(prompts, args.output_len))

        # Median over reps: robust to a single scheduler hiccup.
        t_prefill = statistics.median(ttfts)
        t_total = statistics.median(totals)
        tpot_ms = (t_total - t_prefill) / (args.output_len - 1) * 1e3
        throughput = bs * args.output_len / t_total

        rows.append(
            {
                "backend": args.label,
                "model": args.model,
                "tp": args.tp,
                "pp": args.pp,
                "batch_size": bs,
                "input_len": args.input_len,
                "output_len": args.output_len,
                "ttft_ms": round(t_prefill * 1e3, 3),
                "tpot_ms": round(tpot_ms, 4),
                "total_s": round(t_total, 4),
                "output_tok_per_s": round(throughput, 2),
                "reps": args.reps,
                # Non-numeric, so a numeric-only median over the CSV drops it --
                # it is here so the CSV says which configuration produced it.
                "detokenize": str(DETOKENIZE),
            }
        )
        print(
            f"  bs={bs:<3d} TTFT {t_prefill * 1e3:8.2f} ms  "
            f"TPOT {tpot_ms:7.3f} ms/token  "
            f"{throughput:8.2f} out-tok/s"
        )

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[bench] wrote {args.out}")
    print(
        "[bench] NOTE: confirm the engine log shows the intended all-reduce "
        "backend, and for the KCCL backend that no all-reduce fell back to NCCL "
        "(check the all-reduce call-count line the backend prints at shutdown)."
    )


if __name__ == "__main__":
    main()
