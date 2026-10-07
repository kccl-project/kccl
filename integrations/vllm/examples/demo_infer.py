# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 ETRI (Electronics and Telecommunications Research Institute)
"""Smallest thing that shows HACCL actually serving a vLLM generation.

Prints the prompt and the completion, plus which all-reduce backend the
tensor-parallel group ended up using, so a run is self-evidencing.

    # single node, TP=2
    python integrations/vllm/examples/demo_infer.py --tp 2 --prompt "San Francisco is"

    # two nodes, TP=4 PP=2 (needs a Ray cluster; see integrations/vllm/README.md)
    python integrations/vllm/examples/demo_infer.py --tp 4 --pp 2 --prompt "San Francisco is"

Set VLLM_USE_HACCL_ALLREDUCE=1 to use HACCL; leave it unset for NCCL.  With
VLLM_HACCL_STRICT=1 the engine refuses to start rather than silently falling
back, so "it ran" means "HACCL ran".
"""

import argparse
import asyncio
import os

from vllm import SamplingParams

DEFAULT_PROMPTS = [
    "San Francisco is",
    "The capital of France is",
]


def report_backend() -> None:
    """Name the all-reduce backend the TP group actually built.

    Only works when the TP group lives in THIS process, i.e. the V0 engine
    with PP=1.  On V1 the workers are separate processes (`VllmWorker`), and
    with Ray they are on another node, so the probe cannot see them -- the
    per-worker `HACCL all-reduce enabled` line in the engine log is the
    authoritative check there, not this.
    """
    try:
        from vllm.distributed.parallel_state import get_tp_group

        comm = get_tp_group().device_communicator
        haccl = getattr(comm, "haccl_ar_comm", None)
        if haccl is not None and not haccl.disabled:
            n_lvl = len(getattr(haccl, "_level_groups", []))
            extra = f", hierarchical over {n_lvl} levels" if n_lvl else ""
            print(f"[demo] all-reduce backend: HACCL (KCCL){extra}")
            return
        ca = getattr(comm, "ca_comm", None)
        if ca is not None and not ca.disabled:
            print("[demo] all-reduce backend: vLLM custom kernel")
            return
        print("[demo] all-reduce backend: NCCL")
    except Exception:  # pragma: no cover - diagnostics only
        # Expected on V1: no TP group in the driver process. Not an error.
        print("[demo] backend: workers are out-of-process (V1) -- check the "
              "'HACCL all-reduce enabled' lines in the log above")


def show(prompts, texts) -> None:
    print("")
    for p, t in zip(prompts, texts):
        print("=" * 68)
        print(f"QUERY : {p}")
        print(f"ANSWER: {t.strip()}")
    print("=" * 68)


def run_sync(args, prompts):
    from vllm import LLM

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        # V1 supports PP here; without this a --pp 2 run would silently be PP=1.
        pipeline_parallel_size=args.pp,
        # V1 gates PP on the Ray executor specifically (arg_utils.py:
        # `pp > 1 and distributed_executor_backend != "ray"` -> falls back to
        # V0, which then refuses PP on `LLM`).
        distributed_executor_backend="ray" if args.pp > 1 else None,
        dtype="float16",
        # HACCL blocks on the host, so it cannot be captured into a CUDA graph.
        enforce_eager=True,
        # Otherwise vLLM's own kernel, not NCCL, would be the comparison point.
        disable_custom_all_reduce=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=0,
    )
    report_backend()
    outs = llm.generate(
        prompts,
        SamplingParams(temperature=0.0, max_tokens=args.max_tokens),
        use_tqdm=False,
    )
    show(prompts, [o.outputs[0].text for o in outs])


def run_async(args, prompts):
    """PP > 1 path for the V0 engine only.

    vLLM 0.7.3 refuses PP on the offline ``LLM`` class, so it has to come
    through here.  ``AsyncLLMEngine`` *is* the V0 engine, so this must not be
    used on a V1 install -- ``main()`` routes PP to ``run_sync`` there.
    """
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    engine = AsyncLLMEngine.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            tensor_parallel_size=args.tp,
            pipeline_parallel_size=args.pp,
            dtype="float16",
            enforce_eager=True,
            disable_custom_all_reduce=True,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            seed=0,
            disable_log_requests=True,
        )
    )

    async def one(prompt, rid):
        final = None
        async for out in engine.generate(
            prompt,
            SamplingParams(temperature=0.0, max_tokens=args.max_tokens),
            rid,
        ):
            final = out
        return final.outputs[0].text

    async def main():
        return await asyncio.gather(
            *[one(p, f"demo-{i}") for i, p in enumerate(prompts)]
        )

    texts = asyncio.run(main())
    print("[demo] all-reduce backend: see the engine log above "
          "('HACCL all-reduce enabled' per worker)")
    show(prompts, texts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="NousResearch/Llama-2-7b-hf")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--pp", type=int, default=1)
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--max-model-len", type=int, default=512)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = ap.parse_args()

    prompts = args.prompt or DEFAULT_PROMPTS

    # V1 (default from vLLM 0.8.0) does PP on the offline `LLM` class, and its
    # AsyncLLMEngine is still the V0 engine -- see run_async. So only V0 takes
    # the async path.
    try:
        import vllm.envs as vllm_envs  # noqa: PLC0415
        on_v1 = bool(getattr(vllm_envs, "VLLM_USE_V1", False))
    except Exception:
        on_v1 = False

    print(f"[demo] model={args.model} TP={args.tp} PP={args.pp} "
          f"HACCL={os.environ.get('VLLM_USE_HACCL_ALLREDUCE', '0')} "
          f"engine={'V1' if on_v1 else 'V0'}")

    if args.pp > 1 and not on_v1:
        run_async(args, prompts)
    else:
        run_sync(args, prompts)


if __name__ == "__main__":
    main()
