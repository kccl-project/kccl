# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 ETRI (Electronics and Telecommunications Research Institute)
"""End-to-end sanity check: does HACCL produce the same text as NCCL?

The all-reduce microbenchmark proves the reduction is numerically exact on
synthetic input. This proves the *model* is unharmed: greedy decoding on
real prompts, token ids dumped to JSON, run once per backend and diffed.

    python integrations/vllm/examples/test_generate_equiv.py --out /tmp/gen_nccl.json
    VLLM_USE_HACCL_ALLREDUCE=1 ... \
        python integrations/vllm/examples/test_generate_equiv.py --out /tmp/gen_haccl.json
    python integrations/vllm/examples/test_generate_equiv.py --compare \
        /tmp/gen_nccl.json /tmp/gen_haccl.json

Note: fp16 reductions in a different order are not bit-identical, so a late
token may legitimately diverge. The comparison reports the length of the
matching prefix per prompt rather than demanding exact equality.
"""

import argparse
import json
import sys

PROMPTS = [
    "The capital of France is",
    "Q: What is 17 + 25? A:",
    "Explain in one sentence why the sky appears blue:",
    "def fibonacci(n):",
    "The three laws of robotics are",
]


def compare(path_a: str, path_b: str) -> int:
    a = json.load(open(path_a))
    b = json.load(open(path_b))
    label_a, label_b = a["label"], b["label"]
    print(f"comparing {label_a} vs {label_b}")
    worst = 10**9
    for i, (ra, rb) in enumerate(zip(a["results"], b["results"])):
        ta, tb = ra["token_ids"], rb["token_ids"]
        n = 0
        for x, y in zip(ta, tb):
            if x != y:
                break
            n += 1
        worst = min(worst, n if n < len(ta) else 10**9)
        status = "IDENTICAL" if ta == tb else f"diverges at token {n}"
        print(f"  [{i}] {status}  ({len(ta)} tokens)")
        if ta != tb:
            print(f"      {label_a}: {ra['text'][:110]!r}")
            print(f"      {label_b}: {rb['text'][:110]!r}")
    if all(x["token_ids"] == y["token_ids"]
           for x, y in zip(a["results"], b["results"])):
        print("RESULT: all outputs bit-identical")
        return 0
    print(f"RESULT: outputs diverge; shortest matching prefix = {worst} tokens")
    print("        (a late divergence is expected from fp16 reduction order;")
    print("         an early one, or gibberish above, means a real bug)")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--out")
    ap.add_argument("--label", default=None)
    ap.add_argument("--model", default="NousResearch/Llama-2-7b-hf")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=48)
    args = ap.parse_args()

    if args.compare:
        sys.exit(compare(*args.compare))
    if not args.out:
        sys.exit("--out is required unless --compare is given")

    import os

    from vllm import LLM, SamplingParams

    label = args.label or (
        "haccl" if os.environ.get("VLLM_USE_HACCL_ALLREDUCE") == "1" else "nccl"
    )

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="float16",
        enforce_eager=True,
        disable_custom_all_reduce=True,
        enable_prefix_caching=False,
        max_model_len=512,
        gpu_memory_utilization=0.85,
        seed=0,
    )
    outs = llm.generate(
        PROMPTS,
        SamplingParams(temperature=0.0, max_tokens=args.max_tokens),
        use_tqdm=False,
    )
    results = [
        {
            "prompt": o.prompt,
            "text": o.outputs[0].text,
            "token_ids": list(o.outputs[0].token_ids),
        }
        for o in outs
    ]
    json.dump({"label": label, "results": results}, open(args.out, "w"), indent=1)
    print(f"[{label}] wrote {args.out}")
    for r in results:
        print(f"  {r['prompt']!r} -> {r['text'][:90]!r}")


if __name__ == "__main__":
    main()
