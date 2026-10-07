#!/usr/bin/env bash
# ==============================================================================
# check_hier_correctness.sh -- correctness check of the hierarchical all-reduce
#                              path through the KCCL vLLM backend
# ==============================================================================
# Purpose
#   Repeatedly pushes a sequence of tensor shapes (hidden size 4096, fp16,
#   i.e. tokens x 8 KiB) through the KCCL all-reduce backend on 4 GPUs and
#   counts how many (rank, rep) checks came back BAD.  Shapes on both sides
#   of the flat/hierarchical threshold are mixed on purpose; any BAD result
#   points at an ordering problem between hierarchy levels.
#
# Prerequisites
#   - vLLM venv with the KCCL all-reduce backend installed (see bench_vllm_e2e.sh)
#   - integrations/vllm/examples/probe_hier_corr.py (PATCH_DIR)
#   - 4 GPUs on one node
#
# Usage
#   bash scripts/check_hier_correctness.sh
#
# Configurable variables
#   KCCL_ROOT   repository root (default: parent of this script's directory)
#   VENV        vLLM virtualenv (default: $HOME/venv-vllm)
#   PATCH_DIR   vLLM integration directory (default: $KCCL_ROOT/integrations/vllm)
#   KCCL_PY     KCCL Python binding directory (default: $KCCL_ROOT/bindings/python)
#   HF_HOME     Hugging Face cache (default: $HOME/.cache/huggingface)
#   TRIALS      independent torchrun launches (default 5)
#   REPS        repetitions per shape within one launch (default 6)
#   MIN         VLLM_HACCL_HIER_MIN_KIB, hierarchical threshold in KiB (default 512)
#   TOKENS      shape sequence (default "32 64 128 512")
#   DTYPE       tensor dtype (default float16)
#   EXTRA_ENV   extra env assignments, e.g. "KCCL_HIER_LEVEL_FLUSH=0"
#
# Example
#   TRIALS=3 MIN=1024 bash scripts/check_hier_correctness.sh
# ==============================================================================
set -uo pipefail
KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
VENV="${VENV:-$HOME/venv-vllm}"
PATCH_DIR="${PATCH_DIR:-$KCCL_ROOT/integrations/vllm}"
KCCL_PY="${KCCL_PY:-$KCCL_ROOT/bindings/python}"
# shellcheck disable=SC1091
. "$VENV/bin/activate"
cd "$PATCH_DIR" || exit 1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
MIN=${MIN:-512}
TOKENS=${TOKENS:-32 64 128 512}
REPS=${REPS:-6}
TRIALS=${TRIALS:-5}

tot_bad=0; tot_ok=0
for t in $(seq 1 "$TRIALS"); do
  out=$(env VLLM_USE_HACCL_ALLREDUCE=1 VLLM_HACCL_STRICT=1 \
      VLLM_HACCL_PYTHON_PATH="$KCCL_PY" \
      VLLM_HACCL_MAX_SIZE_MB=256 VLLM_HACCL_HIER_MIN_KIB="$MIN" \
      ${EXTRA_ENV:-} \
      torchrun --nproc-per-node=4 examples/probe_hier_corr.py \
        --dtype "${DTYPE:-float16}" --tokens $TOKENS --reps "$REPS" 2>&1)
  # ranks interleave on one line, so count occurrences and not lines
  bad=$(printf '%s\n' "$out" | grep -o ' BAD ' | wc -l)
  ok=$(printf '%s\n' "$out"  | grep -o ' ok' | wc -l)
  tot_bad=$((tot_bad+bad)); tot_ok=$((tot_ok+ok))
  echo "trial $t: ok=$ok bad=$bad"
  printf '%s\n' "$out" | grep ' BAD ' | sed 's/^/    /' | sort -u | head -4
done
echo "TOTAL ok=$tot_ok bad=$tot_bad   (MIN=$MIN TOKENS='$TOKENS' EXTRA_ENV='${EXTRA_ENV:-}')"
