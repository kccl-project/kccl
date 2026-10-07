#!/usr/bin/env bash
# ==============================================================================
# run_fig6a_instances.sh -- vLLM prefill throughput sampled across engine instances
# ==============================================================================
# Purpose
#   Produces the data for Fig. 6(a) of the CAL paper: prefill throughput of
#   LLaMA-2-7B at TP=4 / PP=2 on two nodes, HACCL vs NCCL, sampled over
#   INSTANCES fresh engine instances per backend.
#
#   Why instances, not repetitions: TTFT at a fixed batch size on PP=2 is not
#   unimodal.  Repetitions inside ONE engine instance land on 2-3 discrete
#   modes 5-30 % apart, and which mode holds the majority is a property of the
#   instance, not of the batch size.  A median over one instance therefore
#   reports which mode happened to win -- for example, one HACCL instance at
#   BS=8 gave 225 ms x10 and 276 ms x5 -- and can put a spurious notch into the
#   curve next to the real chunked-prefill boundary at BS=16, where the two
#   cannot be told apart.
#
#   The instance axis is sampled instead: INSTANCES fresh engines (default 9)
#   with identical settings and identical prompts (fixed seed).  Each
#   instance's fastest repetition is mode-stable -- every instance reaches the
#   fast mode, they differ only in how often -- and fig_vllm.py plots the
#   median of those per-instance bests with a min-max band across instances.
#   Both backends get exactly the same treatment.
#
#   Prefill only.  Decode (Fig. 6(b)) is stable across sweeps to within 0.02x
#   and is measured by bench_vllm_e2e.sh; repeating it here would cost about
#   4x the time for no change.
#
# Prerequisites
#   - everything bench_vllm_e2e.sh needs for its two-node config (vLLM venv on
#     both nodes, the HACCL backend installed with integrations/vllm/patch_vllm.py,
#     KCCL Python binding, model weights in HF_HOME on both nodes, Ray,
#     password-less ssh to NODE2, 4 GPUs per node)
#   - the prefill harness, BENCH (default
#     $PATCH_DIR/examples/bench_prefill_sched.py): bench_vllm_e2e.py's engine
#     settings plus --instance N and --prefill-only; it writes every
#     repetition's TTFT (ttft_all_ms) so fig_vllm.py can take each instance's
#     fastest repetition.
#
# Usage
#   bash scripts/run_fig6a_instances.sh
#
# Configurable variables
#   KCCL_ROOT     repository root (default: parent of this script's directory)
#   KCCL_CSV_DIR  CSV output root (default: $KCCL_ROOT/results); CSVs go to
#                 $KCCL_CSV_DIR/fig6a_inst
#   KCCL_LOG_DIR  log directory (default: $KCCL_ROOT/results/logs)
#   VENV          vLLM virtualenv (default: $HOME/venv-vllm)
#   PATCH_DIR     vLLM integration directory (default: $KCCL_ROOT/integrations/vllm)
#   BENCH         prefill harness (default: $PATCH_DIR/examples/bench_prefill_sched.py)
#   KCCL_PY       KCCL Python binding directory (default: $KCCL_ROOT/bindings/python)
#   HF_HOME       Hugging Face cache (default: $HOME/.cache/huggingface)
#   MODEL         HF model id (default: NousResearch/Llama-2-7b-hf)
#   NODE2         second node (default: node1)
#   RAY_HEAD      IP of this node that Ray workers connect to
#                 (default: first address of `hostname -I`)
#   RAY_PORT      Ray GCS port on the head node (default 6379); change it if
#                 another Ray cluster already listens there
#   INSTANCES     engine instances per backend (default 9)
#   REPS          repetitions per batch size inside one instance (default 7)
#   GRID          batch sizes (default "1 2 4 8 16 32 48 64")
#   BACKENDS      backends to run (default "nccl haccl")
#   SEED          prompt seed, identical for every instance (default 0)
#   IN_LEN / OUT_LEN   prompt / output length (default 512 / 128)
#
# Output
#   $KCCL_CSV_DIR/fig6a_inst/inst_<be>_i<NN>_<ts>.csv
#   $KCCL_LOG_DIR/fig6a_inst_<be>_i<NN>_<ts>.log
#
# Runtime: about 4 min per instance (engine start dominates), 9 x 2 ~ 70 min.
#
# Example
#   NODE2=node1 RAY_HEAD=<node-ip> bash scripts/run_fig6a_instances.sh
# ==============================================================================
set -uo pipefail

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
VENV="${VENV:-$HOME/venv-vllm}"
PATCH_DIR="${PATCH_DIR:-$KCCL_ROOT/integrations/vllm}"
KCCL_PY="${KCCL_PY:-$KCCL_ROOT/bindings/python}"
MODEL="${MODEL:-NousResearch/Llama-2-7b-hf}"
NODE2="${NODE2:-node1}"
RAY_HEAD="${RAY_HEAD:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
RAY_PORT="${RAY_PORT:-6379}"
# vLLM and every check below join exactly this cluster, never another
# Ray cluster that may be running on the same host.
export RAY_ADDRESS="$RAY_HEAD:$RAY_PORT"

INSTANCES="${INSTANCES:-9}"
REPS="${REPS:-7}"
# One grid for every instance, so every point gets the same number of draws.
GRID="${GRID:-1 2 4 8 16 32 48 64}"
BACKENDS="${BACKENDS:-nccl haccl}"
# Fixed on purpose: identical prompts in every instance, so the only thing
# that varies across instances is the instance.
SEED="${SEED:-0}"
IN_LEN="${IN_LEN:-512}"
OUT_LEN="${OUT_LEN:-128}"

CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
OUT_DIR="$CSV_DIR/fig6a_inst"
LOG_DIR="${KCCL_LOG_DIR:-$KCCL_ROOT/results/logs}"
TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR" "$LOG_DIR"
BENCH="${BENCH:-$PATCH_DIR/examples/bench_prefill_sched.py}"

[ -f "$BENCH" ] || {
    echo "[ERR] no prefill harness: $BENCH" >&2
    echo "      It must accept --instance and --prefill-only and write ttft_all_ms (see the header)." >&2
    exit 1; }
[ -f "$VENV/bin/activate" ] || { echo "[ERR] no venv: $VENV" >&2; exit 1; }
# shellcheck disable=SC1091
. "$VENV/bin/activate" || exit 1

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export VLLM_HACCL_MAX_SIZE_MB=256
export VLLM_HACCL_HIER_MIN_KIB=1024
# BS=64 x 128 output tokens of random ids trips vLLM 0.8.5's incremental
# detokenizer; the BS<=64 sweep runs with it off, so this matches it.
export BENCH_DETOKENIZE=0

HACCL_ENV=(VLLM_USE_HACCL_ALLREDUCE=1 VLLM_HACCL_STRICT=1
           VLLM_HACCL_PYTHON_PATH="$KCCL_PY"
           VLLM_HACCL_MAX_SIZE_MB=256 VLLM_HACCL_HIER_MIN_KIB=1024
           BENCH_DETOKENIZE=0)

# Ray workers inherit the environment of `ray start`, so the backend is fixed
# when the cluster comes up -- one restart per backend, not per instance.
ray_up() {
    local be="$1" env=()
    [ "$be" = haccl ] && env=("${HACCL_ENV[@]}")
    ray stop --force >/dev/null 2>&1
    ssh -o BatchMode=yes "$NODE2" "$VENV/bin/ray stop --force" >/dev/null 2>&1
    sleep 3
    # Wait for GPU memory to come back.  A still-dying worker holding memory
    # makes the next engine fail during memory profiling, which reads as a
    # backend bug but is leftover state.
    for node in "" "$NODE2"; do
        for _ in $(seq 12); do
            if [ -z "$node" ]; then
                used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -rn | head -1)
            else
                used=$(ssh -o BatchMode=yes "$node" "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits" | sort -rn | head -1)
            fi
            [ "${used:-9999}" -lt 1024 ] && break
            sleep 5
        done
    done
    env "${env[@]}" ray start --head --node-ip-address="$RAY_HEAD" --port="$RAY_PORT" --num-gpus=4 >/dev/null 2>&1
    sleep 5
    ssh -o BatchMode=yes "$NODE2" \
        "env ${env[*]} HF_HOME=$HF_HOME $VENV/bin/ray start --address=$RAY_HEAD:$RAY_PORT --num-gpus=4" >/dev/null 2>&1
    sleep 6
    python -c "import ray; ray.init(address='$RAY_ADDRESS'); g=int(ray.cluster_resources().get('GPU',0)); print('  ray GPUs:',g); assert g==8,g"
}

cd "$PATCH_DIR" || exit 1
echo "=== Fig. 6(a) instance sweep  ts=$TS ==="
echo "    instances=$INSTANCES  reps=$REPS  grid='$GRID'  seed=$SEED"
echo "    vllm=$(python -c 'import vllm;print(vllm.__version__)' 2>/dev/null | tail -1)"
echo "    harness=$BENCH"
echo "    out=$OUT_DIR"
START=$SECONDS

for BE in $BACKENDS; do
    echo ""; echo "########## ray cluster for $BE ##########"
    ray_up "$BE" || { echo "[ERR] ray not 8 GPUs -- skipping $BE" >&2; continue; }
    ENVV=(); [ "$BE" = haccl ] && ENVV=("${HACCL_ENV[@]}")

    for i in $(seq 1 "$INSTANCES"); do
        NN=$(printf '%02d' "$i")
        CSV="$OUT_DIR/inst_${BE}_i${NN}_${TS}.csv"
        LOG="$LOG_DIR/fig6a_inst_${BE}_i${NN}_${TS}.log"
        echo "--- $BE instance $i/$INSTANCES  ($((SECONDS-START))s elapsed) ---"
        # A fresh python process per instance: a new engine, new Ray actors,
        # new placement.  That is the axis being sampled; reusing one engine
        # and only adding repetitions would not sample it.
        env "${ENVV[@]}" python "$BENCH" --model "$MODEL" --tp 4 --pp 2 \
            --input-len "$IN_LEN" --output-len "$OUT_LEN" --reps "$REPS" \
            --batch-sizes $GRID --seed "$SEED" --instance "$i" \
            --prefill-only --label "$BE" --out "$CSV" \
            >"$LOG" 2>&1 \
            && grep -e '^\[diag\] effective' -e '^  bs=' "$LOG" \
            || { echo "    [FAIL] see $LOG"; tail -5 "$LOG" | sed 's/^/    /'; }
    done
done

ray stop --force >/dev/null 2>&1
ssh -o BatchMode=yes "$NODE2" "$VENV/bin/ray stop --force" >/dev/null 2>&1
echo ""
echo "=== done in $(( (SECONDS-START)/60 )) min  TS=$TS ==="
ls -1 "$OUT_DIR"/inst_*_"$TS".csv | sed 's/^/  /'
date
