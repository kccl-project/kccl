#!/usr/bin/env bash
# ==============================================================================
# bench_vllm_graphmode.sh -- cost of eager mode for the NCCL baseline, TP=4 / PP=2
# ==============================================================================
# Purpose
#   Produces the NCCL CUDA-graph reference for Fig. 6(b) of the CAL paper (the
#   optional dashed curve, and the eager-vs-graph tables fig_vllm.py prints).
#
#   HACCL's host-side wait cannot be captured into a CUDA graph, so Fig. 6
#   runs both backends eager.  This script quantifies what that costs NCCL, in
#   the configuration Fig. 6 plots (TP=4, PP=2 on two nodes).  PP=2 halves the
#   layers per rank and puts NCCL P2P between the stages, so the CUDA-graph
#   gain measured at PP=1 does not carry over and has to be measured here.
#
#   NCCL only, two labels per repeat:
#     nccleager   enforce_eager=True    same mode as Fig. 6 (control)
#     ncclgraph   enforce_eager=False   vLLM default mode (CUDA graphs)
#
#   vLLM's custom all-reduce stays disabled in both: vLLM turns it off by
#   itself at TP=4 on a topology with NVLink only inside GPU pairs, so it is a
#   no-op there, and holding it fixed keeps CUDA graphs the single variable.
#
#   The labels deliberately have NO underscore after 'nccl'.  fig_vllm.py
#   globs bench_vllm_tp4pp2_nccl_*.csv for Fig. 6's own NCCL series, and a
#   name like 'nccl_eager_*' would match that glob and silently fold
#   graph-mode runs into it.
#
#   REPEATS=3 because fig_vllm.py takes the median of the 3 newest CSVs per
#   (config, backend): TTFT is single-shot and scatters across whole-sweep
#   repeats, so a single run is not comparable to the plotted medians.
#
# Prerequisites
#   - everything bench_vllm_e2e.sh needs for its two-node config (vLLM venv on
#     both nodes, model weights in HF_HOME on both nodes, Ray, password-less
#     ssh to NODE2, 4 GPUs per node)
#   - the harness, BENCH (default $PATCH_DIR/examples/bench_vllm_e2e.py), which
#     takes enforce_eager and disable_custom_all_reduce from the environment
#     variables BENCH_ENFORCE_EAGER and BENCH_DISABLE_CUSTOM_AR (1/0, default 1).
#
# Usage
#   bash scripts/bench_vllm_graphmode.sh
#
# Configurable variables
#   KCCL_ROOT     repository root (default: parent of this script's directory)
#   KCCL_CSV_DIR  CSV output directory (default: $KCCL_ROOT/results)
#   KCCL_LOG_DIR  log directory (default: $KCCL_ROOT/results/logs)
#   VENV          vLLM virtualenv (default: $HOME/venv-vllm)
#   PATCH_DIR     vLLM integration directory (default: $KCCL_ROOT/integrations/vllm)
#   BENCH         harness (default: $PATCH_DIR/examples/bench_vllm_e2e.py)
#   HF_HOME       Hugging Face cache (default: $HOME/.cache/huggingface)
#   HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE   offline model loading (default 1)
#   MODEL         HF model id (default: NousResearch/Llama-2-7b-hf)
#   NODE2         second node (default: node1)
#   RAY_HEAD      IP of this node that Ray workers connect to
#                 (default: first address of `hostname -I`)
#   RAY_PORT      Ray GCS port on the head node (default 6379); change it if
#                 another Ray cluster already listens there
#   BATCH_SIZES REPS IN_LEN OUT_LEN   sweep parameters (as bench_vllm_e2e.sh)
#   REPEATS       whole-sweep repeats per label (default 3)
#
# Output CSV
#   $KCCL_CSV_DIR/bench_vllm_tp4pp2_{nccleager,ncclgraph}_<ts>.csv
#   $KCCL_LOG_DIR/vllm_tp4pp2_{nccleager,ncclgraph}_<ts>.log
#
# Example
#   NODE2=node1 RAY_HEAD=<node-ip> bash scripts/bench_vllm_graphmode.sh
# ==============================================================================
set -uo pipefail

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
VENV="${VENV:-$HOME/venv-vllm}"
PATCH_DIR="${PATCH_DIR:-$KCCL_ROOT/integrations/vllm}"
BENCH="${BENCH:-$PATCH_DIR/examples/bench_vllm_e2e.py}"
MODEL="${MODEL:-NousResearch/Llama-2-7b-hf}"
NODE2="${NODE2:-node1}"
RAY_HEAD="${RAY_HEAD:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
RAY_PORT="${RAY_PORT:-6379}"
# vLLM and every check below join exactly this cluster, never another
# Ray cluster that may be running on the same host.
export RAY_ADDRESS="$RAY_HEAD:$RAY_PORT"
BATCH_SIZES="${BATCH_SIZES:-1 2 4 8 16 32}"
REPS="${REPS:-3}"
IN_LEN="${IN_LEN:-512}"
OUT_LEN="${OUT_LEN:-128}"
REPEATS="${REPEATS:-3}"

CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
LOG_DIR="${KCCL_LOG_DIR:-$KCCL_ROOT/results/logs}"
mkdir -p "$CSV_DIR" "$LOG_DIR"

[ -f "$VENV/bin/activate" ] || { echo "[ERR] no venv at $VENV" >&2; exit 1; }
# shellcheck disable=SC1091
. "$VENV/bin/activate"
[ -f "$BENCH" ] || {
    echo "[ERR] no harness: $BENCH" >&2
    echo "      It must honour BENCH_ENFORCE_EAGER / BENCH_DISABLE_CUSTOM_AR (see the header)." >&2
    exit 1; }

unset CUDA_VISIBLE_DEVICES            # the two-node config uses all 4 GPUs per node
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
# The weights must already be cached in HF_HOME on both nodes.  Without this,
# a Ray worker contacts huggingface.co during LLM() and a network hiccup kills
# the run.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
unset VLLM_USE_HACCL_ALLREDUCE VLLM_HACCL_STRICT   # NCCL only, both runs

cd "$PATCH_DIR" || exit 1

echo "=== $(hostname)+$NODE2  Fig. 6 config (TP=4 PP=2) graph-mode cost ==="
echo "    vllm = $(python -c 'import vllm;print(vllm.__version__)' 2>/dev/null | tail -1)"
echo "    harness = $BENCH"
echo "    repeats=$REPEATS  reps/point=$REPS  bs='$BATCH_SIZES'"
echo ""

ray_down() {
    ray stop --force >/dev/null 2>&1
    ssh -o BatchMode=yes "$NODE2" "$VENV/bin/ray stop --force" >/dev/null 2>&1
    sleep 3
    # A still-dying worker holding memory makes the NEXT run fail inside
    # _assert_memory_footprint_increased_during_profiling, which reads as a
    # benchmark bug but is leftover state.
    for node in "" "$NODE2"; do
        for _ in $(seq 12); do
            if [ -z "$node" ]; then
                used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -rn | head -1)
            else
                used=$(ssh -o BatchMode=yes "$node" \
                    "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits" | sort -rn | head -1)
            fi
            [ "${used:-9999}" -lt 1024 ] && break
            sleep 5
        done
        echo "    ${node:-$(hostname)} max GPU mem: ${used} MiB"
    done
}

ray_up() {
    ray start --head --node-ip-address="$RAY_HEAD" --port="$RAY_PORT" --num-gpus=4 >/dev/null 2>&1
    sleep 5
    ssh -o BatchMode=yes "$NODE2" \
        "env HF_HOME=$HF_HOME HF_HUB_OFFLINE=$HF_HUB_OFFLINE TRANSFORMERS_OFFLINE=$TRANSFORMERS_OFFLINE $VENV/bin/ray start --address=$RAY_HEAD:$RAY_PORT --num-gpus=4" \
        >/dev/null 2>&1
    sleep 6
    python -c "import ray; ray.init(address='$RAY_ADDRESS'); g=int(ray.cluster_resources().get('GPU',0)); print('    ray GPUs:',g); assert g==8,g"
}

run_one() {   # label  BENCH_ENFORCE_EAGER  ts
    local label="$1" eager="$2" ts="$3"
    echo "--- $label  (enforce_eager=$eager)  ts=$ts ---"
    ray_down
    ray_up || { echo "[ERR] ray cluster not 8 GPUs -- skipping $label" >&2; return 1; }
    BENCH_ENFORCE_EAGER="$eager" BENCH_DISABLE_CUSTOM_AR=1 \
    python "$BENCH" \
        --model "$MODEL" --input-len "$IN_LEN" --output-len "$OUT_LEN" \
        --reps "$REPS" --batch-sizes $BATCH_SIZES --tp 4 --pp 2 \
        --label "$label" \
        --out "$CSV_DIR/bench_vllm_tp4pp2_${label}_${ts}.csv" \
        2>&1 | tee "$LOG_DIR/vllm_tp4pp2_${label}_${ts}.log" \
        | grep -E "^  bs=|^\[fig6\]|^\[cfg\]|^\[bench"
    echo ""
}

for i in $(seq "$REPEATS"); do
    TS="$(date +%Y%m%d_%H%M%S)"
    echo "########## repeat $i/$REPEATS  ts=$TS ##########"
    run_one nccleager 1 "$TS"
    run_one ncclgraph 0 "$TS"
done

ray_down

echo "=== CSVs ==="
ls -l "$CSV_DIR"/bench_vllm_tp4pp2_nccl{eager,graph}_*.csv 2>/dev/null | awk '{printf "  %8s  %s\n", $5, $9}'
echo ""
echo "SANITY: these files must NOT match Fig. 6's baseline glob; count of bench_vllm_tp4pp2_nccl_*.csv"
echo "(should equal the number of NCCL sweeps from bench_vllm_e2e.sh):"
ls "$CSV_DIR"/bench_vllm_tp4pp2_nccl_*.csv 2>/dev/null | wc -l
exit 0
