#!/usr/bin/env bash
# ==============================================================================
# bench_vllm_e2e.sh -- end-to-end vLLM inference: KCCL all-reduce vs NCCL
# ==============================================================================
# Purpose
#   Measures LLaMA-2-7B inference in vLLM with the tensor-parallel all-reduce
#   served by the KCCL backend and by NCCL, plus the all-reduce alone at
#   decode shapes.  Run from the head node (node0) of a 1- or 2-node cluster.
#
#   Outputs, all tagged with one timestamp:
#     $KCCL_CSV_DIR/bench_vllm_tp<N>_{nccl,haccl}_<ts>.csv    E2E 1 node,
#                                    N = $CFG_A_TP (default 4)
#     $KCCL_CSV_DIR/bench_vllm_tp4pp2_{nccl,haccl}_<ts>.csv   E2E 2 nodes
#     $KCCL_CSV_DIR/bench_vllm_tp_ar_{nccl,vllmcustom,haccl}_<ts>.csv
#                                                            AllReduce alone
#     $KCCL_LOG_DIR/*_<ts>.log
#
#   Keep the tp_ar_* CSVs with the E2E ones: the fixed per-call gap they show
#   is what explains the end-to-end delta.
#
# Prerequisites
#   - the vLLM all-reduce backend from integrations/vllm installed into that venv
#     (PATCH_DIR = integrations/vllm: patch_vllm.py and examples/{test_tp_allreduce.py,
#     bench_vllm_e2e.py,test_generate_equiv.py})
#   - KCCL built with the GPU plugin and its Python binding (KCCL_PY/kccl.py)
#   - a Python venv with vLLM on CUDA 12.x.  Two engine generations were
#     validated; VENV selects which one runs:
#       $HOME/venv-vllm     vLLM 0.8.5  torch 2.6.0+cu124   V1 engine (default)
#       $HOME/venv-vllm-v0  vLLM 0.7.3  torch 2.5.1+cu124   V0 engine
#     Notes: a CUDA 12.4 driver cannot run vLLM releases built for CUDA 13
#     (major-version jump); click must be < 8.2 or `ray start` fails
#     ("not a valid Sentinel"); transformers must be capped (<5 on 0.8.5,
#     ==4.48.3 on 0.7.3); 0.8.5 is used instead of 0.8.0 because the latter
#     pins an xgrammar version no longer on PyPI.
#   - one-time setup, on BOTH nodes when the venv is not on a shared FS:
#       python3 -m pip install --user virtualenv
#       python3 -m virtualenv $VENV && . $VENV/bin/activate
#       # V0:  pip install 'vllm==0.7.3' 'transformers==4.48.3' 'click<8.2'
#       # V1:  pip install 'vllm==0.8.5' 'transformers<5'       'click<8.2'
#       python $PATCH_DIR/patch_vllm.py          # installs the KCCL backend
#       python -c "from huggingface_hub import snapshot_download as s; \
#         s('NousResearch/Llama-2-7b-hf', \
#           allow_patterns=['*.json','*.model','*.safetensors'])"
#   - 2-node config: Ray, password-less ssh to NODE2, 4 GPUs per node
#
# Usage
#   bash scripts/bench_vllm_e2e.sh
#   SKIP_E2E=1    bash scripts/bench_vllm_e2e.sh   # AllReduce only (fast)
#   SKIP_MICRO=1  bash scripts/bench_vllm_e2e.sh   # end-to-end only
#   SKIP_2NODE=1  bash scripts/bench_vllm_e2e.sh   # skip TP=4/PP=2 (single node)
#
# Configurable variables
#   KCCL_ROOT     repository root (default: parent of this script's directory)
#   KCCL_CSV_DIR  CSV output directory (default: $KCCL_ROOT/results)
#   KCCL_LOG_DIR  log directory (default: $KCCL_ROOT/results/logs)
#   VENV          vLLM virtualenv (default: $HOME/venv-vllm)
#   PATCH_DIR     vLLM integration directory (default: $KCCL_ROOT/integrations/vllm)
#   KCCL_PY       KCCL Python binding directory (default: $KCCL_ROOT/bindings/python)
#   HF_HOME       Hugging Face cache (default: $HOME/.cache/huggingface)
#   MODEL         HF model id (default: NousResearch/Llama-2-7b-hf)
#   TP            width of the AllReduce micro-benchmark (default 4)
#   CFG_A_TP      width of the single-node end-to-end sweep, config A (default 4)
#   NODE2         second node for the TP=4/PP=2 config (default: node1)
#   RAY_HEAD      IP of this node that Ray workers connect to
#                 (default: first address of `hostname -I`)
#   RAY_PORT      Ray GCS port on the head node (default 6379); change it if
#                 another Ray cluster already listens there
#   BATCH_SIZES REPS IN_LEN OUT_LEN   sweep parameters
#   VLLM_HACCL_MAX_SIZE_MB / VLLM_HACCL_HIER_MIN_KIB   backend thresholds
#
# Example
#   NODE2=node1 RAY_HEAD=<node-ip> bash scripts/bench_vllm_e2e.sh
# ==============================================================================
set -uo pipefail

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
VENV="${VENV:-$HOME/venv-vllm}"
PATCH_DIR="${PATCH_DIR:-$KCCL_ROOT/integrations/vllm}"
KCCL_PY="${KCCL_PY:-$KCCL_ROOT/bindings/python}"
MODEL="${MODEL:-NousResearch/Llama-2-7b-hf}"   # ungated mirror of meta-llama/Llama-2-7b-hf
TP="${TP:-4}"                                  # micro-benchmark width only
# Config A is the single-node end-to-end sweep.  TP=4 gives both curves the
# SAME TP group topology (4 GPUs spanning the node's two NV4 cliques), so the
# only difference between config A and B is the cross-node pipeline, which
# isolates the PP effect.  Set to 2 for a TP=2 sweep inside one clique.
CFG_A_TP="${CFG_A_TP:-4}"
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

CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
LOG_DIR="${KCCL_LOG_DIR:-$KCCL_ROOT/results/logs}"
TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$CSV_DIR" "$LOG_DIR"

[ -f "$VENV/bin/activate" ] || { echo "[ERR] no venv at $VENV (see header)" >&2; exit 1; }
# shellcheck disable=SC1091
. "$VENV/bin/activate"
[ -d "$PATCH_DIR/examples" ] || { echo "[ERR] not found: $PATCH_DIR/examples" >&2; exit 1; }
[ -f "$KCCL_PY/kccl.py" ]    || { echo "[ERR] not found: $KCCL_PY/kccl.py" >&2; exit 1; }

# On the reference node the NV4 cliques are {0,1} and {2,3}.  TP=2 must sit
# inside one clique or it runs over PCIe instead of NVLink; TP=4 necessarily
# spans both, which is the hierarchical case and also exactly the per-node
# TP group the two-node config forms.
if [ "$CFG_A_TP" -ge 4 ] || [ "$TP" -ge 4 ]; then DEFAULT_VIS=0,1,2,3; else DEFAULT_VIS=0,1; fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$DEFAULT_VIS}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
# 256 MiB > the largest TP all-reduce this sweep produces (BS 32 x 512 tokens
# x 4096 x fp16 = 128 MiB), so nothing falls back to NCCL.  The backend warns
# loudly if anything ever does.
export VLLM_HACCL_MAX_SIZE_MB="${VLLM_HACCL_MAX_SIZE_MB:-256}"

# Where the flat schedule hands over to the NVLink/PCIe hierarchy.  Prefill
# lands squarely in the window this decides (512 tokens x 4096 x fp16 =
# 4 MiB), where the flat path costs 322.3 us against the hierarchy's 249.9.
# 1024 KiB is the measured flat/hierarchy crossover and also the backend
# default; it is left explicit here so the value used for a run is in the
# run record and not only in a library default that can move.
export VLLM_HACCL_HIER_MIN_KIB="${VLLM_HACCL_HIER_MIN_KIB:-1024}"

# MAX_SIZE_MB must be in this array, not only exported: the NODE2 half of the
# two-node config starts its Ray workers over ssh with `env ${BE_ENV[*]} ...`,
# which carries ONLY this array.  Exporting reaches the head node's workers
# (they inherit this shell) but not NODE2's, which would then run on the
# 128 MiB default.  Each TP group is intra-node so that cannot hang, but it
# would give the two groups different fallback thresholds -- half the layers
# on KCCL and half on NCCL for any tensor between the two sizes.
KCCL_VLLM_ENV=(VLLM_USE_HACCL_ALLREDUCE=1
               VLLM_HACCL_STRICT=1                     # never silently fall back to NCCL
               VLLM_HACCL_PYTHON_PATH="$KCCL_PY"
               VLLM_HACCL_MAX_SIZE_MB="$VLLM_HACCL_MAX_SIZE_MB"
               VLLM_HACCL_HIER_MIN_KIB="$VLLM_HACCL_HIER_MIN_KIB")

# Which engine generation is this venv?  It decides the harness path:
#   V0 -- PP is refused on the offline `LLM` class, so both configurations go
#         through AsyncLLMEngine and config A needs --force-async to match B.
#   V1 -- PP works on `LLM`, and AsyncLLMEngine *is* V0, so passing
#         --force-async here would measure V0 under a V1 package.  Both
#         configurations stay on `LLM` instead; they still match each other.
# tail -1: importing vllm prints "Automatically detected platform cuda." on
# stdout, so the bare output is not just the flag.
ON_V1="$(python -c 'import vllm.envs as e;print(int(bool(getattr(e,"VLLM_USE_V1",False))))' 2>/dev/null \
         | tail -1 | tr -d '[:space:]')"
[ "$ON_V1" = 1 ] || ON_V1=0
if [ "$ON_V1" = 1 ]; then ASYNC_FLAG=(); else ASYNC_FLAG=(--force-async); fi

echo "=== $(hostname)  vLLM end-to-end  TP=$TP  ts=$TS ==="
echo "    model = $MODEL"
echo "    venv  = $VENV"
echo "    vllm  = $(python -c 'import vllm;print(vllm.__version__)')"
echo "    torch = $(python -c 'import torch;print(torch.__version__)')"
echo "    engine= $([ "$ON_V1" = 1 ] && echo V1 || echo V0)  (harness: $([ "$ON_V1" = 1 ] && echo 'offline LLM both configs' || echo 'AsyncLLMEngine both configs'))"
echo "    CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name --format=csv,noheader | sed 's/^/    GPU /'
echo ""

cd "$PATCH_DIR" || exit 1

# ──────────────────────────────────────────────────────────────────────────
# 1. AllReduce alone: correctness + latency at decode shapes.
#    Run this first -- it exercises the same path the end-to-end runs depend
#    on in ~10 s and fails loudly on a bootstrap or numerical bug.
# ──────────────────────────────────────────────────────────────────────────
if [ "${SKIP_MICRO:-0}" != 1 ]; then
    # --disable-custom-ar matters: without it vLLM serves small tensors with
    # its own kernel and the run is not an NCCL measurement at all.
    echo "--- AllReduce: NCCL (pynccl, custom AR off) ---"
    torchrun --nproc-per-node="$TP" examples/test_tp_allreduce.py \
        --disable-custom-ar --iters 300 --warmup 50 \
        --out "$CSV_DIR/bench_vllm_tp_ar_nccl_${TS}.csv" \
        2>&1 | tee "$LOG_DIR/tp_ar_nccl_${TS}.log" | grep -E "tokens=|backend=|WRONG"

    echo "--- AllReduce: vLLM custom AR (context only) ---"
    torchrun --nproc-per-node="$TP" examples/test_tp_allreduce.py \
        --iters 300 --warmup 50 \
        --out "$CSV_DIR/bench_vllm_tp_ar_vllmcustom_${TS}.csv" \
        2>&1 | tee "$LOG_DIR/tp_ar_vllmcustom_${TS}.log" | grep -E "tokens=|backend=|WRONG"

    echo "--- AllReduce: KCCL ---"
    env "${KCCL_VLLM_ENV[@]}" \
    torchrun --nproc-per-node="$TP" examples/test_tp_allreduce.py \
        --disable-custom-ar --iters 300 --warmup 50 \
        --out "$CSV_DIR/bench_vllm_tp_ar_haccl_${TS}.csv" \
        2>&1 | tee "$LOG_DIR/tp_ar_haccl_${TS}.log" | grep -E "tokens=|backend=|WRONG"
fi

# ──────────────────────────────────────────────────────────────────────────
# 2. End-to-end LLaMA-2-7B.  bench_vllm_e2e.py forces enforce_eager and
#    disable_custom_all_reduce for both backends.  The harness prefixes its
#    status lines with "[bench ...]"; only those and the per-batch rows are shown.
# ──────────────────────────────────────────────────────────────────────────
if [ "${SKIP_E2E:-0}" != 1 ]; then
    # Split whitespace-separated sizes without expanding filename patterns.
    read -r -a batch_size_args <<< "${BATCH_SIZES//$'\n'/ }"
    SWEEP=(--model "$MODEL" --input-len "$IN_LEN" --output-len "$OUT_LEN"
           --reps "$REPS" --batch-sizes "${batch_size_args[@]}")

    # ── Config A: single node, width $CFG_A_TP.  ASYNC_FLAG keeps A and B on
    #    the same harness on both engine generations -- see where it is set
    #    above.  The CSV infix carries the width so a TP=2 and a TP=4 sweep do
    #    not overwrite each other and the plotting script can pick either. ──
    A="tp${CFG_A_TP}"
    for BE in nccl haccl; do
        echo "--- E2E A) TP=$CFG_A_TP PP=1, $BE ---"
        if [ "$BE" = haccl ]; then BE_ENV=("${KCCL_VLLM_ENV[@]}"); else BE_ENV=(); fi
        env "${BE_ENV[@]}" \
        python examples/bench_vllm_e2e.py "${SWEEP[@]}" --tp "$CFG_A_TP" --pp 1 \
            "${ASYNC_FLAG[@]}" --label "$BE" \
            --out "$CSV_DIR/bench_vllm_${A}_${BE}_${TS}.csv" \
            2>&1 | tee "$LOG_DIR/vllm_${A}_${BE}_${TS}.log" | grep -E "^  bs=|^\[(fig|bench)"
    done

    # ── Config B: TP=4, PP=2 across both nodes.  Ray workers inherit the
    #    environment of `ray start`, so the backend is chosen before the
    #    cluster comes up -- hence a full restart per backend. ──
    if [ "${SKIP_2NODE:-0}" != 1 ]; then
        unset CUDA_VISIBLE_DEVICES   # config B wants all 4 GPUs per node
        for BE in nccl haccl; do
            echo "--- E2E B) TP=4 PP=2 two nodes, $BE ---"
            if [ "$BE" = haccl ]; then BE_ENV=("${KCCL_VLLM_ENV[@]}"); else BE_ENV=(); fi
            ray stop --force >/dev/null 2>&1
            ssh -o BatchMode=yes "$NODE2" "$VENV/bin/ray stop --force" >/dev/null 2>&1
            sleep 3
            # Wait for GPU memory to actually come back.  A crashed or
            # still-dying worker holding memory makes the NEXT run die in
            # `_assert_memory_footprint_increased_during_profiling`, which
            # reads as a backend bug but is really leftover state.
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
                echo "  ${node:-$(hostname)} max GPU mem in use: ${used} MiB"
            done
            env "${BE_ENV[@]}" ray start --head --node-ip-address="$RAY_HEAD" \
                --port="$RAY_PORT" --num-gpus=4 >/dev/null 2>&1
            sleep 5
            ssh -o BatchMode=yes "$NODE2" \
                "env ${BE_ENV[*]} HF_HOME=$HF_HOME $VENV/bin/ray start --address=$RAY_HEAD:$RAY_PORT --num-gpus=4" \
                >/dev/null 2>&1
            sleep 6
            python -c "import ray; ray.init(address='$RAY_ADDRESS'); g=int(ray.cluster_resources().get('GPU',0)); print('  ray GPUs:',g); assert g==8,g" \
                || { echo "[ERR] ray cluster not 8 GPUs -- skipping $BE" >&2; continue; }
            env "${BE_ENV[@]}" \
            python examples/bench_vllm_e2e.py "${SWEEP[@]}" --tp 4 --pp 2 \
                --label "$BE" --out "$CSV_DIR/bench_vllm_tp4pp2_${BE}_${TS}.csv" \
                2>&1 | tee "$LOG_DIR/vllm_tp4pp2_${BE}_${TS}.log" \
                | grep -E "^  bs=|^\[(fig|bench)|hierarchical over"
        done
        ray stop --force >/dev/null 2>&1
        ssh -o BatchMode=yes "$NODE2" "$VENV/bin/ray stop --force" >/dev/null 2>&1
    fi

    echo "--- generation equivalence (KCCL must match NCCL) ---"
    python examples/test_generate_equiv.py --out "$LOG_DIR/gen_nccl_${TS}.json" \
        > /dev/null 2>&1
    env "${KCCL_VLLM_ENV[@]}" \
    python examples/test_generate_equiv.py --out "$LOG_DIR/gen_haccl_${TS}.json" \
        > /dev/null 2>&1
    python examples/test_generate_equiv.py --compare \
        "$LOG_DIR/gen_nccl_${TS}.json" "$LOG_DIR/gen_haccl_${TS}.json"
fi

# ──────────────────────────────────────────────────────────────────────────
# 3. Sanity checks that must pass before the numbers are used.  The backend
#    logs "HACCL all-reduce enabled" once per worker and "... exceeds the ..."
#    whenever a tensor falls back to NCCL.
# ──────────────────────────────────────────────────────────────────────────
echo ""
echo "=== KCCL backend was actually active (must show 'HACCL all-reduce enabled') ==="
grep -h "HACCL all-reduce enabled" "$LOG_DIR"/*haccl_"${TS}".log 2>/dev/null | sort -u
echo ""
echo "=== nothing fell back to NCCL (this must be EMPTY) ==="
grep -h "exceeds the" "$LOG_DIR"/*haccl_"${TS}".log 2>/dev/null
echo ""
echo "=== CSVs ==="
ls -l "$CSV_DIR"/bench_vllm_*_"${TS}".csv 2>/dev/null | awk '{printf "  %8s  %s\n", $5, $9}'
echo ""
echo "Optional device-ordered sync variant (OFF by default):"
echo "      KCCL_GPU_DEVICE_SYNC=1 SKIP_E2E=1 bash scripts/bench_vllm_e2e.sh"
exit 0
