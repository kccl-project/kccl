#!/usr/bin/env bash
# ==============================================================================
# run_all.sh -- reproduce every measured figure and table of the CAL paper
# ==============================================================================
# Runs the measurement scripts in scripts/ with the settings that produced the
# published data, then draws the figures with reproduce/cal2026/plot/.
#
#   Table II  scripts/bench_primitive_overhead_avg.sh, bench_primitive_overhead_ib.sh
#   Fig. 5(a) scripts/bench_nccl_baseline.sh intra, bench_kccl_topo_sweep.sh (x3)
#   Fig. 5(b) scripts/bench_nccl_baseline.sh inter, bench_kccl_topo_inter_sweep.sh (x5)
#   Fig. 4    scripts/bench_fig4_bestof.sh  (intra: 5 configs x 3 reps,
#                                           inter: 4 configs x 7 reps)
#   Fig. 6(b) scripts/bench_vllm_e2e.sh (x3, REPS=9, BS 1..64),
#             scripts/bench_vllm_graphmode.sh (NCCL + CUDA graphs reference)
#   Fig. 6(a) scripts/run_fig6a_instances.sh (9 engine instances per backend)
#
# Run on the head node of a 2-node x 4-GPU cluster.  Total time is about
# 5-6 hours; Fig. 4(b) alone takes about 2 hours.
#
# Usage
#   bash reproduce/cal2026/run_all.sh                    # everything
#   STAGES="fig5 fig4" bash reproduce/cal2026/run_all.sh # a subset
#   STAGES=plot bash reproduce/cal2026/run_all.sh        # redraw only
#
# Stages: tab2 fig5 fig4 fig6 (plot always runs last)
#
# Configurable variables (see each script header for the full list)
#   KCCL_ROOT      repository root (default: derived from this script)
#   BUILD          build directory (default: $KCCL_ROOT/build), built with
#                  -DKCCL_BUILD_GPU_IB_PLUGIN=ON -DKCCL_BUILD_TESTS=ON
#   KCCL_CSV_DIR   measurement output (default: $KCCL_ROOT/results)
#   KCCL_HOSTFILE  Open MPI hostfile, 4 slots per node (default: $KCCL_ROOT/hostfile)
#   PEER / NODE2   hostname of the second node (default: node1)
#   OMPI5, UCX     Open MPI 5 / UCX prefixes for the Fig. 4 baselines
#   VENV, HF_HOME  vLLM virtualenv and model cache for Fig. 6
#   NCCL_TESTS_*   nccl-tests builds for the NCCL baselines
#   FIG_DIR        where the figures go (default: $KCCL_ROOT/reproduce/cal2026/figures)
#
# Repetition counts (defaults are the paper's; lower them only for a smoke test,
# and then point KCCL_CSV_DIR at a scratch directory -- the plotters take the
# newest files, so a shortened run would otherwise end up in the figures):
#   TAB2_RUNS (5)  FIG5A_RUNS (3)  FIG5B_RUNS (5)
#   FIG6_SWEEPS (3)  FIG6_REPS (9)  FIG6_BATCH_SIZES ("1 2 4 8 16 32 48 64")
#   Fig. 4 and Fig. 6(a) read REPS_INTRA / REPS_INTER / N_SIZES and
#   INSTANCES / REPS / GRID directly; see their script headers.
# ==============================================================================
set -uo pipefail

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export KCCL_ROOT
export BUILD="${BUILD:-$KCCL_ROOT/build}"
export SRC_DIR="${SRC_DIR:-$KCCL_ROOT}"
export KCCL_CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
export KCCL_LOG_DIR="${KCCL_LOG_DIR:-$KCCL_CSV_DIR/logs}"
export KCCL_HOSTFILE="${KCCL_HOSTFILE:-$KCCL_ROOT/hostfile}"
export PEER="${PEER:-${NODE2:-node1}}"
export NODE2="${NODE2:-$PEER}"
export VENV="${VENV:-$HOME/venv-vllm}"
export PATCH_DIR="${PATCH_DIR:-$KCCL_ROOT/integrations/vllm}"
export KCCL_PY="${KCCL_PY:-$KCCL_ROOT/bindings/python}"
FIG_DIR="${FIG_DIR:-$KCCL_ROOT/reproduce/cal2026/figures}"
STAGES="${STAGES:-tab2 fig5 fig4 fig6}"
TAB2_RUNS="${TAB2_RUNS:-5}"
FIG5A_RUNS="${FIG5A_RUNS:-3}"
FIG5B_RUNS="${FIG5B_RUNS:-5}"
FIG6_SWEEPS="${FIG6_SWEEPS:-3}"
FIG6_REPS="${FIG6_REPS:-9}"
FIG6_BATCH_SIZES="${FIG6_BATCH_SIZES:-1 2 4 8 16 32 48 64}"
PY="${PYTHON:-python3}"

S="$KCCL_ROOT/scripts"
P="$KCCL_ROOT/reproduce/cal2026/plot"
LOG="$KCCL_CSV_DIR/stage_logs"
mkdir -p "$KCCL_CSV_DIR" "$KCCL_LOG_DIR" "$LOG" "$FIG_DIR"
ulimit -l unlimited 2>/dev/null || true   # CPU plugin mlock, IB memory registration

stamp() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/progress.log"; }
run() {  # run <name> <command...>; one log per stage, never stops the campaign
    local name=$1; shift
    stamp "START $name"
    ( "$@" ) > "$LOG/$name.log" 2>&1
    stamp "END   $name rc=$?"
}
clean_shm() {  # stale /dev/shm segments from an aborted CPU run block the next one
    local shm_path
    for shm_path in /dev/shm/*; do
        case "${shm_path##*/}" in
            *[kK][cC][cC][lL]*) rm -f -- "$shm_path" ;;
        esac
    done
    ssh -o BatchMode=yes "$PEER" \
        'for shm_path in /dev/shm/*; do
            case "${shm_path##*/}" in
                *[kK][cC][cC][lL]*) rm -f -- "$shm_path" ;;
            esac
        done' 2>/dev/null
}
stop_ray() {  # a leftover worker holds GPU memory and fails the next engine
    "$VENV/bin/ray" stop --force >/dev/null 2>&1
    ssh -o BatchMode=yes "$NODE2" "$VENV/bin/ray stop --force" >/dev/null 2>&1
    sleep 5
}

stamp "=== start: STAGES=$STAGES  BUILD=$BUILD  CSV=$KCCL_CSV_DIR ==="

for st in $STAGES; do case "$st" in
tab2)   # Table II -- primitive dispatch overhead (5 runs each)
    # put vs memcpy compares one thread with one thread.
    KCCL_HOST_THREADS=1 run tab2_cpu bash "$S/bench_primitive_overhead_avg.sh" "$BUILD" "$TAB2_RUNS"
    # Table II's inter-node rows isolate the dispatch: the GPU synchronisation
    # each put() performs is excluded on both sides (KCCL_IB_PUT_SYNC=0).  The
    # second run records the production configuration for reference.
    KCCL_IB_PUT_SYNC=0 run tab2_ib bash "$S/bench_primitive_overhead_ib.sh" "$BUILD" "$TAB2_RUNS"
    KCCL_IB_PUT_SYNC=1 run tab2_ib_with_gpu_sync bash "$S/bench_primitive_overhead_ib.sh" "$BUILD" "$TAB2_RUNS"
    ;;
fig5)   # Fig. 5(a)(b) -- GPU plugin vs NCCL
    export KCCL_GAP=30
    run fig5_nccl bash "$S/bench_nccl_baseline.sh" all
    for i in $(seq 1 "$FIG5B_RUNS"); do clean_shm; run "fig5b_kccl_$i" bash "$S/bench_kccl_topo_inter_sweep.sh" "$BUILD"; done
    for i in $(seq 1 "$FIG5A_RUNS"); do clean_shm; run "fig5a_kccl_$i" bash "$S/bench_kccl_topo_sweep.sh" "$BUILD" 4; done
    clean_shm; unset KCCL_GAP
    ;;
fig4)   # Fig. 4(a)(b) -- CPU plugin vs best-of Open MPI
    clean_shm
    run fig4_bestof bash "$S/bench_fig4_bestof.sh"
    clean_shm
    ;;
fig6)   # Fig. 6(a)(b) -- vLLM end-to-end, Llama-2-7B, TP=4 / PP=2
    export BATCH_SIZES="$FIG6_BATCH_SIZES" BENCH_DETOKENIZE=0
    for i in $(seq 1 "$FIG6_SWEEPS"); do
        stop_ray; REPS="$FIG6_REPS" SKIP_MICRO=1 run "fig6_sweep_$i" bash "$S/bench_vllm_e2e.sh"
    done
    stop_ray; run fig6_graphmode  bash "$S/bench_vllm_graphmode.sh"
    stop_ray; run fig6a_instances bash "$S/run_fig6a_instances.sh"
    stop_ray
    unset BATCH_SIZES BENCH_DETOKENIZE
    ;;
plot) ;;
*) stamp "unknown stage: $st" ;;
esac; done

stamp "=== drawing figures into $FIG_DIR ==="
"$PY" "$P/gen_paper_figs.py" --csv-dir "$KCCL_CSV_DIR" --out-dir "$FIG_DIR" \
    > "$LOG/plot_fig4_fig5.log" 2>&1 || stamp "plot fig4/fig5 failed (see $LOG/plot_fig4_fig5.log)"
"$PY" "$P/fig_vllm.py" --csv-dir "$KCCL_CSV_DIR" --out-dir "$FIG_DIR" \
    > "$LOG/plot_fig6.log" 2>&1 || stamp "plot fig6 failed (see $LOG/plot_fig6.log)"
stamp "=== done ==="
