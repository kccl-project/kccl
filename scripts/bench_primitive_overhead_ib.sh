#!/usr/bin/env bash
# ==============================================================================
# bench_primitive_overhead_ib.sh -- averaged primitive dispatch overhead (inter-node, IB)
# ==============================================================================
# Purpose
#   Inter-node counterpart of bench_primitive_overhead_avg.sh.  Runs
#   tests/bench_primitive_overhead_ib (MPI, 2 ranks on 2 nodes, one GPU each,
#   InfiniBand) N times, averages Direct (ns) and KCCL (ns) per primitive and
#   recomputes Overhead (%) from the averaged nanoseconds (averaging the
#   percentages themselves would bias the result).
#
# Prerequisites
#   - two nodes with ConnectX-class IB HCAs, libibverbs, nvidia-peermem
#     loaded, CUDA and Open MPI
#   - KCCL built with the IB plugin and tests:
#       cd BUILD_DIR && cmake .. -DKCCL_BUILD_GPU_IB_PLUGIN=ON -DKCCL_BUILD_TESTS=ON \
#           && make -j$(nproc) bench_primitive_overhead_ib
#   - a 2-node hostfile, password-less ssh
#
# Usage
#   bash scripts/bench_primitive_overhead_ib.sh [BUILD_DIR] [N_RUNS] [ITERS_PUT] [ITERS_PINGPONG]
#
# Configurable variables
#   KCCL_ROOT      repository root (default: parent of this script's directory)
#   BUILD          build directory with the IB plugin enabled
#                  (default: $KCCL_ROOT/build; argument 1 overrides)
#   KCCL_CSV_DIR   output directory (default: $KCCL_ROOT/results)
#   KCCL_HOSTFILE  mpirun hostfile, 2 nodes (default: $KCCL_ROOT/hostfile)
#   KCCL_IB_PUT_SYNC  1 (default): both sides synchronise the GPU before each
#                  put, as the plugin does in production.  0: both sides skip it,
#                  which isolates the dispatch cost; the paper's Table II
#                  inter-node rows are measured this way.
#   KCCL_IB_DEV    IB device name (default: mlx5_0)
#   KCCL_IB_PORT   IB port (default: 1)
#
# Output
#   per-run raw rows : $KCCL_CSV_DIR/bench_primitive_overhead_ib_runs/raw_YYYYMMDD_HHMMSS.csv
#   final average    : $KCCL_CSV_DIR/bench_primitive_overhead_ib_avg_YYYYMMDD_HHMMSS.csv
#   final columns    : operation, direct_ns, kccl_ns, overhead_pct, n_runs
#
# Example
#   KCCL_HOSTFILE=hostfile bash scripts/bench_primitive_overhead_ib.sh build 5
# ==============================================================================

set -euo pipefail

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
# The build directory must have been configured with -DKCCL_BUILD_GPU_IB_PLUGIN=ON;
# a build without the IB plugin does not contain this binary.
BUILD_DIR="${1:-${BUILD:-$KCCL_ROOT/build}}"
N_RUNS="${2:-5}"
ITERS_PUT="${3:-2000}"
ITERS_PP="${4:-20000}"

HOSTFILE="${KCCL_HOSTFILE:-$KCCL_ROOT/hostfile}"
IB_DEV="${KCCL_IB_DEV:-mlx5_0}"
IB_PORT="${KCCL_IB_PORT:-1}"

BIN="$BUILD_DIR/tests/bench_primitive_overhead_ib"
CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
RUNS_DIR="$CSV_DIR/bench_primitive_overhead_ib_runs"
mkdir -p "$RUNS_DIR"

# Lift the locked-memory limit so ibv_reg_mr on GPU memory (4 x 128 MB) succeeds.
ulimit -l unlimited 2>/dev/null || true

if [ ! -x "$BIN" ]; then
    echo "[ERROR] bench_primitive_overhead_ib not found: $BIN"
    echo "        Build it first:"
    echo "        cd $BUILD_DIR && cmake .. -DKCCL_BUILD_GPU_IB_PLUGIN=ON -DKCCL_BUILD_TESTS=ON \\"
    echo "            && make -j\$(nproc) bench_primitive_overhead_ib"
    exit 1
fi
if [ ! -f "$HOSTFILE" ]; then
    echo "[ERROR] hostfile not found: $HOSTFILE (2 nodes required, 1 rank per node)"
    exit 1
fi

TS=$(date +%Y%m%d_%H%M%S)
RAW_ALL="$RUNS_DIR/raw_${TS}.csv"
OUTFILE="$CSV_DIR/bench_primitive_overhead_ib_avg_${TS}.csv"

echo "BIN            : $BIN"
echo "HOSTFILE       : $HOSTFILE"
echo "IB             : $IB_DEV port $IB_PORT"
echo "N_RUNS         : $N_RUNS"
echo "ITERS_PUT      : $ITERS_PUT"
echo "ITERS_PINGPONG : $ITERS_PP"
echo ""

echo "run,operation,direct_ns,kccl_ns,overhead_pct" > "$RAW_ALL"

for i in $(seq 1 "$N_RUNS"); do
    echo "── Run $i / $N_RUNS ──"
    # mpirun flags:
    #   -x LD_LIBRARY_PATH=$BUILD_DIR  -> locate libkccl*.so / libkccl_plugin_gpu_ib.so
    #   -x OPAL_PREFIX                 -> Open MPI prefix on the remote node
    #   --mca btl_tcp_if_exclude       -> keep docker0/lo out of the TCP BTL
    #   -x CUDA_VISIBLE_DEVICES=0      -> GPU 0 on each node (the binary calls cudaSetDevice(0))
    OUTPUT=$(mpirun -np 2 \
                --hostfile "$HOSTFILE" \
                --map-by node \
                --bind-to none \
                --mca btl_tcp_if_exclude docker0,lo \
                -x CUDA_VISIBLE_DEVICES=0                 -x KCCL_IB_PUT_SYNC="${KCCL_IB_PUT_SYNC:-1}" \
                -x LD_LIBRARY_PATH="$BUILD_DIR:${LD_LIBRARY_PATH:-}" \
                -x OPAL_PREFIX="$(dirname "$(which mpirun)")/.." \
                "$BIN" "$ITERS_PUT" "$ITERS_PP" "$IB_DEV" "$IB_PORT")
    echo "$OUTPUT" | grep -v '^CSV: ' || true
    while IFS=',' read -r op dcol kcol ocol; do
        [ -z "$op" ] && continue
        echo "  ${op}: direct=${dcol}ns  kccl=${kcol}ns  overhead=${ocol}%"
        echo "${i},${op},${dcol},${kcol},${ocol}" >> "$RAW_ALL"
    done < <(echo "$OUTPUT" | grep '^CSV: ' | sed 's/^CSV: //')
    echo ""
done

echo "Per-run raw rows: $RAW_ALL"
echo ""

awk -F',' '
NR==1 { next }
{
    op=$2; d=$3; k=$4;
    sum_d[op]+=d; sum_k[op]+=k; cnt[op]++;
    if (!(op in seen)) { seen[op]=1; order[++n]=op }
}
END {
    print "operation,direct_ns,kccl_ns,overhead_pct,n_runs"
    for (i=1;i<=n;i++) {
        op=order[i]
        avg_d = sum_d[op]/cnt[op]
        avg_k = sum_k[op]/cnt[op]
        ovh = (avg_k - avg_d) / avg_d * 100.0
        printf "%s,%.2f,%.2f,%.4f,%d\n", op, avg_d, avg_k, ovh, cnt[op]
    }
}
' "$RAW_ALL" > "$OUTFILE"

echo "=== Final average (N=${N_RUNS} runs, inter-node) ==="
if command -v column >/dev/null 2>&1; then
    column -t -s',' "$OUTFILE"
else
    cat "$OUTFILE"
fi
echo ""
echo "Final average CSV: $OUTFILE"
echo ""
echo "Combine with bench_primitive_overhead_avg.sh output for the intra/inter comparison."
