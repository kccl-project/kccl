#!/usr/bin/env bash
# ==============================================================================
# bench_primitive_overhead_avg.sh -- averaged primitive dispatch overhead (intra-node)
# ==============================================================================
# Purpose
#   Runs the bench_primitive_overhead binary N times, averages Direct (ns) and
#   KCCL (ns) per primitive, and recomputes Overhead (%) from the averaged
#   nanoseconds (averaging the percentages themselves would bias the result).
#   The result is one final CSV.
#
# Prerequisites
#   - KCCL built with tests: cmake .. -DKCCL_BUILD_TESTS=ON && make bench_primitive_overhead
#
# Usage
#   bash scripts/bench_primitive_overhead_avg.sh [BUILD_DIR] [N_RUNS] [ITERS_SMALL] [ITERS_PINGPONG] [CORE_A] [CORE_B]
#
# Configurable variables
#   KCCL_ROOT     repository root (default: parent of this script's directory)
#   BUILD         build directory (default: $KCCL_ROOT/build; argument 1 overrides)
#   KCCL_CSV_DIR  output directory (default: $KCCL_ROOT/results)
#
# Output
#   per-run raw rows : $KCCL_CSV_DIR/bench_primitive_overhead_runs/raw_YYYYMMDD_HHMMSS.csv
#   final average    : $KCCL_CSV_DIR/bench_primitive_overhead_avg_YYYYMMDD_HHMMSS.csv
#   final columns    : operation, direct_ns, haccl_ns, overhead_pct, n_runs
#
# Example
#   bash scripts/bench_primitive_overhead_avg.sh build 5
# ==============================================================================

set -e

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BUILD_DIR="${1:-${BUILD:-$KCCL_ROOT/build}}"
N_RUNS="${2:-5}"
ITERS_SMALL="${3:-500000}"
ITERS_PP="${4:-200000}"
CORE_A="${5:-0}"
CORE_B="${6:-1}"
BIN="$BUILD_DIR/tests/bench_primitive_overhead"
CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
RUNS_DIR="$CSV_DIR/bench_primitive_overhead_runs"
mkdir -p "$RUNS_DIR"

TS=$(date +%Y%m%d_%H%M%S)
RAW_ALL="$RUNS_DIR/raw_${TS}.csv"
OUTFILE="$CSV_DIR/bench_primitive_overhead_avg_${TS}.csv"

if [ ! -x "$BIN" ]; then
    echo "[ERROR] bench_primitive_overhead not found: $BIN"
    echo "        Build it first:"
    echo "        cd $BUILD_DIR && cmake .. -DKCCL_BUILD_TESTS=ON && make -j\$(nproc) bench_primitive_overhead"
    exit 1
fi

echo "BIN            : $BIN"
echo "N_RUNS         : $N_RUNS"
echo "ITERS_SMALL    : $ITERS_SMALL"
echo "ITERS_PINGPONG : $ITERS_PP"
echo "PINGPONG_CORES : $CORE_A, $CORE_B"
echo ""

echo "run,operation,direct_ns,haccl_ns,overhead_pct" > "$RAW_ALL"

for i in $(seq 1 "$N_RUNS"); do
    echo "── Run $i / $N_RUNS ──"
    OUTPUT=$("$BIN" "$ITERS_SMALL" "$ITERS_PP" "$CORE_A" "$CORE_B")
    while IFS=',' read -r op d h o; do
        [ -z "$op" ] && continue
        echo "  ${op}: direct=${d}ns  kccl=${h}ns  overhead=${o}%"
        echo "${i},${op},${d},${h},${o}" >> "$RAW_ALL"
    done < <(echo "$OUTPUT" | grep '^CSV: ' | sed 's/^CSV: //')
    echo ""
done

echo "Per-run raw rows: $RAW_ALL"
echo ""

awk -F',' '
NR==1 { next }
{
    op=$2; d=$3; h=$4;
    sum_d[op]+=d; sum_h[op]+=h; cnt[op]++;
    if (!(op in seen)) { seen[op]=1; order[++n]=op }
}
END {
    print "operation,direct_ns,haccl_ns,overhead_pct,n_runs"
    for (i=1;i<=n;i++) {
        op=order[i]
        avg_d = sum_d[op]/cnt[op]
        avg_h = sum_h[op]/cnt[op]
        ovh = (avg_h - avg_d) / avg_d * 100.0
        printf "%s,%.2f,%.2f,%.4f,%d\n", op, avg_d, avg_h, ovh, cnt[op]
    }
}
' "$RAW_ALL" > "$OUTFILE"

echo "=== Final average (N=${N_RUNS} runs) ==="
if command -v column >/dev/null 2>&1; then
    column -t -s',' "$OUTFILE"
else
    cat "$OUTFILE"
fi
echo ""
echo "Final average CSV: $OUTFILE"
echo ""
echo "Each row gives Direct (ns) / KCCL (ns) / Overhead (%) for one primitive."
