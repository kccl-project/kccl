#!/usr/bin/env bash
# ==============================================================================
# bench_primitive_overhead.sh -- KCCL primitive dispatch overhead (intra-node, CPU)
# ==============================================================================
# Purpose
#   Measures the cost of calling a primitive through the kccl_plugin_ops_t
#   function-pointer table (CPU reference plugin) against the equivalent
#   direct call (memcpy / atomic).  No GPU is required; runs on one node.
#   Each reported value is the median of 5 trials taken inside the binary.
#
# Prerequisites
#   - KCCL built with tests: cmake .. -DKCCL_BUILD_TESTS=ON && make bench_primitive_overhead
#
# Usage
#   bash scripts/bench_primitive_overhead.sh [BUILD_DIR] [ITERS_SMALL] [ITERS_PINGPONG] [CORE_A] [CORE_B]
#
#   CORE_A / CORE_B: cores the two ping-pong threads are pinned to (default 0,1).
#   Check with `lscpu -e` that they are distinct physical cores; if 0 and 1
#   are SMT siblings of the same core the RTT result is distorted.
#
# Configurable variables
#   KCCL_ROOT     repository root (default: parent of this script's directory)
#   BUILD         build directory (default: $KCCL_ROOT/build; argument 1 overrides)
#   KCCL_CSV_DIR  output directory (default: $KCCL_ROOT/results)
#
# Output CSV
#   $KCCL_CSV_DIR/bench_primitive_overhead_YYYYMMDD_HHMMSS.csv
#   columns: operation, direct_ns, haccl_ns, overhead_pct
#
# Example
#   bash scripts/bench_primitive_overhead.sh build 500000 200000 0 2
# ==============================================================================

set -e

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BUILD_DIR="${1:-${BUILD:-$KCCL_ROOT/build}}"
ITERS_SMALL="${2:-500000}"
ITERS_PP="${3:-200000}"
CORE_A="${4:-0}"
CORE_B="${5:-1}"
BIN="$BUILD_DIR/tests/bench_primitive_overhead"
CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
mkdir -p "$CSV_DIR"
OUTFILE="$CSV_DIR/bench_primitive_overhead_$(date +%Y%m%d_%H%M%S).csv"

if [ ! -x "$BIN" ]; then
    echo "[ERROR] bench_primitive_overhead not found: $BIN"
    echo "        Build it first:"
    echo "        cd $BUILD_DIR && cmake .. -DKCCL_BUILD_TESTS=ON && make -j\$(nproc) bench_primitive_overhead"
    exit 1
fi

echo "BIN            : $BIN"
echo "ITERS_SMALL    : $ITERS_SMALL"
echo "ITERS_PINGPONG : $ITERS_PP"
echo "PINGPONG_CORES : $CORE_A, $CORE_B"
echo "OUT            : $OUTFILE"
echo ""

OUTPUT=$("$BIN" "$ITERS_SMALL" "$ITERS_PP" "$CORE_A" "$CORE_B")
echo "$OUTPUT"

echo "operation,direct_ns,haccl_ns,overhead_pct" > "$OUTFILE"
echo "$OUTPUT" | grep '^CSV: ' | sed 's/^CSV: //' >> "$OUTFILE"

echo ""
echo "CSV written: $OUTFILE"
echo ""
echo "Each row gives Direct (ns) / KCCL (ns) / Overhead (%) for one primitive."
