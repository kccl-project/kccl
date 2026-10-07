#!/usr/bin/env bash
# ==============================================================================
# bench_kccl_topo_sweep.sh -- topology-aware hierarchical AllReduce sweep (intra-node)
# ==============================================================================
# Purpose
#   Sweeps allreduce_topo_intra from 1 KB to 128 MB on a single node with
#   NRANKS GPUs and records latency, AlgoBW and BusBW per size.
#
# Prerequisites
#   - KCCL built with the GPU plugin; $BUILD/examples/allreduce_topo_intra present
#   - one node with NRANKS GPUs (NVLink cliques are detected at run time)
#
# Usage
#   bash bench_kccl_topo_sweep.sh [BUILD_DIR] [NRANKS]
#
# Configurable variables
#   KCCL_ROOT        repository root (default: parent of this script's directory)
#   BUILD            build directory (default: $KCCL_ROOT/build; argument 1 overrides)
#   KCCL_CSV_DIR     output directory (default: $KCCL_ROOT/results)
#   KCCL_ITERS / KCCL_WARMUP   iterations / warm-up per size (default 50 / 15)
#   KCCL_HIER_ALGO   large-message schedule: auto | ring | 2shot (default auto)
#
# The schedule goes into the file name (except auto, the default path) so that
# CSVs from different schedules cannot be pooled by the plotting scripts.
#
# Output CSV
#   $KCCL_CSV_DIR/bench_kccl_topo_N<r>[_<algo>]_<ts>.csv
#   columns: size_bytes,size_label,nelem,avg_us,algo_gbps,bus_gbps,pass,mode,nranks
#
# Example
#   bash scripts/bench_kccl_topo_sweep.sh build 4
#   KCCL_HIER_ALGO=ring bash scripts/bench_kccl_topo_sweep.sh build 4
# ==============================================================================
set -uo pipefail

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BUILD="${1:-${BUILD:-$KCCL_ROOT/build}}"
NR="${2:-4}"
ITERS="${KCCL_ITERS:-50}"
WARMUP="${KCCL_WARMUP:-15}"
ALGO="${KCCL_HIER_ALGO:-auto}"

BIN="$BUILD/examples/allreduce_topo_intra"
CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
TS="$(date +%Y%m%d_%H%M%S)"
TAG=""; [ "$ALGO" = auto ] || TAG="_${ALGO}"
OUT="$CSV_DIR/bench_kccl_topo_N${NR}${TAG}_${TS}.csv"
MODE="kccl-topo-N${NR}${TAG}"
export KCCL_HIER_ALGO="$ALGO"

[ -x "$BIN" ] || { echo "[ERR] not found: $BIN" >&2; exit 1; }
mkdir -p "$CSV_DIR"

NELEMS=(256 1024 4096 16384 65536 262144 1048576 4194304 16777216 33554432)
LABELS=(1KB 4KB 16KB 64KB 256KB 1MB 4MB 16MB 64MB 128MB)

echo "size_bytes,size_label,nelem,avg_us,algo_gbps,bus_gbps,pass,mode,nranks" > "$OUT"

echo ""
echo "════ KCCL topology-aware hierarchical  nranks=$NR  iters=$ITERS  algo=$ALGO ════"
printf "%-8s  %12s  %12s  %12s  %s\n" size latency AlgoBW BusBW status
printf "%-8s  %12s  %12s  %12s  %s\n" ------ ------- ------ ----- ------

ERR=$(mktemp /tmp/kccl_topo_XXXXXX.err); trap 'rm -f "$ERR"' EXIT

for i in "${!NELEMS[@]}"; do
    ne="${NELEMS[$i]}"; lbl="${LABELS[$i]}"; sz=$(( ne * 4 ))
    out=$(timeout 240 "$BIN" "$ne" "$ITERS" "$WARMUP" "$NR" 2>"$ERR") || out=""

    if [ -z "$out" ]; then
        printf "%-8s  %12s  %12s  %12s  %s\n" "$lbl" - - - ERROR
        tail -2 "$ERR" | sed 's/^/           /'
        echo "$sz,$lbl,$ne,,,,ERROR,$MODE,$NR" >> "$OUT"
        continue
    fi

    us=$(  echo "$out" | sed -n 's/.*Avg latency *: *\([0-9.]*\).*/\1/p')
    algo=$(echo "$out" | sed -n 's/.*AlgoBW *: *\([0-9.]*\).*/\1/p')
    bus=$( echo "$out" | sed -n 's/.*BusBW *: *\([0-9.]*\).*/\1/p')
    if echo "$out" | grep -q '\[PASS\]'; then st=PASS; else st=FAIL; fi

    printf "%-8s  %12s  %12s  %12s  %s\n" "$lbl" "${us}us" "$algo" "$bus" "$st"
    echo "$sz,$lbl,$ne,$us,$algo,$bus,$st,$MODE,$NR" >> "$OUT"
done

echo ""
echo "CSV: $OUT"
