#!/usr/bin/env bash
# ==============================================================================
# bench_kccl_topo_inter_sweep.sh -- 3-level hierarchical AllReduce sweep (2 nodes x 4 GPUs)
# ==============================================================================
# Purpose
#   Sweeps allreduce_topo_inter from 1 KB to 128 MB over 8 ranks on 2 nodes
#   (NVLink -> cross-clique -> InfiniBand) and records latency, AlgoBW and
#   BusBW per size.  For the NCCL baseline on the same layout see
#   bench_nccl_baseline.sh (inter mode).
#
# Prerequisites
#   - KCCL built with the GPU and IB plugins; $BUILD/examples/allreduce_topo_inter
#   - Open MPI, a 2-node hostfile (4 slots per node), password-less ssh
#   - the build directory visible on both nodes (shared FS, or set KCCL_PEER
#     to rsync the binary and libraries to the second node before the run)
#
# Usage
#   bash bench_kccl_topo_inter_sweep.sh [BUILD_DIR]
#
# Configurable variables
#   KCCL_ROOT        repository root (default: parent of this script's directory)
#   BUILD            build directory (default: $KCCL_ROOT/build; argument 1 overrides)
#   KCCL_CSV_DIR     output directory (default: $KCCL_ROOT/results)
#   KCCL_HOSTFILE    hostfile (default: $KCCL_ROOT/hostfile)
#   KCCL_PEER        second node to rsync $BUILD to before the run (default: none)
#   KCCL_TCP_IF      interface or CIDR for --mca btl_tcp_if_include
#                    (default: unset, Open MPI chooses)
#   KCCL_IB_DEV      IB device name (default mlx5_0)
#   KCCL_ITERS / KCCL_WARMUP   iterations / warm-up per size (default 50 / 15)
#   KCCL_GAP         seconds between mpirun launches (default 4)
#   KCCL_HIER_PROXY  proxy-thread variant, 0/1 (default 0)
#   KCCL_HIER_PIPELINE_LEVELS / KCCL_HIER_PIPELINE / KCCL_HIER_PIPELINE_MIXED
#                    level-selective pipelining (default: unset = sequential)
#   KCCL_IB_QPS_PER_CONN / KCCL_IB_QP_STRIPE_MIN_KIB
#                    multi-QP striping per peer pair (default: plugin default)
#
# Output CSV
#   $KCCL_CSV_DIR/bench_kccl_topo_inter_N8[<tag>]_<ts>.csv
#   columns: size_bytes,size_label,nelem,avg_us,algo_gbps,bus_gbps,pass,mode,nranks
#
# Example
#   KCCL_HOSTFILE=hostfile bash scripts/bench_kccl_topo_inter_sweep.sh build
#   KCCL_PEER=node1 bash scripts/bench_kccl_topo_inter_sweep.sh build
# ==============================================================================
set -uo pipefail

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BUILD="${1:-${BUILD:-$KCCL_ROOT/build}}"
PEER="${KCCL_PEER:-}"
HOSTFILE="${KCCL_HOSTFILE:-$KCCL_ROOT/hostfile}"
ITERS="${KCCL_ITERS:-50}"
WARMUP="${KCCL_WARMUP:-15}"
IB_DEV="${KCCL_IB_DEV:-mlx5_0}"
TCP_IF="${KCCL_TCP_IF:-}"

BIN="$BUILD/examples/allreduce_topo_inter"
CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
TS="$(date +%Y%m%d_%H%M%S)"

# Level-selective pipelining (KCCL_HIER_PIPELINE_LEVELS).  Unset means the
# sequential schedule, and the file name stays untagged so the default glob
# still matches.
#
# When enabled, only the first two levels (NVLink, cross-clique) overlap in
# slices; the IB level covers the full range once per slice.  128 MB remains
# ERROR on this path: slicing scatters the IB window into K pieces, so the
# whole buffer must be registered as one MR, which does not fit into the
# 256 MiB BAR1 of an RTX A5000 (per-slice MRs are not implemented).
PFX_LEVELS="${KCCL_HIER_PIPELINE_LEVELS:-}"
PFX_SLICES="${KCCL_HIER_PIPELINE:-}"
PFX_MIXED="${KCCL_HIER_PIPELINE_MIXED:-}"
# Multi-QP experiment per peer pair (src/plugins/gpu_ib/kccl_plugin_gpu_ib.cu).
# Unset means the plugin default and the file name stays untagged.  Any
# explicit value is always tagged, so that an experimental sweep can never
# match the default-configuration glob and replace the default curve.
IB_QPS="${KCCL_IB_QPS_PER_CONN:-}"
IB_SM="${KCCL_IB_QP_STRIPE_MIN_KIB:-}"
TAG=""
[ -n "$PFX_LEVELS" ] && TAG="_pfx${PFX_LEVELS}"
[ -n "$PFX_SLICES" ] && TAG="${TAG}_slices${PFX_SLICES}"
if [ -n "$PFX_MIXED" ] && [ "$PFX_MIXED" != 0 ]; then
    TAG="${TAG}_mixed"
fi
[ -n "$IB_QPS" ] && TAG="${TAG}_qp${IB_QPS}"
[ -n "$IB_SM" ]  && TAG="${TAG}_sm${IB_SM}"
OUT="$CSV_DIR/bench_kccl_topo_inter_N8${TAG}_${TS}.csv"
MODE_TAG="kccl-topo-inter-N8${TAG}"

EXTRA_ENV=()
[ -n "$PFX_LEVELS" ] && EXTRA_ENV+=(-x KCCL_HIER_PIPELINE_LEVELS="$PFX_LEVELS")
[ -n "$PFX_SLICES" ] && EXTRA_ENV+=(-x KCCL_HIER_PIPELINE="$PFX_SLICES")
[ -n "$PFX_MIXED" ] && EXTRA_ENV+=(-x KCCL_HIER_PIPELINE_MIXED="$PFX_MIXED")
# Both nodes must receive the same values; a mismatch aborts channel setup
# with a QP-count disagreement.
[ -n "$IB_QPS" ] && EXTRA_ENV+=(-x KCCL_IB_QPS_PER_CONN="$IB_QPS")
[ -n "$IB_SM" ]  && EXTRA_ENV+=(-x KCCL_IB_QP_STRIPE_MIN_KIB="$IB_SM")

MCA_TCP=()
[ -n "$TCP_IF" ] && MCA_TCP=(--mca btl_tcp_if_include "$TCP_IF")

[ -x "$BIN" ] || { echo "[ERR] not found: $BIN" >&2; exit 1; }
[ -f "$HOSTFILE" ] || { echo "[ERR] hostfile not found: $HOSTFILE" >&2; exit 1; }
mkdir -p "$CSV_DIR"

# Lift the locked-memory limit for GPU memory registration (ibv_reg_mr).
ulimit -l unlimited 2>/dev/null || true

# ── Optional sync to the second node (node-local build directories) ─────────
if [ -n "$PEER" ]; then
    echo "[sync] $BUILD -> $PEER"
    ssh -o BatchMode=yes "$PEER" "mkdir -p $BUILD/examples" || {
        echo "[ERR] ssh to $PEER failed" >&2; exit 1; }
    rsync -az "$BIN" "$PEER:$BUILD/examples/" || { echo "[ERR] rsync bin" >&2; exit 1; }
    rsync -az "$BUILD"/libkccl*.so* "$PEER:$BUILD/" || { echo "[ERR] rsync libs" >&2; exit 1; }
    echo "[sync] done"
fi

NELEMS=(256 1024 4096 16384 65536 262144 1048576 4194304 16777216 33554432)
LABELS=(1KB 4KB 16KB 64KB 256KB 1MB 4MB 16MB 64MB 128MB)

echo "size_bytes,size_label,nelem,avg_us,algo_gbps,bus_gbps,pass,mode,nranks" > "$OUT"

echo ""
echo "════ KCCL 3-level hierarchical  inter-node  N=8  iters=$ITERS ════"
printf "%-8s  %12s  %12s  %12s  %s\n" size latency AlgoBW BusBW status
printf "%-8s  %12s  %12s  %12s  %s\n" ------ ------- ------ ----- ------

ERR=$(mktemp /tmp/kccl_topo_inter_XXXXXX.err); trap 'rm -f "$ERR"' EXIT

for i in "${!NELEMS[@]}"; do
    ne="${NELEMS[$i]}"; lbl="${LABELS[$i]}"; sz=$(( ne * 4 ))

    # Gap between consecutive mpirun launches.  Without it the previous
    # job's GPU/IB teardown overlaps the next job's start-up and the same
    # configuration measures up to 3x slower (128 MB: 4.7 vs 15.6 GB/s).
    out=""
    for try in 1 2; do
        sleep "${KCCL_GAP:-4}"
        out=$(timeout 300 mpirun -np 8 --hostfile "$HOSTFILE" \
                --map-by ppr:4:node --bind-to none \
                ${MCA_TCP[@]+"${MCA_TCP[@]}"} \
                -x LD_LIBRARY_PATH="$BUILD:${LD_LIBRARY_PATH:-}" \
                -x KCCL_IB_DEV="$IB_DEV" \
                -x KCCL_PLUGIN_PATH="$BUILD" \
                -x KCCL_HIER_PROXY="${KCCL_HIER_PROXY:-0}" \
                "${EXTRA_ENV[@]}" \
                "$BIN" "$ne" "$ITERS" "$WARMUP" 2>"$ERR") || out=""
        echo "$out" | grep -q BusBW && break
    done

    if ! echo "$out" | grep -q BusBW; then
        printf "%-8s  %12s  %12s  %12s  %s\n" "$lbl" - - - ERROR
        tail -4 "$ERR" | sed 's/^/           /'
        echo "$sz,$lbl,$ne,,,,ERROR,$MODE_TAG,8" >> "$OUT"
        continue
    fi

    us=$(  echo "$out" | sed -n 's/.*Avg latency *: *\([0-9.]*\).*/\1/p')
    algo=$(echo "$out" | sed -n 's/.*AlgoBW *: *\([0-9.]*\).*/\1/p')
    bus=$( echo "$out" | sed -n 's/.*BusBW *: *\([0-9.]*\).*/\1/p')
    if echo "$out" | grep -q '\[PASS\]'; then st=PASS; else st=FAIL; fi

    printf "%-8s  %12s  %12s  %12s  %s\n" "$lbl" "${us}us" "$algo" "$bus" "$st"
    echo "$sz,$lbl,$ne,$us,$algo,$bus,$st,$MODE_TAG,8" >> "$OUT"
done

echo ""
echo "CSV: $OUT"
