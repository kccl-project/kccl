#!/usr/bin/env bash
# ==============================================================================
# bench_nccl_baseline.sh -- NCCL AllReduce baseline (nccl-tests all_reduce_perf)
# ==============================================================================
# Purpose
#   Produces the NCCL reference curves that the KCCL hierarchical sweeps are
#   compared against, in the same CSV layout:
#
#     intra : 1 node  x 4 GPU            (baseline for bench_kccl_topo_sweep.sh)
#     inter : 2 nodes x 4 GPU = 8 ranks  (baseline for bench_kccl_topo_inter_sweep.sh)
#
#   Two NCCL versions are measured, 2.21.5 and 2.30.7, so that the choice of
#   baseline version is backed by data.
#
# Prerequisites
#   - nccl-tests built once per NCCL version (all_reduce_perf), and the
#     matching libnccl.so for each.  For 2.21.5 the preferred build links a
#     from-source NCCL 2.21.5 that is identical on both nodes; a build linked
#     against the distribution-packaged libnccl is used as a fallback (it may
#     differ between nodes, in which case the inter-node run fails with a
#     version mismatch rather than silently measuring another version).
#   - Open MPI, a 2-node hostfile (slots=4), password-less ssh for inter mode
#
# Usage
#   bash bench_nccl_baseline.sh [intra|inter|all]
#
# Configurable variables
#   KCCL_ROOT          repository root (default: parent of this script's directory)
#   KCCL_CSV_DIR       output directory (default: $KCCL_ROOT/results)
#   KCCL_HOSTFILE      hostfile (default: $KCCL_ROOT/hostfile)
#   KCCL_TCP_IF        interface or CIDR for --mca btl_tcp_if_include
#                      (default: unset, Open MPI chooses)
#   NCCL_IB_HCA        IB HCA passed to NCCL in inter mode (default mlx5_0)
#   NCCL_TESTS_230     all_reduce_perf linked against NCCL 2.30.7
#                      (default $HOME/nccl-tests-2.19.6/build/all_reduce_perf)
#   NCCL230_LIB        NCCL 2.30.7 library directory (default $HOME/nccl-2.30.7/build/lib)
#   NCCL_TESTS_221_SRC all_reduce_perf linked against from-source NCCL 2.21.5
#                      (default $HOME/nccl-tests-221src/build/all_reduce_perf)
#   NCCL221_LIB        from-source NCCL 2.21.5 library directory
#                      (default $HOME/nccl-2.21.5/build/lib)
#   NCCL_TESTS_221     fallback all_reduce_perf linked against the packaged NCCL
#                      (default $HOME/nccl-tests-2.21.5/build/all_reduce_perf)
#   KCCL_ITERS / KCCL_WARMUP   iterations / warm-up per size (default 100 / 20)
#
# Output CSV
#   $KCCL_CSV_DIR/bench_nccl_baseline_{intra,inter}_{221,230}_<ts>.csv
#   columns: size_bytes,size_label,nelem,avg_us,algo_gbps,bus_gbps,pass,mode,nranks
#
# Example
#   bash scripts/bench_nccl_baseline.sh intra
#   KCCL_HOSTFILE=hostfile bash scripts/bench_nccl_baseline.sh all
# ==============================================================================
set -uo pipefail

MODE="${1:-all}"

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"

NCCL230_LIB="${NCCL230_LIB:-$HOME/nccl-2.30.7/build/lib}"
TESTS_230="${NCCL_TESTS_230:-$HOME/nccl-tests-2.19.6/build/all_reduce_perf}"

# NCCL 2.21.5 comes in two flavours:
#
#   NCCL_TESTS_221      linked against the distribution-packaged libnccl.
#                       If the packaged version differs between the nodes,
#                       the inter-node run does not start at all.
#   NCCL_TESTS_221_SRC  linked against a from-source 2.21.5 built on both
#                       nodes; intra and inter then run the same version.
#
# The from-source build is preferred when present, so that intra and inter
# share one baseline and the two ratios can be quoted side by side.
# Otherwise the packaged build is used and inter is left to fail rather than
# silently measuring a different version.
TESTS_221_SRC="${NCCL_TESTS_221_SRC:-$HOME/nccl-tests-221src/build/all_reduce_perf}"
if [ -x "$TESTS_221_SRC" ]; then
    TESTS_221="$TESTS_221_SRC"
    NCCL221_LIB="${NCCL221_LIB:-$HOME/nccl-2.21.5/build/lib}"
else
    TESTS_221="${NCCL_TESTS_221:-$HOME/nccl-tests-2.21.5/build/all_reduce_perf}"
    NCCL221_LIB=""
fi

CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
HOSTFILE="${KCCL_HOSTFILE:-$KCCL_ROOT/hostfile}"
TCP_IF="${KCCL_TCP_IF:-}"
TS="$(date +%Y%m%d_%H%M%S)"
ITERS="${KCCL_ITERS:-100}"
WARMUP="${KCCL_WARMUP:-20}"

mkdir -p "$CSV_DIR"

GRN='\033[0;32m'; YEL='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
ok()   { echo -e "${GRN}[OK]${NC}   $*"; }
warn() { echo -e "${YEL}[!!]${NC}   $*"; }
step() { echo ""; echo "════ $* ════"; }

for b in "$TESTS_230" "$TESTS_221"; do
    [ -x "$b" ] || { echo "[ERR] not found: $b -- build nccl-tests against the matching NCCL first" >&2; exit 1; }
done

# ──────────────────────────────────────────────────────────────────────────────
# nccl-tests output -> CSV
#
# One all_reduce_perf result line (5 out-of-place + 4 in-place columns):
#   size  count  type  redop  root   time algbw busbw #wrong   time algbw busbw #wrong
#    $1    $2     $3    $4     $5     $6    $7    $8    $9     $10   $11   $12   $13
# The in-place columns ($10..$12) are used: the KCCL benchmarks are in-place
# as well, so the conditions match.
# ──────────────────────────────────────────────────────────────────────────────
parse_to_csv() {
    local outfile="$1" mode_tag="$2" nranks="$3"
    awk -v mode="$mode_tag" -v nr="$nranks" '
        /^[[:space:]]*[0-9]+[[:space:]]/ {
            sz=$1; cnt=$2; us=$10; algo=$11; bus=$12; wrong=$13;
            if (sz >= 1048576) lbl = sprintf("%dMB", sz/1048576);
            else                lbl = sprintf("%dKB", sz/1024);
            pass = (wrong == "0" || wrong == 0) ? "PASS" : "FAIL";
            printf "%s,%s,%s,%s,%s,%s,%s,%s,%s\n",
                   sz, lbl, cnt, us, algo, bus, pass, mode, nr;
        }' >> "$outfile"
}

write_header() {
    echo "size_bytes,size_label,nelem,avg_us,algo_gbps,bus_gbps,pass,mode,nranks" > "$1"
}

# ══════════════════════════════════════════════════════════════════════════════
# intra-node: 1 node x 4 GPU
# ══════════════════════════════════════════════════════════════════════════════
run_intra() {
    local ver="$1" bin="$2" libpath="$3"
    local out="$CSV_DIR/bench_nccl_baseline_intra_${ver}_${TS}.csv"
    write_header "$out"

    step "intra-node  NCCL $ver  (1 node × 4 GPU)"

    local raw="/tmp/nccl_intra_${ver}_$$.txt"
    # -g 4 : one process drives GPUs 0-3
    # -e 128M with -f 2 gives a dense sweep that covers all 10 plotted sizes
    if [ -n "$libpath" ]; then
        env LD_LIBRARY_PATH="$libpath:${LD_LIBRARY_PATH:-}" \
            "$bin" -b 1K -e 128M -f 2 -g 4 -n "$ITERS" -w "$WARMUP" > "$raw" 2>&1
    else
        "$bin" -b 1K -e 128M -f 2 -g 4 -n "$ITERS" -w "$WARMUP" > "$raw" 2>&1
    fi

    grep -E "NCCL version" "$raw" | head -1
    parse_to_csv "$out" "nccl${ver}-intra-N4" 4 < "$raw"
    grep -E "^[[:space:]]*[0-9]+[[:space:]]" "$raw" \
        | awk '{printf "  %-12s  %8s us  %8s GB/s\n", $1, $10, $12}'
    rm -f "$raw"
    ok "CSV: $out"
}

# ══════════════════════════════════════════════════════════════════════════════
# inter-node: 2 nodes x 4 GPU = 8 ranks
# ══════════════════════════════════════════════════════════════════════════════
run_inter() {
    local ver="$1" bin="$2" libpath="$3"
    local out="$CSV_DIR/bench_nccl_baseline_inter_${ver}_${TS}.csv"
    write_header "$out"

    step "inter-node  NCCL $ver  (2 nodes × 4 GPU = 8 rank)"

    [ -f "$HOSTFILE" ] || { warn "hostfile not found: $HOSTFILE"; return 1; }

    local raw="/tmp/nccl_inter_${ver}_$$.txt"
    local -a envs=(
        -x NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_0}"
        -x NCCL_IB_DISABLE=0
        -x NCCL_DEBUG=VERSION
    )
    [ -n "$libpath" ] && envs+=(-x LD_LIBRARY_PATH="$libpath:${LD_LIBRARY_PATH:-}")
    local -a mca_tcp=()
    [ -n "$TCP_IF" ] && mca_tcp=(--mca btl_tcp_if_include "$TCP_IF")

    # -g 1 : one GPU per process, 8 processes in total (4 per node)
    # --map-by ppr:4:node : force 4 processes per node (matches hostfile slots=4)
    mpirun -np 8 --hostfile "$HOSTFILE" \
           --map-by ppr:4:node --bind-to none \
           ${mca_tcp[@]+"${mca_tcp[@]}"} \
           "${envs[@]}" \
           "$bin" -b 1K -e 128M -f 2 -g 1 -n "$ITERS" -w "$WARMUP" > "$raw" 2>&1

    if ! grep -qE "^[[:space:]]*[0-9]+[[:space:]]" "$raw"; then
        warn "inter-node run failed -- last 20 lines:"
        tail -20 "$raw"
        rm -f "$raw"
        return 1
    fi

    grep -E "NCCL version" "$raw" | head -1
    parse_to_csv "$out" "nccl${ver}-inter-N8" 8 < "$raw"
    grep -E "^[[:space:]]*[0-9]+[[:space:]]" "$raw" \
        | awk '{printf "  %-12s  %8s us  %8s GB/s\n", $1, $10, $12}'
    rm -f "$raw"
    ok "CSV: $out"
}

# ══════════════════════════════════════════════════════════════════════════════
case "$MODE" in
    intra) run_intra 230 "$TESTS_230" "$NCCL230_LIB"
           run_intra 221 "$TESTS_221" "$NCCL221_LIB" ;;
    inter) run_inter 230 "$TESTS_230" "$NCCL230_LIB"
           run_inter 221 "$TESTS_221" "$NCCL221_LIB" ;;
    all)   run_intra 230 "$TESTS_230" "$NCCL230_LIB"
           run_intra 221 "$TESTS_221" "$NCCL221_LIB"
           run_inter 230 "$TESTS_230" "$NCCL230_LIB"
           run_inter 221 "$TESTS_221" "$NCCL221_LIB" ;;
    *)     echo "usage: $0 [intra|inter|all]" >&2; exit 1 ;;
esac

step "done -- CSV files"
ls -1t "$CSV_DIR"/bench_nccl_baseline_*_"$TS".csv 2>/dev/null | sed 's/^/  /'
