#!/usr/bin/env bash
# ==============================================================================
# bench_fig4_bestof.sh -- CPU plugin vs best-of Open MPI, all baseline configurations
# ==============================================================================
# Purpose
#   Produces the data for Fig. 4(a) and 4(b) of the CAL paper.
#
#   1. Runs every combination in the configuration tables below REPS times
#      and writes one long-format CSV per panel (the raw record, with a
#      config column):
#        $KCCL_CSV_DIR/fig4{a,b}_merged_<ts>.csv
#   2. Calls fig4_bestof.py, which selects the baseline configuration per
#      message size and writes the panel inputs that gen_paper_figs.py reads:
#        $KCCL_CSV_DIR/bench_cpu_shm_intra_N4_<ts>_r<n>.csv          (REPS_INTRA files)
#        $KCCL_CSV_DIR/bench_cpu_shm_inter_bestof_N8_<ts>_r<n>.csv   (REPS_INTER files)
#
#   Why several configurations: which single-copy mechanism is fastest flips
#   with message size.  Any single fixed configuration pairs HACCL with a weak
#   baseline somewhere on the curve, so the baseline at each size is the
#   configuration that gave Open MPI its best result there.  The deprecated
#   openib BTL is included as well, so the comparison cannot be dismissed as
#   beating an unused transport.
#
#     intra (Fig. 4(a)) : single node, 4 ranks, 5 configurations
#     inter (Fig. 4(b)) : 2 nodes x 4 ranks, 4 configurations
#
# Prerequisites
#   - KCCL built; $BUILD/examples/allreduce_cpu_shm present (linked against the
#     system Open MPI 4.x, whose mpirun is OMPI4_MPIRUN)
#   - Open MPI 5 built from source under $OMPI5 with UCX under $UCX, and the
#     xpmem kernel module loaded (/dev/xpmem) on every node.  The Open MPI 5
#     variant of the benchmark ($BUILD/examples/allreduce_cpu_shm_ompi5) is not
#     a CMake target; it is compiled here with $OMPI5/bin/mpicc when missing or
#     older than its source.
#   - inter mode: a 2-node hostfile, password-less ssh to PEER, and the same
#     $BUILD and $OMPI5 paths on both nodes (the binaries and libkccl are
#     rsynced to PEER before the run)
#
# Usage
#   bash scripts/bench_fig4_bestof.sh              # Fig. 4(a) and 4(b)
#   bash scripts/bench_fig4_bestof.sh intra        # Fig. 4(a) only
#   bash scripts/bench_fig4_bestof.sh inter        # Fig. 4(b) only
#
# Configurable variables
#   KCCL_ROOT      repository root (default: parent of this script's directory)
#   BUILD          build directory (default: $KCCL_ROOT/build)
#   SRC_DIR        KCCL source tree for the Open MPI 5 build (default: $KCCL_ROOT)
#   KCCL_CSV_DIR   output directory (default: $KCCL_ROOT/results; CSV_DIR is
#                  accepted as a fallback)
#   KCCL_HOSTFILE  inter-mode hostfile (default: $KCCL_ROOT/hostfile)
#   PEER           second node, for ssh/rsync (default: KCCL_PEER, else node1)
#   OMPI5          Open MPI 5 install prefix (default: /opt/ompi)
#   UCX            UCX install prefix (default: /opt/ucx)
#   OMPI4_MPIRUN   mpirun of the system Open MPI 4.x (default: /usr/bin/mpirun)
#   REPS_INTRA     repetitions for Fig. 4(a) (default 3; must equal FIG4A_RUNS
#                  in gen_paper_figs.py)
#   REPS_INTER     repetitions for Fig. 4(b) (default 7; must equal FIG4B_RUNS)
#   ITERS_INTRA / WARMUP_INTRA   iterations / warm-up per run (default 30 / 10)
#   ITERS_INTER / WARMUP_INTER   iterations / warm-up per run (default 20 / 8)
#   KCCL_CPU_SLICE inter-node path of the CPU plugin (default 2 = binary default)
#   KCCL_GAP / KCCL_TIMEOUT      seconds between mpirun launches / per-run timeout
#                                (default 3 / 240)
#   N_SIZES        smoke test: run only the first N sizes (do not use for panels)
#
# Output CSV
#   merged : config,size_label,size_bytes,nelem,rep,kccl_us,mpi_us,
#            kccl_gbps,mpi_gbps,status
#   panel  : size_bytes,size_label,nelem,kccl_avg_us,mpi_avg_us,
#            kccl_bus_gbps,mpi_bus_gbps,pass,mode
#
# Runtime: intra about 20 min, inter about 2 h (4 configurations x 7 reps x 10 sizes)
#
# Example
#   KCCL_HOSTFILE=$PWD/hostfile PEER=node1 bash scripts/bench_fig4_bestof.sh
# ==============================================================================
set -uo pipefail

MODE="${1:-all}"
case "$MODE" in intra|inter|all) ;; *) echo "usage: bash $0 {intra|inter|all}" >&2; exit 2;; esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KCCL_ROOT="${KCCL_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BUILD="${BUILD:-$KCCL_ROOT/build}"
SRC_DIR="${SRC_DIR:-$KCCL_ROOT}"
PEER="${PEER:-${KCCL_PEER:-node1}}"
HOSTFILE="${KCCL_HOSTFILE:-$KCCL_ROOT/hostfile}"
OMPI5="${OMPI5:-/opt/ompi}"
UCX="${UCX:-/opt/ucx}"
OMPI4_MPIRUN="${OMPI4_MPIRUN:-/usr/bin/mpirun}"
CSV_DIR="${KCCL_CSV_DIR:-${CSV_DIR:-$KCCL_ROOT/results}}"

REPS_INTRA="${REPS_INTRA:-3}"
REPS_INTER="${REPS_INTER:-7}"
ITERS_INTRA="${ITERS_INTRA:-30}";  WARMUP_INTRA="${WARMUP_INTRA:-10}"
ITERS_INTER="${ITERS_INTER:-20}";  WARMUP_INTER="${WARMUP_INTER:-8}"

TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$CSV_DIR"

NELEMS=(256 1024 4096 16384 65536 262144 1048576 4194304 16777216 33554432)
LABELS=(1KB 4KB 16KB 64KB 256KB 1MB 4MB 16MB 64MB 128MB)

# Smoke test.  N_SIZES=3 runs only 1KB/4KB/16KB, to check within minutes that
# the configuration tables and the parsing work.  Never use it for panels, and
# point KCCL_CSV_DIR at a scratch directory as well: otherwise gen_paper_figs.py
# picks this short run up as the newest sweep and silently corrupts the panel.
if [ -n "${N_SIZES:-}" ]; then
    NELEMS=("${NELEMS[@]:0:$N_SIZES}")
    LABELS=("${LABELS[@]:0:$N_SIZES}")
    echo "[warn] N_SIZES=$N_SIZES -- smoke mode, do not use as panel input."
fi

# ── Configuration tables ────────────────────────────────────────────────────
# Format:  label | ompi4|ompi5 | UCX_TLS (empty = unset) | MCA arguments
#
# The labels are part of the merged CSV and are kept stable so that merged
# files from different campaigns can be compared side by side.
#
# What distinguishes ompi4-vader-nocopy is `--mca btl ^openib`.  A positive
# list (`--mca btl vader,self`) does not remove the interference: the openib
# component is then not selected, but it is still opened, and opening it is
# what degrades a 4-rank intra-node run.  Measured at 1 MB, N=4: KCCL 14.5 GB/s
# with `--mca btl vader,self`, 34.9 GB/s with `^openib`.
# `--mca btl_base_exclude openib` does not help either (14.1).
CFG_INTRA=(
    'ompi4-openib(paper)|ompi4||--mca btl openib,vader,self --mca btl_openib_allow_ib 1'
    'ompi4-vader-nocopy|ompi4||--mca btl ^openib'
    'ompi5-sm-nosmsc|ompi5||--mca pml ob1 --mca btl sm,self --mca smsc ^cma,xpmem,knem'
    'ompi5-sm-smsc-cma|ompi5||--mca pml ob1 --mca btl sm,self --mca smsc cma'
    'ompi5-sm-smsc-xpmem|ompi5||--mca pml ob1 --mca btl sm,self --mca smsc xpmem'
)
# Removing UD from UCX_TLS makes coll/han segfault (SIGSEGV in
# MPI_Comm_split_type -> mca_coll_han_comm_create).  Keep ud_mlx5 in the list.
CFG_INTER=(
    'ompi4-openib(paper)|ompi4||--mca btl openib,vader,self --mca btl_openib_allow_ib 1'
    'ompi5-ucx-default|ompi5||--mca pml ucx'
    'ompi5-ucx-rcmlx5|ompi5|self,sm,rc_mlx5,ud_mlx5|--mca pml ucx'
    'ompi5-ucx-xpmem|ompi5||--mca pml ucx --mca smsc xpmem'
)

ulimit -l unlimited 2>/dev/null || true

# ── Preflight ───────────────────────────────────────────────────────────────
preflight() {
    local mode="$1" fail=0
    [ -x "$BUILD/examples/allreduce_cpu_shm" ] || {
        echo "[ERR] not found: $BUILD/examples/allreduce_cpu_shm" >&2; fail=1; }
    [ -x "$OMPI4_MPIRUN" ] || {
        echo "[ERR] not found: $OMPI4_MPIRUN (Open MPI 4.x mpirun)" >&2; fail=1; }
    # The Open MPI 5 variant is not a CMake target: it is compiled with the
    # OMPI5 wrapper and disappears whenever build/ is recreated.  Build it here
    # when it is missing, and rebuild it when the source is newer.
    if [ ! -x "$BUILD/examples/allreduce_cpu_shm_ompi5" ] ||
       [ "$SRC_DIR/examples/allreduce_cpu_shm.c" -nt "$BUILD/examples/allreduce_cpu_shm_ompi5" ]; then
        if [ -x "$OMPI5/bin/mpicc" ]; then
            echo "[build] allreduce_cpu_shm_ompi5 ($OMPI5/bin/mpicc)"
            "$OMPI5/bin/mpicc" -O2 -I"$SRC_DIR/include" \
                "$SRC_DIR/examples/allreduce_cpu_shm.c" \
                -o "$BUILD/examples/allreduce_cpu_shm_ompi5" \
                -L"$BUILD" -lkccl -lrt -lpthread -lm || {
                    echo "[ERR] failed to compile allreduce_cpu_shm_ompi5" >&2; fail=1; }
        else
            echo "[ERR] not found: $BUILD/examples/allreduce_cpu_shm_ompi5" >&2
            echo "      and $OMPI5/bin/mpicc is missing, so it cannot be built" >&2; fail=1
        fi
    fi
    [ -x "$OMPI5/bin/mpirun" ] || {
        echo "[ERR] not found: $OMPI5/bin/mpirun (Open MPI 5 source build)" >&2; fail=1; }
    # Half of the configurations depend on xpmem.  Without the device they
    # silently fall back to cma, and three differently named configurations
    # end up measuring the same thing.
    [ -c /dev/xpmem ] || {
        echo "[ERR] /dev/xpmem missing -- the xpmem configurations would silently fall back to cma" >&2
        echo "      sudo dkms remove xpmem/2.7.4 -k \$(uname -r)" >&2
        echo "      sudo dkms install xpmem/2.7.4 -k \$(uname -r)   # check for 'Building module(s)'" >&2
        echo "      sudo modprobe xpmem" >&2; fail=1; }

    if [ "$mode" = inter ]; then
        [ -f "$HOSTFILE" ] || { echo "[ERR] hostfile not found: $HOSTFILE" >&2; fail=1; }
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$PEER" true 2>/dev/null || {
            echo "[ERR] ssh to $PEER failed" >&2; fail=1; }
        ssh -o BatchMode=yes "$PEER" "[ -c /dev/xpmem ]" 2>/dev/null || {
            echo "[ERR] /dev/xpmem missing on $PEER (same fix as above)" >&2; fail=1; }
        ssh -o BatchMode=yes "$PEER" "[ -x $OMPI5/bin/mpirun ]" 2>/dev/null || {
            echo "[ERR] $OMPI5/bin/mpirun missing on $PEER" >&2; fail=1; }
        # Node-local file systems: push the binaries and libraries to the peer.
        echo "[sync] binaries and libraries -> $PEER"
        ssh -o BatchMode=yes "$PEER" "mkdir -p $BUILD/examples" || fail=1
        rsync -az "$BUILD/examples/allreduce_cpu_shm" \
                  "$BUILD/examples/allreduce_cpu_shm_ompi5" \
                  "$PEER:$BUILD/examples/" || fail=1
        rsync -az "$BUILD"/libkccl*.so* "$PEER:$BUILD/" || fail=1
    fi
    return $fail
}

cleanup_shm() {
    rm -f /dev/shm/kccl_cpu_* 2>/dev/null || true
    if [ "${1:-intra}" = inter ]; then
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$PEER" \
            'rm -f /dev/shm/kccl_cpu_*' 2>/dev/null || true
    fi
}

# run_cfg <cfg-line> <np> <mode> <nelem> <iters> <warmup>  -> "kccl_us mpi_us kccl_bw mpi_bw status"
run_cfg() {
    local line="$1" np="$2" mode="$3" ne="$4" iters="$5" warmup="$6"
    local label mpiver tls mca_str
    IFS='|' read -r label mpiver tls mca_str <<< "$line"
    read -r -a mca <<< "$mca_str"

    local bin mpirun ld pfx=()
    if [ "$mpiver" = ompi5 ]; then
        bin="$BUILD/examples/allreduce_cpu_shm_ompi5"
        mpirun="$OMPI5/bin/mpirun"
        ld="$BUILD:$OMPI5/lib:$UCX/lib"
        # Lets the remote node find prted; without it every inter run fails.
        pfx=(--prefix "$OMPI5")
    else
        bin="$BUILD/examples/allreduce_cpu_shm"
        mpirun="$OMPI4_MPIRUN"
        ld="$BUILD"
    fi

    local place=(--map-by core --bind-to core)
    [ "$mode" = inter ] && \
        place=(--hostfile "$HOSTFILE" --map-by "ppr:$((np/2)):node" --bind-to core)

    # KCCL_CPU_SLICE defaults to 2, the default of allreduce_cpu_shm.c.  Forcing
    # 0 here would measure the old leader path instead of the binary's default
    # path, and since this value decides the Fig. 4(b) curve a mismatch gives a
    # silently wrong panel.  It is passed with -x so it appears in the run record.
    local envs=(-x LD_LIBRARY_PATH="$ld"
                -x KCCL_PLUGIN_PATH="$BUILD"
                -x KCCL_CPU_SLICE="${KCCL_CPU_SLICE:-2}")
    [ -n "$tls" ] && envs+=(-x UCX_TLS="$tls")

    local out=""
    for attempt in 1 2; do
        cleanup_shm "$mode"
        # Gap between consecutive mpirun launches.  Without it the previous
        # job's teardown overlaps the next start-up and slows it down or breaks
        # it (openib QP/MR teardown is particularly slow).
        sleep "${KCCL_GAP:-3}"
        out=$(timeout "${KCCL_TIMEOUT:-240}" "$mpirun" -np "$np" \
                "${pfx[@]}" "${place[@]}" "${mca[@]}" "${envs[@]}" \
                "$bin" "$ne" "$iters" "$warmup" 2>/dev/null) || out=""
        echo "$out" | grep -q BusBW && break
    done

    local ku mu kb mb st
    kb=$(echo "$out" | sed -n 's/.*KCCL(cpu-shm).*BusBW *\([0-9.]*\).*/\1/p')
    ku=$(echo "$out" | sed -n 's/.*KCCL(cpu-shm) *: *\([0-9.]*\) us.*/\1/p')
    mb=$(echo "$out" | sed -n 's/.*OpenMPI.*BusBW *\([0-9.]*\).*/\1/p')
    mu=$(echo "$out" | sed -n 's/.*OpenMPI *: *\([0-9.]*\) us.*/\1/p')
    if echo "$out" | grep -q '\[PASS\]'; then st=PASS; else st=FAIL; fi
    [ -n "$kb" ] || { echo "  ERROR"; return; }
    echo "$ku $mu $kb $mb $st"
}

# ── One panel sweep ─────────────────────────────────────────────────────────
sweep() {
    local mode="$1" np="$2" reps="$3" iters="$4" warmup="$5" panel="$6" tag="$7"
    shift 7
    local -a cfgs=("$@")

    local out="$CSV_DIR/${panel}_merged_${TS}.csv"
    echo "config,size_label,size_bytes,nelem,rep,kccl_us,mpi_us,kccl_gbps,mpi_gbps,status" > "$out"

    echo ""
    echo "════ Fig. ${panel#fig}  mode=$mode  np=$np  ${#cfgs[@]} configurations x $reps reps ════"

    # Repetitions outside, configurations inside.  Within one repetition all
    # configurations run back to back, so machine state (caches, clocks, other
    # load) disturbs the comparison between configurations less.
    for rep in $(seq 1 "$reps"); do
        for i in "${!NELEMS[@]}"; do
            local ne="${NELEMS[$i]}" lbl="${LABELS[$i]}" sz=$(( NELEMS[i] * 4 ))
            for line in "${cfgs[@]}"; do
                local label="${line%%|*}"
                local r; r=$(run_cfg "$line" "$np" "$mode" "$ne" "$iters" "$warmup")
                if [ "$r" = "  ERROR" ] || [ -z "$r" ]; then
                    printf '  rep%-2s %-7s %-22s ERROR\n' "$rep" "$lbl" "$label"
                    echo "$label,$lbl,$sz,$ne,$rep,,,,,ERROR" >> "$out"
                    continue
                fi
                read -r ku mu kb mb st <<< "$r"
                printf '  rep%-2s %-7s %-22s KCCL %8s  MPI %8s  %s\n' \
                       "$rep" "$lbl" "$label" "$kb" "$mb" "$st"
                echo "$label,$lbl,$sz,$ne,$rep,$ku,$mu,$kb,$mb,$st" >> "$out"
            done
        done
    done

    echo ""
    echo "merged: $out"
    python3 "$SCRIPT_DIR/fig4_bestof.py" "$out" --tag "$tag" --out-dir "$CSV_DIR" --ts "$TS"
}

# ── main ────────────────────────────────────────────────────────────────────
if [ "$MODE" = intra ] || [ "$MODE" = all ]; then
    preflight intra || { echo "[ERR] preflight failed -- fix the items above and rerun" >&2; exit 1; }
    sweep intra 4 "$REPS_INTRA" "$ITERS_INTRA" "$WARMUP_INTRA" \
          fig4a intra_N4 "${CFG_INTRA[@]}"
fi

if [ "$MODE" = inter ] || [ "$MODE" = all ]; then
    preflight inter || { echo "[ERR] preflight failed -- fix the items above and rerun" >&2; exit 1; }
    sweep inter 8 "$REPS_INTER" "$ITERS_INTER" "$WARMUP_INTER" \
          fig4b inter_bestof_N8 "${CFG_INTER[@]}"
fi

echo ""
echo "next: python3 $KCCL_ROOT/reproduce/cal2026/plot/gen_paper_figs.py --csv-dir $CSV_DIR   # fig4a / fig4b"
