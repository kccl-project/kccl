#!/usr/bin/env bash
# ==============================================================================
# bench_cpu_shm_sweep.sh -- CPU plugin AllReduce (POSIX shm) vs OpenMPI, size sweep
# ==============================================================================
# Purpose
#   Sweeps allreduce_cpu_shm from 1 KB to 128 MB.  The whole AllReduce runs
#   inside the CPU plugin (cpu_put / cpu_signal / cpu_wait / cpu_reduce,
#   intra-node transfers over POSIX shm) and OpenMPI's MPI_Allreduce is
#   measured side by side in the same run.
#
#     intra : single node, NP processes
#     inter : 2 nodes x (NP/2) processes
#
# Prerequisites
#   - KCCL built; $BUILD/examples/allreduce_cpu_shm present
#   - Open MPI (mpirun) on PATH.  inter mode needs a 2-node hostfile and
#     password-less ssh between the nodes.
#
# Usage
#   bash bench_cpu_shm_sweep.sh [BUILD_DIR] [NP] [intra|inter]
#
# Configurable variables
#   KCCL_ROOT        repository root (default: parent of this script's directory)
#   BUILD            build directory (default: $KCCL_ROOT/build; argument 1 overrides)
#   KCCL_CSV_DIR     output directory (default: $KCCL_ROOT/results)
#   KCCL_HOSTFILE    inter-mode hostfile (default: $KCCL_ROOT/hostfile)
#   KCCL_ITERS / KCCL_WARMUP   iterations / warm-up per size (default 50 / 15)
#   KCCL_REPS        runs per size; the median run (by KCCL BusBW) is kept (default 1)
#   KCCL_INTER_BTL   inter-node transport: openib | tcp (default openib)
#   KCCL_TCP_IF      interface or CIDR for --mca btl_tcp_if_include in tcp mode
#                    (default: unset, Open MPI chooses)
#   KCCL_CPU_SLICE   slice-parallel inter-node path, 0/1 (default 0); tags the CSV
#   KCCL_CSV_TAG     free-form tag appended to the CSV name
#   KCCL_GAP / KCCL_TIMEOUT   seconds between mpirun launches / per-run timeout
#
# Output CSV
#   $KCCL_CSV_DIR/bench_cpu_shm_<tag>_N<np>_<ts>.csv
#   columns: size_bytes,size_label,nelem,kccl_avg_us,mpi_avg_us,
#            kccl_bus_gbps,mpi_bus_gbps,pass,mode
#
# Example
#   bash scripts/bench_cpu_shm_sweep.sh build 4 intra
#   KCCL_REPS=5 bash scripts/bench_cpu_shm_sweep.sh build 8 inter
# ==============================================================================
set -uo pipefail

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BUILD="${1:-${BUILD:-$KCCL_ROOT/build}}"
NP="${2:-4}"
MODE="${3:-intra}"
HOSTFILE="${KCCL_HOSTFILE:-$KCCL_ROOT/hostfile}"
CSV_DIR="${KCCL_CSV_DIR:-$KCCL_ROOT/results}"
TCP_IF="${KCCL_TCP_IF:-}"

# Pin ranks to cores.
#
# With --bind-to none the results are bimodal: over 10 runs of the same
# configuration, 1 MB came out at ~14 GB/s eight times and ~39.8 GB/s twice,
# and 16 MB moved between 9.6 and 16.5 GB/s, because the OS places the ranks
# on different cores each run.  Even the median then depends on which mode
# happens to dominate.  Pinned, 1 MB reproduces within +-3 % and 16 MB within
# +-1.7 %.  KCCL and OpenMPI run inside the same mpirun with the same
# placement, so the comparison stays fair either way.
MPIOPT=(--map-by core --bind-to core)
if [ "$MODE" = inter ]; then
    [ -f "$HOSTFILE" ] || { echo "[ERR] hostfile not found: $HOSTFILE" >&2; exit 1; }

    # Inter-node transport, selected with KCCL_INTER_BTL (default openib).
    #
    # Both options use the same IB link; only the transport layer differs:
    #
    #   openib : IB verbs (native RDMA).  Default.
    #   tcp    : kernel TCP/IP over the IPoIB interface.
    #
    # On a 200 Gb/s HDR fabric, openib measured roughly 8x the bandwidth of
    # tcp at 64 MB (KCCL 0.55 -> 5.11 GB/s, OpenMPI 0.65 -> 3.45 GB/s), with
    # smaller run-to-run variance.  Sub-GB/s numbers on such a fabric would
    # measure the transport choice, not the library.
    #
    # openib is deprecated in Open MPI 4.1 and removed in 5.0; on a system
    # with UCX, use UCX instead.  tcp is kept for comparison.
    case "${KCCL_INTER_BTL:-openib}" in
        openib) INTER_MCA=(--mca btl openib,vader,self
                           --mca btl_openib_allow_ib 1) ;;
        tcp)    INTER_MCA=()
                [ -n "$TCP_IF" ] && INTER_MCA=(--mca btl_tcp_if_include "$TCP_IF") ;;
        *)      echo "[ERR] KCCL_INTER_BTL must be openib or tcp" >&2; exit 1 ;;
    esac
    MPIOPT=(--hostfile "$HOSTFILE" --map-by "ppr:$((NP/2)):node" --bind-to core
            ${INTER_MCA[@]+"${INTER_MCA[@]}"})
fi

ITERS="${KCCL_ITERS:-50}"
WARMUP="${KCCL_WARMUP:-15}"

BIN="$BUILD/examples/allreduce_cpu_shm"
TS="$(date +%Y%m%d_%H%M%S)"
# The inter-node transport goes into the file name; otherwise an openib sweep
# and a tcp sweep would match the same file glob in the plotting scripts and
# be pooled into one median, which silently produces a wrong curve.  intra
# has no transport choice and stays untagged.
TAG="$MODE"
[ "$MODE" = inter ] && TAG="${MODE}_${KCCL_INTER_BTL:-openib}"
# The slice-parallel inter-node path (KCCL_CPU_SLICE=1) is always tagged so
# that it never matches the default-configuration glob
# (bench_cpu_shm_inter_openib_N8_*.csv) and replaces the default curve
# unnoticed.  Keep this in step with the exclude rules of the plotting scripts.
if [ "${KCCL_CPU_SLICE:-0}" != 0 ]; then TAG="${TAG}_slice${KCCL_CPU_SLICE}"; fi
# Free-form tag for control runs that use the default configuration but must
# stay out of the default glob.  It is inserted before "_N<np>_", so the
# default glob (bench_cpu_shm_inter_openib_N8_*.csv) does not match it.
[ -n "${KCCL_CSV_TAG:-}" ] && TAG="${TAG}_${KCCL_CSV_TAG}"
OUT="$CSV_DIR/bench_cpu_shm_${TAG}_N${NP}_${TS}.csv"

[ -x "$BIN" ] || { echo "[ERR] not found: $BIN" >&2; exit 1; }
mkdir -p "$CSV_DIR"

# The CPU plugin's non-peer allocations use mmap(MAP_LOCKED) and are bounded
# by RLIMIT_MEMLOCK.  Each rank locks max_buffer_size (= the message size),
# which matters at large sizes.
ulimit -l unlimited 2>/dev/null || true

ERRLOG=$(mktemp /tmp/kccl_cpushm_XXXXXX.err); trap 'rm -f "$ERRLOG"' EXIT

NELEMS=(256 1024 4096 16384 65536 262144 1048576 4194304 16777216 33554432)
LABELS=(1KB 4KB 16KB 64KB 256KB 1MB 4MB 16MB 64MB 128MB)

echo "size_bytes,size_label,nelem,kccl_avg_us,mpi_avg_us,kccl_bus_gbps,mpi_bus_gbps,pass,mode" > "$OUT"

echo ""
echo "════ CPU plugin (POSIX shm) vs OpenMPI   mode=$MODE  np=$NP  iters=$ITERS ════"
printf "%-8s  %12s  %12s  %10s  %s\n" size KCCL OpenMPI ratio status
printf "%-8s  %12s  %12s  %10s  %s\n" ------ ---- ------- ----- ------

# Remove leftover shm segments.  In inter mode they can also remain on the
# remote node, so every host in the hostfile is cleaned.
cleanup_shm() {
    rm -f /dev/shm/kccl_cpu_* 2>/dev/null || true
    if [ "$MODE" = inter ]; then
        for h in $(awk '!/^#/ && NF {print $1}' "$HOSTFILE"); do
            ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" \
                'rm -f /dev/shm/kccl_cpu_* 2>/dev/null' 2>/dev/null || true
        done
    fi
}

for i in "${!NELEMS[@]}"; do
    ne="${NELEMS[$i]}"; lbl="${LABELS[$i]}"; sz=$(( ne * 4 ))

    # A failed run never reaches its own cleanup code, so remove leftover
    # segments before each size.
    cleanup_shm

    # Run each size KCCL_REPS times and keep the median run.
    #
    # The inter-node segment shows large run-to-run variance (up to 3x at the
    # same size over host TCP/IPoIB), and a single run gives a non-monotonic
    # curve.  KCCL and OpenMPI are measured side by side in the same run, so
    # picking the median run by the KCCL value keeps the two numbers a pair
    # taken under the same conditions.
    REPS="${KCCL_REPS:-1}"
    rep_k=(); rep_m=(); rep_ku=(); rep_mu=(); rep_st=()
    for rep in $(seq 1 "$REPS"); do
        out=""
        for attempt in 1 2; do
            # Gap between consecutive mpirun launches.  Without it the
            # previous job's teardown overlaps the next job's start-up and
            # slows it down or breaks it.
            sleep "${KCCL_GAP:-2}"
            out=$(timeout "${KCCL_TIMEOUT:-180}" mpirun -np "$NP" "${MPIOPT[@]}" \
                    -x LD_LIBRARY_PATH="$BUILD:${LD_LIBRARY_PATH:-}" \
                    -x KCCL_PLUGIN_PATH="$BUILD" \
                    -x KCCL_CPU_SLICE="${KCCL_CPU_SLICE:-0}" \
                    "$BIN" "$ne" "$ITERS" "$WARMUP" 2>"$ERRLOG") || out=""
            echo "$out" | grep -q BusBW && break
            echo "  [retry $attempt] $lbl failed -- stderr:" >&2
            grep -viE 'Loaded plugin|Plugin initialized' "$ERRLOG" \
                | grep -vE '^\s*$' | head -6 | sed 's/^/      /' >&2
            cleanup_shm
            sleep 1
        done
        b=$(echo "$out" | sed -n 's/.*KCCL(cpu-shm).*BusBW *\([0-9.]*\).*/\1/p')
        [ -n "$b" ] || continue
        rep_k+=("$b")
        rep_ku+=("$(echo "$out" | sed -n 's/.*KCCL(cpu-shm) *: *\([0-9.]*\) us.*/\1/p')")
        rep_m+=( "$(echo "$out" | sed -n 's/.*OpenMPI.*BusBW *\([0-9.]*\).*/\1/p')")
        rep_mu+=("$(echo "$out" | sed -n 's/.*OpenMPI *: *\([0-9.]*\) us.*/\1/p')")
        if echo "$out" | grep -q '\[PASS\]'; then rep_st+=(PASS); else rep_st+=(FAIL); fi
    done

    kbw=""; mbw=""; kus=""; mus=""; st=FAIL
    if [ "${#rep_k[@]}" -gt 0 ]; then
        # index of the median run (by KCCL BusBW)
        mid=$(printf '%s\n' "${!rep_k[@]}" \
              | awk -v vals="${rep_k[*]}" '
                    BEGIN { n = split(vals, v, " ");
                            for (i = 1; i <= n; i++) idx[i] = i;
                            for (i = 1; i <= n; i++)
                                for (j = i + 1; j <= n; j++)
                                    if (v[idx[i]] > v[idx[j]]) { t=idx[i]; idx[i]=idx[j]; idx[j]=t }
                            print idx[int((n + 1) / 2)] - 1 }' )
        kbw="${rep_k[$mid]}"; mbw="${rep_m[$mid]}"
        kus="${rep_ku[$mid]}"; mus="${rep_mu[$mid]}"; st="${rep_st[$mid]}"
    fi

    if [ -z "$kbw" ]; then
        printf "%-8s  %12s  %12s  %10s  %s\n" "$lbl" - - - ERROR
        echo "$sz,$lbl,$ne,,,,,ERROR,cpu-shm-${TAG}-N${NP}" >> "$OUT"
        continue
    fi

    ratio=$(awk -v a="$kbw" -v b="${mbw:-0}" \
                'BEGIN{ if (b+0>0) printf "%.2fx", a/b; else print "-" }')
    printf "%-8s  %12s  %12s  %10s  %s\n" "$lbl" "$kbw" "${mbw:--}" "$ratio" "$st"
    echo "$sz,$lbl,$ne,$kus,$mus,$kbw,$mbw,$st,cpu-shm-${TAG}-N${NP}" >> "$OUT"
done

echo ""
echo "CSV: $OUT"
