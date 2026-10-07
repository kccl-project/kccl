#!/usr/bin/env bash
# ==============================================================================
# profile_hier_levels.sh -- per-level time breakdown of the 3-level AllReduce
# ==============================================================================
# Purpose
#   Runs allreduce_topo_inter once (8 ranks, 2 nodes x 4 GPUs) with
#   KCCL_HIER_PROFILE=1 and prints the per-level breakdown (NVLink,
#   cross-clique, InfiniBand) reported by the binary.
#
# Prerequisites
#   - KCCL built with the GPU and IB plugins; $BUILD/examples/allreduce_topo_inter
#   - Open MPI, a 2-node hostfile (4 slots per node), password-less ssh
#
# Usage
#   bash scripts/profile_hier_levels.sh [BUILD_DIR] [NELEM] [PROXY]
#     NELEM  element count (fp32), default 33554432 = 128 MB
#     PROXY  KCCL_HIER_PROXY value, default 1
#
# Configurable variables
#   KCCL_ROOT      repository root (default: parent of this script's directory)
#   BUILD          build directory (default: $KCCL_ROOT/build; argument 1 overrides)
#   KCCL_HOSTFILE  hostfile (default: $KCCL_ROOT/hostfile)
#   KCCL_TCP_IF    interface or CIDR for --mca btl_tcp_if_include
#                  (default: unset, Open MPI chooses)
#   KCCL_IB_DEV    IB device name (default mlx5_0)
#   KCCL_ITERS / KCCL_WARMUP   iterations / warm-up (default 20 / 5)
#
# Example
#   KCCL_HOSTFILE=hostfile bash scripts/profile_hier_levels.sh build 4194304 0
# ==============================================================================
set -uo pipefail
KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BUILD="${1:-${BUILD:-$KCCL_ROOT/build}}"
NELEM="${2:-33554432}"
PROXY="${3:-1}"
HOSTFILE="${KCCL_HOSTFILE:-$KCCL_ROOT/hostfile}"
TCP_IF="${KCCL_TCP_IF:-}"
MCA_TCP=()
[ -n "$TCP_IF" ] && MCA_TCP=(--mca btl_tcp_if_include "$TCP_IF")
ulimit -l unlimited 2>/dev/null || true

timeout 300 mpirun -np 8 --hostfile "$HOSTFILE" \
    --map-by ppr:4:node --bind-to none \
    ${MCA_TCP[@]+"${MCA_TCP[@]}"} \
    -x LD_LIBRARY_PATH="$BUILD:${LD_LIBRARY_PATH:-}" \
    -x KCCL_IB_DEV="${KCCL_IB_DEV:-mlx5_0}" \
    -x KCCL_PLUGIN_PATH="$BUILD" \
    -x KCCL_HIER_PROXY="$PROXY" \
    -x KCCL_HIER_PROFILE=1 \
    "$BUILD/examples/allreduce_topo_inter" "$NELEM" "${KCCL_ITERS:-20}" "${KCCL_WARMUP:-5}" \
    2>/dev/null | tail -20
