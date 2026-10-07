#!/usr/bin/env bash
# ==============================================================================
# ray_down.sh -- stop the 2-node Ray cluster started by ray_up.sh
# ==============================================================================
# Safe to run from either node and safe to run when nothing is up.
#
# Configurable variables (must match what ray_up.sh used)
#   VENV    vLLM virtualenv (default: $HOME/venv-vllm)
#   NODE2   worker hostname (default: node1)
# ==============================================================================
set -uo pipefail

VENV="${VENV:-$HOME/venv-vllm}"
NODE2="${NODE2:-node1}"
RAY="$VENV/bin/ray"

echo "=== stopping ray on $(hostname) ==="
if [ -x "$RAY" ]; then "$RAY" stop --force 2>&1 | tail -2; else echo "  no ray at $RAY"; fi

echo "=== stopping ray on $NODE2 ==="
if ssh -o BatchMode=yes -o ConnectTimeout=8 "$NODE2" true 2>/dev/null; then
    ssh -o BatchMode=yes "$NODE2" "$RAY stop --force" 2>&1 | tail -2
else
    echo "  [warn] no password-less SSH to $NODE2 from here; stop it there yourself:"
    echo "         ssh $NODE2 '$RAY stop --force'"
fi

rm -f /tmp/kccl_vllm_env.sh
echo "done"
