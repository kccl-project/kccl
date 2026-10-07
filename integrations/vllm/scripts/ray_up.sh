#!/usr/bin/env bash
# ==============================================================================
# ray_up.sh -- bring up a 2-node Ray cluster for vLLM TP=4 / PP=2
# ==============================================================================
# Run this ON THE HEAD NODE.  The worker node is started over password-less
# SSH from here.  Every path is absolute so that a half-configured shell
# cannot silently expand "$VENV/bin/ray" to "/bin/ray".
#
# Usage:
#   bash integrations/vllm/scripts/ray_up.sh haccl     # workers use the KCCL backend
#   bash integrations/vllm/scripts/ray_up.sh nccl      # workers use NCCL
#   bash integrations/vllm/scripts/ray_down.sh         # tear down
#
# Ray workers inherit the environment of `ray start`, so the backend is fixed
# when the cluster comes up.  Switching backend = tear down + up again.
#
# After this succeeds, source the file it writes so the *driver* process uses
# the same backend as the workers:
#   source /tmp/kccl_vllm_env.sh
#
# Configurable variables
#   VENV           vLLM virtualenv, present at the same path on both nodes
#                  (default: $HOME/venv-vllm)
#   KCCL_PY        KCCL Python binding directory
#                  (default: <repo>/bindings/python, resolved from this script)
#   HF_HOME        Hugging Face cache (default: $HOME/.cache/huggingface)
#   NODE2          worker hostname reachable by password-less SSH (default: node1)
#   RAY_HEAD       IP address of this head node that the worker can reach
#                  (default: first address of `hostname -I`)
#   RAY_PORT      Ray GCS port on the head node (default 6379); change it if
#                 another Ray cluster already listens there
#   GPUS_PER_NODE  GPUs per node (default 4)
#   VLLM_HACCL_MAX_SIZE_MB  scratch size handed to the workers (default 256)
# ==============================================================================
set -uo pipefail

BACKEND="${1:-}"
case "$BACKEND" in
    haccl|nccl) ;;
    *) echo "usage: bash $0 {haccl|nccl}" >&2; exit 2 ;;
esac

KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
VENV="${VENV:-$HOME/venv-vllm}"
KCCL_PY="${KCCL_PY:-$KCCL_ROOT/bindings/python}"
HF_HOME_DIR="${HF_HOME:-$HOME/.cache/huggingface}"
NODE2="${NODE2:-node1}"
RAY_HEAD="${RAY_HEAD:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
RAY_PORT="${RAY_PORT:-6379}"
# vLLM and every check below join exactly this cluster, never another
# Ray cluster that may be running on the same host.
export RAY_ADDRESS="$RAY_HEAD:$RAY_PORT"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
RAY="$VENV/bin/ray"
ENVFILE=/tmp/kccl_vllm_env.sh

[ -x "$RAY" ] || { echo "[ERR] not executable: $RAY (is the venv there?)" >&2; exit 1; }
[ -f "$KCCL_PY/kccl.py" ] || { echo "[ERR] not found: $KCCL_PY/kccl.py" >&2; exit 1; }
[ -n "$RAY_HEAD" ] || { echo "[ERR] cannot determine RAY_HEAD; set it explicitly" >&2; exit 1; }

# The head must be this machine, and the worker is reached over SSH from here.
MY_IPS="$(hostname -I 2>/dev/null || true)"
case " $MY_IPS " in
    *" $RAY_HEAD "*) ;;
    *) echo "[ERR] this host does not own RAY_HEAD=$RAY_HEAD." >&2
       echo "      Run this on the head node, or override RAY_HEAD." >&2
       echo "      hostname=$(hostname)  ips=$MY_IPS" >&2
       exit 1 ;;
esac
if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$NODE2" true 2>/dev/null; then
    echo "[ERR] password-less SSH to $NODE2 does not work from $(hostname)." >&2
    exit 1
fi

if [ "$BACKEND" = haccl ]; then
    WORKER_ENV=(VLLM_USE_HACCL_ALLREDUCE=1
                VLLM_HACCL_STRICT=1
                VLLM_HACCL_MAX_SIZE_MB="${VLLM_HACCL_MAX_SIZE_MB:-256}"
                VLLM_HACCL_PYTHON_PATH="$KCCL_PY")
else
    WORKER_ENV=()
fi

echo "=== tearing down any existing cluster ==="
"$RAY" stop --force >/dev/null 2>&1
ssh -o BatchMode=yes "$NODE2" "$RAY stop --force" >/dev/null 2>&1
sleep 3

# CUDA_VISIBLE_DEVICES left over from a smaller run would hide GPUs from Ray.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "[warn] unsetting CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES so Ray sees all GPUs"
    unset CUDA_VISIBLE_DEVICES
fi

echo "=== head on $(hostname) ($RAY_HEAD) ==="
env "${WORKER_ENV[@]}" HF_HOME="$HF_HOME_DIR" \
    "$RAY" start --head --node-ip-address="$RAY_HEAD" --port="$RAY_PORT" \
    --num-gpus="$GPUS_PER_NODE" >/dev/null 2>&1 \
    || { echo "[ERR] ray head failed to start. If it said 'not a valid Sentinel', pin click<8.2." >&2; exit 1; }
sleep 5

echo "=== worker on $NODE2 ==="
ssh -o BatchMode=yes "$NODE2" \
    "env ${WORKER_ENV[*]} HF_HOME=$HF_HOME_DIR $RAY start --address=$RAY_HEAD:$RAY_PORT --num-gpus=$GPUS_PER_NODE" \
    >/dev/null 2>&1 \
    || { echo "[ERR] ray worker failed to start on $NODE2" >&2; exit 1; }
sleep 6

WANT=$(( GPUS_PER_NODE * 2 ))
"$VENV/bin/python" - "$WANT" <<'PY'
import os, sys, ray
ray.init(address=os.environ["RAY_ADDRESS"])
want = int(sys.argv[1])
got = int(ray.cluster_resources().get("GPU", 0))
nodes = [n for n in ray.nodes() if n["Alive"]]
print(f"  cluster: {got} GPUs across {len(nodes)} nodes")
for n in nodes:
    print(f"    {n['NodeManagerAddress']}  GPU={int(n['Resources'].get('GPU', 0))}")
if got != want:
    sys.exit(f"[ERR] expected {want} GPUs, got {got}")
PY
RC=$?
[ $RC -eq 0 ] || exit $RC

# The driver needs the same backend as the workers.
{
    echo "# generated by ray_up.sh ($BACKEND) -- source this before running vLLM"
    echo "export HF_HOME=$HF_HOME_DIR"
    echo "export RAY_ADDRESS=$RAY_ADDRESS"
    for kv in "${WORKER_ENV[@]}"; do echo "export $kv"; done
    [ "$BACKEND" = nccl ] && echo "unset VLLM_USE_HACCL_ALLREDUCE VLLM_HACCL_STRICT VLLM_HACCL_PYTHON_PATH"
} > "$ENVFILE"

echo ""
echo "=== ready ($BACKEND) ==="
echo "  source $ENVFILE"
echo "  cd $KCCL_ROOT/integrations/vllm"
echo "  $VENV/bin/python examples/demo_infer.py --tp 4 --pp 2 --prompt \"San Francisco is\""
echo ""
echo "  tear down:  bash $(dirname "$0")/ray_down.sh"
