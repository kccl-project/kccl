#!/usr/bin/env bash
# ==============================================================================
# cleanup_cpu_shm.sh -- kill leftover processes and shm segments of a failed run
# ==============================================================================
# Purpose
#   Removes processes (allreduce_cpu_shm, allreduce_topo*, mpirun, orted) and
#   /dev/shm segments left behind by a failed CPU-shm or topology benchmark,
#   locally and on every host listed in the hostfile.
#
# Prerequisites
#   password-less ssh to the hosts in the hostfile (remote cleanup is skipped
#   when the hostfile does not exist)
#
# Usage
#   bash scripts/cleanup_cpu_shm.sh
#
# Configurable variables
#   KCCL_ROOT      repository root (default: parent of this script's directory)
#   KCCL_HOSTFILE  hostfile (default: $KCCL_ROOT/hostfile)
#
# The pkill patterns are written as "[a]llreduce" because pkill -f also
# matches its own command line; a plain pattern would kill the shell running
# this script (and the ssh session).
# ==============================================================================
set -u
KCCL_ROOT="${KCCL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
HOSTFILE="${KCCL_HOSTFILE:-$KCCL_ROOT/hostfile}"

local_clean() {
    pkill -f '[a]llreduce_cpu_shm'  >/dev/null 2>&1
    pkill -f '[a]llreduce_topo'     >/dev/null 2>&1
    pkill -x mpirun                 >/dev/null 2>&1
    pkill -x orted                  >/dev/null 2>&1
    rm -f /dev/shm/kccl_cpu_* /dev/shm/kccl_topo_* 2>/dev/null
}

local_clean
if [ -f "$HOSTFILE" ]; then
    for h in $(awk '!/^#/ && NF {print $1}' "$HOSTFILE"); do
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" \
            "pkill -f '[a]llreduce_cpu_shm' >/dev/null 2>&1; \
             pkill -f '[a]llreduce_topo' >/dev/null 2>&1; \
             pkill -x orted >/dev/null 2>&1; \
             rm -f /dev/shm/kccl_cpu_* /dev/shm/kccl_topo_* 2>/dev/null; true" \
            >/dev/null 2>&1
    done
fi
sleep 2
echo CLEANED
exit 0
