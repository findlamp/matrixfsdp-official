#!/usr/bin/env bash
# Launch a python payload on every container machine as one rank per node.
#
# Uses static TCP init (tcp://<node0-ip>:PORT) rather than torchrun's c10d
# rendezvous, which stalls inside machines as of container 1.0 (see
# docs/container_multi_node_testing.md). The payload reads MFSDP_RANK,
# MFSDP_WORLD_SIZE, and MFSDP_INIT_METHOD from the environment, runs, and
# must print one line containing MFSDP_NODE_DONE on completion.
#
# Usage: scripts/container_multinode/run_multinode.sh <payload.py> [args...]
set -euo pipefail

NODES=(node-a0 node-a1 node-b0 node-b1)
VENV="$HOME/.mfsdp-vmenv"
WORKDIR="$HOME/.matrix-fsdp-multinode"
PORT="${MFSDP_PORT:-29510}"

PAYLOAD=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
shift || true

MASTER_IP=$(container machine list | awk -v n="${NODES[0]}" '$1 == n {print $4}')
if [[ -z "$MASTER_IP" || "$MASTER_IP" == "-" ]]; then
  # boot the master machine to obtain its IP
  container machine run -n "${NODES[0]}" -- true >/dev/null 2>&1
  MASTER_IP=$(container machine list | awk -v n="${NODES[0]}" '$1 == n {print $4}')
fi
WORLD=${#NODES[@]}
mkdir -p "$WORKDIR/logs"
rm -f "$WORKDIR"/logs/rank*.log
echo "world=$WORLD init=tcp://$MASTER_IP:$PORT payload=$PAYLOAD"

PIDS=()
for i in "${!NODES[@]}"; do
  node="${NODES[$i]}"
  log="$WORKDIR/logs/rank$i.log"
  : > "$log"
  cat > "$WORKDIR/logs/launch-$i.sh" <<EOF
#!/bin/sh
export MFSDP_RANK=$i
export MFSDP_WORLD_SIZE=$WORLD
export MFSDP_INIT_METHOD=tcp://$MASTER_IP:$PORT
export GLOO_SOCKET_IFNAME=eth0
# host MFSDP_* vars (payload knobs) forwarded into the guest
$(env | grep '^MFSDP_' | grep -vE '^MFSDP_(RANK|WORLD_SIZE|INIT_METHOD|PORT)=' | sed 's/^/export /')
exec "$VENV/bin/python3" "$PAYLOAD" "\$@" > "$log" 2>&1
EOF
  chmod +x "$WORKDIR/logs/launch-$i.sh"
  container machine run -n "$node" -- bash "$WORKDIR/logs/launch-$i.sh" "$@" >/dev/null 2>&1 &
  PIDS+=($!)
done

# Each `container machine run` returns when its in-guest command exits.
wait "${PIDS[@]}"
grep -h "MFSDP_NODE_DONE" "$WORKDIR"/logs/rank*.log || true
status=0
for i in "${!NODES[@]}"; do
  if grep -q "MFSDP_NODE_DONE=OK" "$WORKDIR/logs/rank$i.log"; then
    echo "rank$i: OK"
  else
    echo "rank$i: FAILED — tail of log:"
    tail -5 "$WORKDIR/logs/rank$i.log"
    status=1
  fi
done
exit $status
