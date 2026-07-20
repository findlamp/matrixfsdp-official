#!/usr/bin/env bash
# M2 multi-node scaling launcher (torchrun). 8 machines x 8 GPUs => WORLD=64.
#
# RUN THIS ON EVERY NODE (NODE_RANK 0..NNODES-1), e.g. via pdsh/clush/ansible, or a SLURM
# job (srun variant at bottom). Only NODE 0 writes the results log ($LOG on node 0).
#
# To get the SCALING CURVE, run the whole thing at NNODES=1,2,4,8 (separate allocations);
# each writes /tmp/m2_results_${NNODES}node.txt. Compare WORLD=8/16/32/64.
#
# After it finishes, the log is on NODE 0 at $LOG -- share that file back for analysis.
set -u

# ---------------- cluster params (export or edit) ----------------
: "${NNODES:?export NNODES (e.g. 8)}"
: "${NODE_RANK:?export NODE_RANK for THIS node (0..NNODES-1)}"
: "${MASTER_ADDR:?export MASTER_ADDR (hostname/IP of node 0, reachable from all nodes)}"
MASTER_PORT="${MASTER_PORT:-29501}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
REPO="${REPO:-$HOME/code/matrix-fsdp}"
DRIVER="${DRIVER:-$REPO/paper/experiments/bench_multinode.py}"
LOG="${LOG:-/tmp/m2_results_${NNODES}node.txt}"
WORLD=$(( NNODES * NPROC_PER_NODE ))

# ---------------- NCCL / RDMA (CRITICAL) ----------------
# By default NCCL may fall back to TCP sockets (slow, NOT representative of IB/RoCE).
# Set these to your fabric so RDMA is actually used; verify once with NCCL_DEBUG=INFO and
# grep the log for "NET/IB" (good) vs "NET/Socket" (TCP fallback -> numbers are not IB).
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"        # set INFO once to confirm IB transport
# export NCCL_SOCKET_IFNAME=ib0          # inter-node NIC (e.g. ib0 / eth1 / bond0)
# export NCCL_IB_HCA=mlx5_0,mlx5_1       # your IB/RoCE HCAs
# export NCCL_IB_DISABLE=0
# MATRIX_FSDP_* env MUST be identical on every node (the scheduler all-gathers + validates it).
export MATRIX_FSDP_ABORT_ON_HOOK_ERROR=1
# On hang: py-spy dump the worker PIDs; or MATRIX_FSDP_COLLECTIVE_LEDGER=1 to catch desync.

MODES="fsdp2 fsdp2_muon_tuned matrix_owner_muon_role_greedy_custom_collective"  # B0 / B1 / SUT

run(){  # layers hidden inter heads seq batch steps
  [ "$NODE_RANK" = "0" ] && echo "### NNODES=$NNODES WORLD=$WORLD cfg L$1 h$2 i$3 H$4 seq$5 b$6" | tee -a "$LOG"
  cd "$REPO" && PYTHONPATH=. timeout 2400 torchrun \
    --nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
    "$DRIVER" --device cuda --modes $MODES \
    --model transformer_split_qkv --unit block --dtype bfloat16 --optimizer muon --activation-checkpoint \
    --layers "$1" --hidden "$2" --intermediate "$3" --heads "$4" --seq-len "$5" --batch-size "$6" \
    --warmup-steps 3 --steps "$7" --log "$LOG"
}

# headline config + bigger model + a longer seq (rank0/node0 writes M2ROW lines to $LOG)
run 32 4096 16384 32 4096 1 10
run 40 5120 20480 40 4096 1 10
run 32 4096 16384 32 8192 1 10
[ "$NODE_RANK" = "0" ] && echo "ALL_DONE NNODES=$NNODES" | tee -a "$LOG"

# ---------------- SLURM alternative (instead of per-node invocation) ----------------
# In an sbatch script with #SBATCH --nodes=8 --ntasks-per-node=8 --gpus-per-node=8 :
#   export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
#   srun python "$DRIVER" --device cuda --modes $MODES --layers 32 ... --log "$LOG"
# (srun sets RANK/WORLD_SIZE/LOCAL_RANK; the driver reads env:// the same way.)
