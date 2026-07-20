#!/usr/bin/env bash
# M3 convergence: single node, 8 GPUs. Trains fsdp2 (gathered Muon) vs MatrixFSDP (owner-Muon)
# from identical init + identical fixed batch; logs per-step loss. Overlay the two curves -> Fig 5.
# (eager added as a 3rd reference: single-device Muon == owner-Muon by construction.)
#
#   REPO=/path/to/matrix-fsdp bash run_m3_convergence.sh
# Results: $LOG with CONVROW lines (mode/step/loss). Share it back for the figure.
set -u
REPO="${REPO:-$HOME/code/matrix-fsdp}"
DRIVER="${DRIVER:-$REPO/paper/experiments/bench_convergence.py}"
LOG="${LOG:-/tmp/m3_convergence.txt}"
NPROC="${NPROC:-8}"
STEPS="${STEPS:-400}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MATRIX_FSDP_ABORT_ON_HOOK_ERROR=1
: > "$LOG"
cd "$REPO" && PYTHONPATH=. timeout 3600 torchrun --nnodes=1 --nproc_per_node="$NPROC" \
  --master_addr=127.0.0.1 --master_port=29533 \
  "$DRIVER" --device cuda \
  --modes fsdp2 matrix_owner_muon_role_greedy_custom_collective \
  --model transformer_split_qkv --unit block --dtype bfloat16 --optimizer muon --activation-checkpoint \
  --layers 16 --hidden 2048 --intermediate 8192 --heads 16 --seq-len 1024 --batch-size 4 \
  --steps "$STEPS" --log "$LOG"
echo "done -> $LOG"
