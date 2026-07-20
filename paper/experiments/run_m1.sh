#!/usr/bin/env bash
# M1 strong-baseline driver — 8xA100 single node.
# Runs B0 (naive fsdp2 Muon) + SUT (MatrixFSDP owner-Muon) across the headline sweep,
# A-B interleaved for variance, plus a per-rank memory pass.
# B1 (tuned FSDP2-Muon, mode `fsdp2_muon_tuned`) is added once implemented — see M1_design.md.
#
# Usage:
#   PYTHON=/path/to/python bash run_m1.sh 2>&1 | tee /tmp/m1_console.log
# Wrap the whole thing under nohup for unattended runs.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
PY="${PY:-python}"
OUT="${OUT:-/tmp/m1_results.txt}"
ROUNDS="${ROUNDS:-4}"            # A-B interleaved rounds for variance
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MATRIX_FSDP_ABORT_ON_HOOK_ERROR=1
cd "$REPO" || { echo "no repo at $REPO"; exit 1; }
: > "$OUT"

SUT=matrix_owner_muon_role_greedy_custom_collective
B1=fsdp2_muon_tuned       # tuned baseline: implemented + CPU-correctness-verified (M1_design.md)
MODES="--mode fsdp2 --mode $B1 --mode $SUT"   # naive(B0) / tuned(B1) / MatrixFSDP(SUT) three-way
COMMON="--world-size 8 --device cuda --model transformer_split_qkv --unit block \
  --dtype bfloat16 --optimizer muon --activation-checkpoint"
gT='fsdp2 +trans|matrix_owner|fsdp2_muon_tuned|Error|Traceback|out of memory|OutOfMemory'
gM='fsdp2|matrix_owner|fsdp2_muon_tuned|rank|peak|reserved|alloc|Error|Traceback|out of memory'
note(){ echo "" | tee -a "$OUT"; echo "$@" | tee -a "$OUT"; }

pt(){  # phase-timing one config: $1=layers $2=hidden $3=inter $4=heads $5=seq $6=batch $7=steps
  PYTHONPATH=. timeout 1200 "$PY" test/fsdp/bench_fsdp2_compare.py $COMMON $MODES \
    --layers "$1" --hidden "$2" --intermediate "$3" --heads "$4" --seq-len "$5" --batch-size "$6" \
    --phase-timing --warmup-steps 3 --steps "$7" 2>&1 | grep -iE "$gT" | tee -a "$OUT"
}

note "############## M1: SEQ SWEEP (32L h4096 i16384 32h, batch1), $ROUNDS rounds ##############"
for r in $(seq 1 "$ROUNDS"); do
  for s in 1024 2048 4096 8192 16384; do
    note "--- round $r seq=$s ---"; pt 32 4096 16384 32 "$s" 1 20
  done
done

note "############## M1: BATCH SWEEP (32L seq4096), $ROUNDS rounds ##############"
for r in $(seq 1 "$ROUNDS"); do
  for b in 1 2 4 8; do
    note "--- round $r batch=$b ---"; pt 32 4096 16384 32 4096 "$b" 10
  done
done

note "############## M1: BIGGER MODEL (40L h5120 i20480 40h seq4096 batch1) ##############"
for r in $(seq 1 "$ROUNDS"); do
  note "--- round $r 40L ---"; pt 40 5120 20480 40 4096 1 10
done

note "############## M1: PER-RANK MEMORY (40L) ##############"
PYTHONPATH=. timeout 900 "$PY" test/fsdp/bench_fsdp2_compare.py $COMMON $MODES \
  --layers 40 --hidden 5120 --intermediate 20480 --heads 40 --seq-len 4096 --batch-size 1 \
  --memory-trace --memory-by-rank --warmup-steps 3 2>&1 | grep -iE "$gM" | tee -a "$OUT"

echo "" | tee -a "$OUT"; echo "ALL_DONE" | tee -a "$OUT"
echo "results in $OUT"
