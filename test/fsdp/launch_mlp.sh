#!/usr/bin/env bash
# MLP / Volcano launcher for the MatrixFSDP benchmarks. The platform injects MLP_* and runs THIS
# SCRIPT ON EVERY NODE (like your train launcher); we map MLP_* -> torchrun and run our bench.
# Submit it exactly like a training job. Everything runs on the all-together 8-node allocation:
#
#   EXP=scaling -> ★ headline: ONE 64-GPU job sweeps shard width 8/16/32/64 (= gather span over
#                  1/2/4/8 nodes) via HSDP; all ranks stay active. Naive/tuned baseline opt-step
#                  grows with span; owner-Muon stays flat -> the scaling curve (Fig 6).
#                  NOTE: owner-Muon balance at shard width W needs the big per-layer matrices to
#                  spread over W ranks, i.e. #layers >= max shard width. Defaults to 64 layers so
#                  the 8/16/32/64 sweep stays balanced; bump LAYERS if you raise the max width.
#                  (Plain FSDP/eager are equal-sharded and don't care about layer count.)
#   EXP=m2      -> perf three-way at the full world only (single multi-node point).
#   EXP=mem     -> peak memory: eager (full params resident, ZeRO-1 regime) vs MatrixFSDP (sharded).
#                  Read peak_alloc_mb / peak_reserved_mb from the M2ROW lines -> Table 2.
#   EXP=m3      -> convergence (owner-Muon vs gathered Muon loss curves, fixed batch) -> Fig 5.
#   EXP=m3check -> short FP32 numerical equivalence: gathered FSDP2-Muon vs MatrixFSDP owner-Muon.
#   EXP=m3debug -> focused parameter debug: loss/grad/update/state for DEBUG_PARAM across two modes.
#   EXP=m3real  -> real-data convergence: decoder LM + next-token CE, DATA=<path.bin> -> loss vs tokens.
#                  Default reference is DDP full-matrix Muon; set MODES=... to use FSDP2 refs.
#   EXP=ablation -> mechanism ablations for owner policy / collective / workspace / lifecycle / memory.
#   EXP=check   -> numerical-correctness (owner vs gathered, MATRIX_OPT=muon|shampoo|soap, RESULT PASS|FAIL).
#   EXP=optimizers -> measured generality: owner-Muon / owner-Shampoo / owner-SOAP (small model).
#   EXP=dmuon_compare -> isolated MatrixFSDP / DMuon endpoint comparison. Set
#                  SYSTEM=matrixfsdp|dmuon_matched|dmuon_native; submit each system as a
#                  separate job so DMuon's global FSDP2 patch cannot contaminate another mode.
#   EXP=dmuon_smoke -> small fp32 DMuon-matched vs full-matrix correctness smoke.
#
# Override the model via env: LAYERS/HIDDEN/INTER/HEADS/SEQ/BATCH/STEPS. For scaling override SWEEP.
# Or pick a real-model size class with MODEL_SIZE=1.7b|4b|8b|14b|32b (sets HIDDEN/INTER/HEADS/LAYERS).
# IB CHECK: first run with `export NCCL_DEBUG=INFO`, grep worker-0 log for "NET/IB" (RDMA, good)
#   vs "NET/Socket" (TCP fallback -> numbers are NOT representative of IB).

set -euo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repo root (this file is test/fsdp/)
cd "${REPO}"
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export MATRIX_FSDP_ABORT_ON_HOOK_ERROR=1

: "${MLP_WORKER_GPU:?set MLP_WORKER_GPU}"
: "${MLP_WORKER_NUM:?set MLP_WORKER_NUM}"
: "${MLP_ROLE_INDEX:?set MLP_ROLE_INDEX}"
: "${MLP_WORKER_0_PRIMARY_HOST:?set MLP_WORKER_0_PRIMARY_HOST}"
: "${MLP_WORKER_0_PORT:?set MLP_WORKER_0_PORT}"

EXP="${EXP:-scaling}"
WORLD=$(( MLP_WORKER_NUM * MLP_WORKER_GPU ))
SUT=matrix_owner_muon_role_greedy_custom_collective
COMMON="--model transformer_split_qkv --unit block --dtype bfloat16 --optimizer muon --activation-checkpoint"
TR=(torchrun --nproc_per_node "${MLP_WORKER_GPU}" --nnodes "${MLP_WORKER_NUM}"
    --node_rank "${MLP_ROLE_INDEX}" --master_addr "${MLP_WORKER_0_PRIMARY_HOST}"
    --master_port "${MLP_WORKER_0_PORT}" --)

print_env_once() {
  if [[ "${MLP_ROLE_INDEX}" != "0" ]]; then
    return
  fi
  echo "[env] PATH=${PATH}"
  local pybin=""
  if command -v python3 >/dev/null 2>&1; then
    pybin=python3
  elif command -v python >/dev/null 2>&1; then
    pybin=python
  fi
  if [[ -n "${pybin}" ]]; then
    "${pybin}" - <<'PY' || true
import platform
import sys

print(f"[env] python={sys.version.replace(chr(10), ' ')}")
print(f"[env] platform={platform.platform()}")
try:
    import torch

    print(f"[env] torch={torch.__version__}")
    print(f"[env] cuda={torch.version.cuda}")
    nccl_version = torch.cuda.nccl.version() if torch.cuda.is_available() else None
    print(f"[env] nccl={nccl_version}")
    print(f"[env] cudnn={torch.backends.cudnn.version()}")
    print(f"[env] gpu_count={torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"[env] gpu0={torch.cuda.get_device_name(0)}")
except Exception as exc:  # noqa: BLE001
    print(f"[env] torch_import_error={exc!r}")
PY
  else
    echo "[env] python=not-found"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1 | sed 's/^/[env] nvidia-smi=/'
  fi
}

print_env_once

# default scaling sweep = power-of-2 node counts (dividing MLP_WORKER_NUM) x GPUs-per-node
SWEEP="${SWEEP:-}"
if [[ -z "${SWEEP}" ]]; then
  n=1
  while (( n <= MLP_WORKER_NUM )); do
    if (( MLP_WORKER_NUM % n == 0 )); then SWEEP="${SWEEP:+${SWEEP},}$(( n * MLP_WORKER_GPU ))"; fi
    n=$(( n * 2 ))
  done
fi

# Optional real-model-size preset -> sets HIDDEN/INTER/HEADS (+ a default LAYERS), matching the
# Qwen3/Llama param-count classes. Our split-QKV transformer is MHA + 2-matrix gated MLP, so
# per-layer params = 4*H^2 + 2*H*I (no GQA); approx totals in comments. For EXP=scaling only the
# width applies (depth is weak-scaled by --layers-per-rank); EXP=m2/mem use the full preset.
case "${MODEL_SIZE:-}" in
  "") ;;
  1.7b) HIDDEN=2048; INTER=8192;  HEADS=16; LAYERS="${LAYERS:-34}" ;;  # ~1.7B
  4b)   HIDDEN=3072; INTER=12288; HEADS=24; LAYERS="${LAYERS:-36}" ;;  # ~4.1B
  8b)   HIDDEN=4096; INTER=16384; HEADS=32; LAYERS="${LAYERS:-40}" ;;  # ~8.0B
  14b)  HIDDEN=5120; INTER=20480; HEADS=40; LAYERS="${LAYERS:-44}" ;;  # ~13.8B
  32b)  HIDDEN=6144; INTER=24576; HEADS=48; LAYERS="${LAYERS:-64}" ;;  # ~29B (32B-class)
  *) echo "unknown MODEL_SIZE=${MODEL_SIZE} (use 1.7b|4b|8b|14b|32b)"; exit 1 ;;
esac

echo "[bench] EXP=${EXP} nnodes=${MLP_WORKER_NUM} nproc=${MLP_WORKER_GPU} WORLD=${WORLD} node_rank=${MLP_ROLE_INDEX} sweep=${SWEEP} size=${MODEL_SIZE:-default} H=${HIDDEN:-} L=${LAYERS:-} ($(date -Iseconds))"

case "${EXP}" in
  scaling)
    LOG="${LOG:-${REPO}/results/m2_scaling.txt}"
    # weak scaling: LPR layers per shard rank -> depth grows with shard span (per-rank work +
    # owner-Muon balance constant). e.g. LPR=2 -> shard 8/16/32/64 = 16/32/64/128 layers.
    exec "${TR[@]}" test/fsdp/bench_multinode.py --device cuda --shard-sweep "${SWEEP}" \
      --layers-per-rank "${LPR:-2}" \
      --modes fsdp2 fsdp2_muon_tuned "${SUT}" ${COMMON} \
      --hidden "${HIDDEN:-4096}" --intermediate "${INTER:-16384}" \
      --heads "${HEADS:-32}" --seq-len "${SEQ:-4096}" --batch-size "${BATCH:-1}" \
      --warmup-steps 3 --steps "${STEPS:-10}" --log "${LOG}" ;;
  m2)
    LOG="${LOG:-${REPO}/results/m2_results_${MLP_WORKER_NUM}node.txt}"
    exec "${TR[@]}" test/fsdp/bench_multinode.py --device cuda \
      --modes fsdp2 fsdp2_muon_tuned "${SUT}" ${COMMON} \
      --layers "${LAYERS:-64}" --hidden "${HIDDEN:-4096}" --intermediate "${INTER:-16384}" \
      --heads "${HEADS:-32}" --seq-len "${SEQ:-4096}" --batch-size "${BATCH:-1}" \
      --warmup-steps 3 --steps "${STEPS:-10}" --log "${LOG}" ;;
  mem)
    LOG="${LOG:-${REPO}/results/mem_results.txt}"
    # B2 per-rank peak memory at full-world ZeRO-3 sharding (span=world). Three modes:
    #   eager       = full params+grads+opt resident on EVERY rank (ZeRO-1 / replicated
    #                 regime, e.g. Canzona owner-on-ZeRO-1) -- the memory MatrixFSDP avoids;
    #   fsdp2       = ZeRO-3 sharded (gathered Muon);
    #   owner-Muon  = ZeRO-3 sharded + owner placement (the SUT).
    # Default model is sized so eager FITS one 80GB GPU (eager OOM would hang the job).
    # Bump LAYERS/HIDDEN toward eager's OOM ceiling to show where ZeRO-1 dies but ZeRO-3 lives.
    exec "${TR[@]}" test/fsdp/bench_multinode.py --device cuda \
      --modes eager fsdp2 "${SUT}" ${COMMON} \
      --layers "${LAYERS:-16}" --hidden "${HIDDEN:-4096}" --intermediate "${INTER:-16384}" \
      --heads "${HEADS:-32}" --seq-len "${SEQ:-2048}" --batch-size "${BATCH:-1}" \
      --warmup-steps 3 --steps "${STEPS:-10}" --log "${LOG}" ;;
  m3)
    LOG="${LOG:-${REPO}/results/m3_convergence.txt}"
    exec "${TR[@]}" test/fsdp/bench_convergence.py --device cuda \
      --modes fsdp2 "${SUT}" ${COMMON} \
      --layers "${LAYERS:-16}" --hidden "${HIDDEN:-2048}" --intermediate "${INTER:-8192}" \
      --heads "${HEADS:-16}" --seq-len "${SEQ:-1024}" --batch-size "${BATCH:-4}" \
      --steps "${STEPS:-400}" --log "${LOG}" ;;
  m3check)
    # Short-run equivalence for the paper: fixed random decoder-LM batches, distinct per-rank
    # inputs, float32, and deterministic kernels where PyTorch supports them. This proves the
    # owner placement computes the same update as the DDP/full-matrix Muon reference; the long
    # bf16 WikiText run is a stability/final-loss check, not a bitwise trajectory test.
    LOG="${LOG:-${REPO}/results/m3_correctness.txt}"
    exec "${TR[@]}" test/fsdp/bench_equivalence.py --device cuda \
      --reference-mode "${REF_MODE:-ddp_muon_tuned}" \
      --candidate-mode "${CAND_MODE:-matrix_owner_muon_role_greedy_custom_collective_manual_muon}" \
      --model decoder_lm --unit block --shard "${SHARD:-0}" --vocab "${VOCAB:-50257}" \
      --layers "${LAYERS:-4}" --hidden "${HIDDEN:-256}" --intermediate "${INTER:-1024}" \
      --heads "${HEADS:-8}" --seq-len "${SEQ:-128}" --batch-size "${BATCH:-2}" \
      --dtype "${DTYPE:-float32}" --optimizer muon --activation-checkpoint \
      --steps "${STEPS:-8}" --seed "${SEED:-0}" --log "${LOG}" ;;
  m3debug)
    # Focused numeric debugging for one parameter. Dumps per-step reconstructed full
    # param/grad/update and AdamW state stats for REF_MODE and CAND_MODE, plus DIFFROWs.
    # Default DEBUG_PARAM=stack.norm.weight because that has been the largest BF16 diff.
    LOG="${LOG:-${REPO}/results/m3_debug_param.txt}"
    DEBUG_EXTRA_ARGS=()
    if [[ "${OVERWRITE_LOG:-1}" == "1" ]]; then DEBUG_EXTRA_ARGS+=(--overwrite-log); fi
    exec "${TR[@]}" test/fsdp/bench_debug_param.py --device cuda \
      --reference-mode "${REF_MODE:-ddp_muon_tuned}" \
      --candidate-mode "${CAND_MODE:-matrix_owner_muon_role_greedy_custom_collective_manual_muon}" \
      --debug-param "${DEBUG_PARAM:-stack.norm.weight}" \
      --model decoder_lm --unit block --shard "${SHARD:-0}" --vocab "${VOCAB:-50257}" \
      --layers "${LAYERS:-4}" --hidden "${HIDDEN:-256}" --intermediate "${INTER:-1024}" \
      --heads "${HEADS:-8}" --seq-len "${SEQ:-128}" --batch-size "${BATCH:-2}" \
      --dtype "${DTYPE:-bfloat16}" --optimizer muon --activation-checkpoint \
      --steps "${STEPS:-4}" --seed "${SEED:-0}" "${DEBUG_EXTRA_ARGS[@]}" --log "${LOG}" ;;
  m3real)
    # Real-data convergence (M3 upgraded): owner-Muon vs DDP/full-matrix Muon on a decoder-only LM
    # with next-token cross-entropy over a REAL tokenized corpus -> loss vs tokens. Pass
    # DATA=<path.bin> (a flat uint16 token file, nanoGPT-style); without it falls back to RANDOM
    # tokens (structural smoke, NOT convergence). Use SHARD=0 for DDP reference.
    # Override MODES for FSDP2 refs; set OVERWRITE_LOG=1 for a clean log file.
    LOG="${LOG:-${REPO}/results/m3_realdata.txt}"
    M3REAL_SUT="${M3REAL_SUT:-matrix_owner_muon_role_greedy_custom_collective_manual_muon}"
    M3REAL_MODES="${MODES:-${M3REAL_SUT} ddp_muon_tuned}"
    read -r -a M3REAL_MODE_ARGS <<< "${M3REAL_MODES}"
    M3REAL_EXTRA_ARGS=()
    if [[ "${OVERWRITE_LOG:-0}" == "1" ]]; then M3REAL_EXTRA_ARGS+=(--overwrite-log); fi
    exec "${TR[@]}" test/fsdp/bench_convergence_realdata.py --device cuda \
      --modes "${M3REAL_MODE_ARGS[@]}" \
      --data "${DATA:-}" --shard "${SHARD:-0}" --vocab "${VOCAB:-50257}" \
      --layers "${LAYERS:-12}" --hidden "${HIDDEN:-768}" --intermediate "${INTER:-3072}" \
      --heads "${HEADS:-12}" --seq-len "${SEQ:-1024}" --batch-size "${BATCH:-8}" \
      --dtype "${DTYPE:-bfloat16}" --activation-checkpoint \
      --steps "${STEPS:-10000}" --log-every "${LOG_EVERY:-1}" --seed "${SEED:-0}" \
      "${M3REAL_EXTRA_ARGS[@]}" --log "${LOG}" ;;
  ablation)
    # Mechanism ablations for the paper:
    #   owner      role-greedy vs scope-greedy vs cost-aware
    #   collective owner-broadcast/matrix-all-gather/custom owner collectives
    #   workspace  custom-collective workspace cache 0/1/2
    #   lifecycle  pre-backward vs post-reshard revival timing
    #   memory     FSDP2/tuned/SUT/memory-capped trace
    #   runtime    event-level runtime timing for the SUT
    # Override with ABLATION_CASES="owner collective workspace" and
    # WORKSPACE_CACHE_VALUES="0,1,2". Set MEMORY_BY_RANK=1 for per-rank memory rows.
    LOG="${LOG:-${REPO}/results/ablation.txt}"
    MEMORY_ARGS=()
    if [[ "${MEMORY_BY_RANK:-0}" == "1" ]]; then MEMORY_ARGS+=(--memory-by-rank); fi
    exec "${TR[@]}" test/fsdp/bench_ablation.py --device cuda \
      --cases ${ABLATION_CASES:-all} \
      --workspace-cache-values "${WORKSPACE_CACHE_VALUES:-0,1,2}" \
      --workspace-cache "${WORKSPACE_CACHE:-1}" \
      ${COMMON} \
      --layers "${LAYERS:-64}" --hidden "${HIDDEN:-4096}" --intermediate "${INTER:-16384}" \
      --heads "${HEADS:-32}" --seq-len "${SEQ:-4096}" --batch-size "${BATCH:-1}" \
      --warmup-steps "${WARMUP:-3}" --steps "${STEPS:-10}" \
      --runtime-event-limit "${RUNTIME_EVENT_LIMIT:-32}" \
      "${MEMORY_ARGS[@]}" --log "${LOG}" ;;
  check)
    # HSDP numerical correctness: owner-placed optimizer vs its gathered/distributed reference
    # on a 2D (replicate x shard) mesh, identical init, DISTINCT per-rank data, float32 -> both
    # see the same world-averaged gradient and run the same matrix optimizer, so they must match.
    # MATRIX_OPT=muon -> owner-Muon vs stock FSDP2-Muon (also validates the replicate-all-reduce
    # overlap path). MATRIX_OPT=shampoo|soap -> owner-Shampoo/SOAP vs a gathered reference (M4
    # generality). SHARD default = GPUs-per-node. Prints RESULT PASS|FAIL; nonzero exit on FAIL.
    MATRIX_OPT="${MATRIX_OPT:-muon}"
    if [[ "${MATRIX_OPT}" != "muon" ]]; then
      # Shampoo/SOAP use FULL (unblocked) preconditioners -> tiny model; SOAP freezes its
      # eigenbasis at precond_freq=10, so run >=12 steps. Do NOT pair with a large MODEL_SIZE.
      LAYERS="${LAYERS:-4}"; HIDDEN="${HIDDEN:-512}"; INTER="${INTER:-2048}"; HEADS="${HEADS:-4}"; STEPS="${STEPS:-12}"
    fi
    exec "${TR[@]}" test/fsdp/check_hsdp_correctness.py --device cuda \
      --shard "${SHARD:-${MLP_WORKER_GPU}}" --matrix-optimizer "${MATRIX_OPT}" \
      --layers "${LAYERS:-8}" --hidden "${HIDDEN:-2048}" --intermediate "${INTER:-8192}" \
      --heads "${HEADS:-16}" --seq-len "${SEQ:-512}" --batch-size "${BATCH:-2}" \
      --dtype "${DTYPE:-float32}" --steps "${STEPS:-10}" \
      --rtol "${RTOL:-2e-3}" --atol "${ATOL:-2e-4}" ;;
  optimizers)
    # Measured generality (M4): owner placement is optimizer-agnostic. Runs owner-Muon /
    # owner-Shampoo / owner-SOAP under the IDENTICAL placement + collectives + lifecycle --
    # only the per-owner whole-matrix optimizer changes -- so all three are communication-free
    # at the optimizer step. M2ROW step_ms + BALROW per optimizer. NOTE: the reference
    # Shampoo/SOAP use FULL (unblocked) L/R preconditioners (the R factor is intermediate^2 and
    # its inverse-4th-root is an eigh), so keep the model SMALL -- do NOT pair with a large
    # MODEL_SIZE, or Shampoo's preconditioners will blow up memory/compute.
    LOG="${LOG:-${REPO}/results/optimizers.txt}"
    exec "${TR[@]}" test/fsdp/bench_multinode.py --device cuda \
      --modes "${SUT}" matrix_owner_shampoo matrix_owner_soap ${COMMON} \
      --layers "${LAYERS:-16}" --hidden "${HIDDEN:-1024}" --intermediate "${INTER:-4096}" \
      --heads "${HEADS:-8}" --seq-len "${SEQ:-1024}" --batch-size "${BATCH:-2}" \
      --warmup-steps 3 --steps "${STEPS:-10}" --log "${LOG}" ;;
  dmuon_compare)
    # DMuon is pinned by commit. For the native A100 path, install that checkout with:
    #   pip install -e ".[syrk]"
    # The runner verifies the installed commit (or DMUON_COMMIT) and records the resolved
    # backend. It accepts only actual 1-node/8-GPU and 8-node/64-GPU paper topologies.
    SYSTEM="${SYSTEM:-matrixfsdp}"
    LOG="${LOG:-${REPO}/results/dmuon_compare_${MLP_WORKER_NUM}node_${SYSTEM}.jsonl}"
    DMUON_EXTRA_ARGS=()
    if [[ "${ALLOW_UNPINNED_DMUON:-0}" == "1" ]]; then DMUON_EXTRA_ARGS+=(--allow-unpinned-dmuon); fi
    exec "${TR[@]}" test/fsdp/bench_dmuon_compare.py \
      --system "${SYSTEM}" --nodes "${MLP_WORKER_NUM}" \
      --layers "${LAYERS:-0}" --hidden "${HIDDEN:-4096}" --intermediate "${INTER:-16384}" \
      --heads "${HEADS:-32}" --seq-len "${SEQ:-4096}" --batch-size "${BATCH:-1}" \
      --dtype "${DTYPE:-bfloat16}" --warmup-steps "${WARMUP:-5}" \
      --steps "${STEPS:-20}" --repeats "${REPEATS:-3}" --seed "${SEED:-0}" \
      --expected-dmuon-commit "${EXPECTED_DMUON_COMMIT:-4293e0e02501937e5b153f7daa018c790646047c}" \
      --native-kernel "${DMUON_NATIVE_KERNEL:-cute_sm80}" \
      "${DMUON_EXTRA_ARGS[@]}" --log "${LOG}" ;;
  dmuon_smoke)
    LOG="${LOG:-${REPO}/results/dmuon_correctness_smoke.jsonl}"
    DMUON_EXTRA_ARGS=()
    if [[ "${ALLOW_UNPINNED_DMUON:-0}" == "1" ]]; then DMUON_EXTRA_ARGS+=(--allow-unpinned-dmuon); fi
    exec "${TR[@]}" test/fsdp/bench_dmuon_compare.py \
      --system dmuon_matched --nodes "${MLP_WORKER_NUM}" --correctness-smoke \
      --allow-nonpaper-topology --seed "${SEED:-0}" \
      --smoke-atol "${ATOL:-5e-4}" --smoke-rtol "${RTOL:-5e-4}" \
      --expected-dmuon-commit "${EXPECTED_DMUON_COMMIT:-4293e0e02501937e5b153f7daa018c790646047c}" \
      "${DMUON_EXTRA_ARGS[@]}" --log "${LOG}" ;;
  *)
    echo "unknown EXP=${EXP} (use scaling | m2 | mem | m3 | m3check | m3real | ablation | check | optimizers | dmuon_compare | dmuon_smoke)"; exit 1 ;;
esac
