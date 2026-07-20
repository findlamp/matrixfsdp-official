# M1 — Strong-baseline experiment (the #1 reviewer de-risk)

**Goal.** Show owner-Muon's optimizer-step / end-to-end win survives against a *tuned* FSDP2-Muon,
not just stock `torch.optim.Muon`. Fills paper Table 1 (speedup) and Table 2 (memory vs ZeRO-1).
Honest either way: if the margin vs tuned is large → headline; if it shrinks to ~1.1× → reframe the
contribution as "communication-free + ZeRO-3 memory + simplicity," and let M2 (multi-node) carry the
speed story.

## Systems compared

| id | what | status | how |
|---|---|---|---|
| **B0 naive** | stock `torch.optim.Muon` over FSDP2 `Shard(0)` DTensors (implicit per-param gather every step) | **exists** | bench mode `fsdp2 --optimizer muon` |
| **B1 tuned** | gather-once-per-matrix + **local** Newton-Schulz (collectives factored out of NS) | **DONE** — bench mode `fsdp2_muon_tuned` (`TunedFSDP2MuonAdamW`), CPU-correctness-verified (loss diff 2.3e-6 vs stock). Further tuning (rank-conditional NS, batched coalesced gather) optional. | mode `fsdp2_muon_tuned` |
| **SUT** | MatrixFSDP owner-Muon | exists | mode `matrix_owner_muon_role_greedy_custom_collective` |
| **B2 full replication** (memory table only) | full parameters resident, matching the ZeRO-1 memory regime required by owner placement outside ZeRO-3 | **exists** | benchmark mode `eager`; use only as the full-residency memory comparator |

The headline speedup in Table 1 is **SUT vs B1** (B0 shown too, labeled naive). B2 is only for the
memory table — the answer to "why not just use ZeRO-1 Muon?".

## B1 (tuned FSDP2-Muon) — implementation spec

Cheapest credible version = **batched rank-conditional NS** (this is what DistMuon / the main-horse
catalog do; mirror it so the baseline is non-strawman):
1. Collect all 2D Muon params (DTensors, `Shard(0)`). Round-robin assign each matrix to an owner rank.
2. Each rank, for the matrices it owns: issue **one batched `all_gather_into_tensor`** (stack/pad, or
   per-matrix calls inside one `_coalescing_manager` / NCCL group) to reconstruct the full grads.
3. Run Newton-Schulz on each owned full matrix (NS parallelized across ranks, not replicated).
4. **Batched broadcast/scatter** the updates back to all shards (again one NCCL group).
5. Overlap: prefetch the gather of matrix `i+1` while NS runs on matrix `i` (separate stream).

Two delivery options:
- **(A) In-bench mode** `fsdp2_muon_tuned` in `test/fsdp/bench_fsdp2_compare.py` (add to `_prepare_mode`
  + argparse choices). Pros: same harness, same timing/memory instrumentation, apples-to-apples. Cons:
  must write the batched-rank-conditional optimizer (~150 LoC). **Recommended.**
- **(B) External** `samsja/muon_fsdp_2` (already does "gather-scatter instead of all_gather"): run it
  separately, normalize the timing methodology. Pros: less code. Cons: methodology drift, harder
  apples-to-apples.

Smoke-test B1 on 2-rank CPU gloo (correctness vs eager Muon, like existing owner-Muon tests) before
trusting GPU timings.

## Configs (reuse the headline sweep)

- model `transformer_split_qkv`, unit `block`, dtype `bfloat16`, `--activation-checkpoint`, `--optimizer muon`.
- **seq sweep**: 32L hidden4096 inter16384 32heads, seq ∈ {1024, 2048, 4096, 8192, 16384}, batch 1.
- **batch sweep**: same, seq 4096, batch ∈ {1, 2, 4, 8}.
- **bigger model**: 40L hidden5120 inter20480 40heads seq4096 batch1.
- world-size 8 (single node, 8×A100-SXM4-80GB), `CUDA_VISIBLE_DEVICES=0..7`.

## Metrics & methodology

- `--phase-timing` → opt-step / fwd / bwd / total ms (cross-rank MAX). **A-B-(...)-A-B interleaved ≥4
  rounds**; report mean + spread (box noise; we saw <0.6% on NVLink).
- `--memory-trace --memory-by-rank` → per-rank peak + balance; and B2-vs-SUT peak parameter memory.
- locked GPU clocks if possible (`nvidia-smi -lgc`) so numbers are committable artifacts.
- Guards: wrap every run in `timeout`; `MATRIX_FSDP_ABORT_ON_HOOK_ERROR=1`; for scheduling-sensitive
  runs `MATRIX_FSDP_COLLECTIVE_LEDGER=1`; on hang, `py-spy dump` the worker PIDs.

## Success criteria / interpretation

- SUT opt-step **≥1.5×** vs B1 → strong, headline-worthy.
- SUT opt-step **~1.1–1.3×** vs B1 → speed is modest; pivot headline to memory (Table 2) + multi-node
  (M2) + exactness/simplicity. Still publishable, different emphasis.
- SUT fwd/bwd within noise of B0/B1 → confirms the ragged P2P/uneven collectives hold parity (C5).
- B2 (ZeRO-1) peak param mem ≫ SUT at matched opt-step → the core "best of both" claim (Table 2).

## Operations

- Run in the same pinned PyTorch/CUDA environment used by the other paper
  experiments and record the software versions in the result log.
- Check GPU availability and topology before starting.
- Use a persistent job allocation for long runs so a client disconnect does
  not terminate the benchmark.
