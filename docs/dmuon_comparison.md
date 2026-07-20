# MatrixFSDP and DMuon Comparison Record

This document records the paper comparison with DMuon. DMuon is treated as
concurrent work: both systems use whole-matrix owners under ZeRO-3, global
owner planning, block- or hook-local communication, and owner-local
Newton--Schulz (NS). The comparison is intended to measure the runtime designs,
not to claim priority over the shared owner-placement idea.

## Comparison scope

The benchmark runs each system in a separate distributed process because
importing DMuon patches FSDP2 globally.

| System | Matrix NS | Owner planning | Communication |
| --- | --- | --- | --- |
| `matrixfsdp` | PyTorch direct NS, default coefficients, 2 steps | role-greedy | block-local exact-segment P2P |
| `dmuon_matched` | direct NS, cuBLAS, PyTorch coefficients, 2 steps | LPT with optimizer cost | per-owner packed broadcast/reduce |
| `dmuon_native` | DMuon Gram NS, 5 steps, A100 `cute_sm80` kernel | LPT with optimizer cost | per-owner packed broadcast/reduce |

DMuon is pinned to version `0.2.0`, commit
`4293e0e02501937e5b153f7daa018c790646047c`. The runner rejects another commit
unless `ALLOW_UNPINNED_DMUON=1` is explicitly set for diagnostics. Unpinned
results must not enter the paper table.

The two paper endpoints use real process topologies rather than an HSDP sweep:

| Endpoint | Model | Shard span |
| --- | --- | --- |
| 1 node, 8 GPUs | 16 layers, approximately 3.2B parameters | 8 |
| 8 nodes, 64 GPUs | 128 layers, approximately 25.8B parameters | 64 |

Every run uses bf16, sequence length 4096, batch size 1, activation
checkpointing, and post-forward resharding. Every nonempty 2D parameter uses
Muon; non-2D parameters use AdamW. Each repetition has 5 warmup steps and 20
measured steps. The reported values are the median of 3 repetitions of max-rank
steady-state end-to-end latency and max-rank peak CUDA allocated memory. There
is no synchronization between phase timers inside a measured iteration.

## Correctness check

Before producing the performance table, run the fp32 smoke test. It compares a
one-step MatrixFSDP update with `dmuon_matched` under the same direct-NS
configuration. The default acceptance thresholds are `atol=5e-4` and
`rtol=5e-4`. `dmuon_native` is not expected to match direct NS numerically
because it intentionally uses a different NS formulation and kernel.

## Installation

Install DMuon in the same GPU job environment that supplies PyTorch and CUDA:

```bash
DMUON_SRC="${DMUON_SRC:-$HOME/src/dmuon}"
git clone https://github.com/X-Square-Robot/dmuon.git "$DMUON_SRC"
git -C "$DMUON_SRC" checkout 4293e0e02501937e5b153f7daa018c790646047c
python -m pip install --no-build-isolation -e "$DMUON_SRC[syrk]"
```

Install and run DMuon inside the same environment that supplies the PyTorch,
CUDA, and NCCL versions used by the MatrixFSDP endpoint.

## Running the comparison

First submit the correctness smoke test:

```bash
EXP=dmuon_smoke test/fsdp/launch_mlp.sh
```

Then submit these as three separate jobs under a 1-node allocation and again
under an 8-node allocation:

```bash
EXP=dmuon_compare SYSTEM=matrixfsdp test/fsdp/launch_mlp.sh
EXP=dmuon_compare SYSTEM=dmuon_matched test/fsdp/launch_mlp.sh
EXP=dmuon_compare SYSTEM=dmuon_native test/fsdp/launch_mlp.sh
```

Default logs are written to:

```text
results/dmuon_correctness_smoke.jsonl
results/dmuon_compare_1node_matrixfsdp.jsonl
results/dmuon_compare_1node_dmuon_matched.jsonl
results/dmuon_compare_1node_dmuon_native.jsonl
results/dmuon_compare_8node_matrixfsdp.jsonl
results/dmuon_compare_8node_dmuon_matched.jsonl
results/dmuon_compare_8node_dmuon_native.jsonl
```

If any system OOMs at 25.8B, rerun all three 8-node systems with `LAYERS=64`.
Results from different model sizes must never be compared.

## Producing the paper table

After all seven logs are complete, run:

```bash
python scripts/prepare_dmuon_comparison.py \
  results/dmuon_correctness_smoke.jsonl \
  results/dmuon_compare_1node_*.jsonl \
  results/dmuon_compare_8node_*.jsonl
```

The generator validates the topology, model and optimizer configuration,
software versions, DMuon commit and backend, routing coverage, three complete
repetitions, and the correctness smoke result. It then writes
`paper/dmuon_results.tex`, which `paper/matrixfsdp.tex` includes conditionally.
The generated discussion calls differences below 5% performance parity and
reports larger differences without attributing them to a particular collective
unless separate profiling supports that explanation.

## Paper claims and guardrails

- DMuon does not pad every rank to the largest owner bucket by default. Its
  default path uses per-owner packed broadcasts and reductions.
- DMuon and MatrixFSDP have the same asymptotic logical payload and are both
  subject to the block owner-imbalance factor `gamma_B`.
- The runtime boundary is the main design distinction: DMuon manages dedicated
  parameters outside ordinary FSDP2 using hooks and streams, while MatrixFSDP
  expresses the owner shape as an FSDP2/DTensor placement and reuses that
  metadata for optimizer routing, buffers, and checkpoint resharding.
- Do not claim that DMuon lacks prefetch, lifecycle management, checkpointing,
  HSDP, or tensor-parallel support.
- Differences between `dmuon_native` and `dmuon_matched` are optimizer-backend
  differences, not evidence about owner communication alone.

## Current status (2026-07-16)

- [x] Isolated benchmark runner implemented in
  `test/fsdp/bench_dmuon_compare.py`.
- [x] Launcher modes added in `test/fsdp/launch_mlp.sh`.
- [x] Strict result validator and LaTeX generator implemented in
  `scripts/prepare_dmuon_comparison.py`.
- [x] Paper positioning, bandwidth analysis, conditional table hook, related
  work, and DMuon citation added.
- [x] Local syntax, generator, and 10-page LaTeX layout checks passed.
- [ ] Install the pinned DMuon checkout in the GPU job environment.
- [ ] Run the fp32 correctness smoke test.
- [ ] Run all six 1-node and 8-node performance jobs.
- [ ] Generate `paper/dmuon_results.tex` and inspect the measured table.
- [ ] Recompile and visually verify the final 10-page paper.

No DMuon performance number has been inserted into the paper yet.
