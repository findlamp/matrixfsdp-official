# planning/ Design

`planning/` runs once at `fully_shard(...)` time and decides the entire
parameter layout: which params group into which unit, how each unit's flat
space splits into per-rank segments, and which rank owns each Muon matrix.
Its output is immutable; the runtime never re-plans.

```mermaid
flowchart TD
    PARAMS["ManagedParam[] (from core)"]
    HINTS["shard_hint.py<br/>rule chain: MoE experts, router,<br/>Muon 2D, embedding, norm/bias"]
    CAND["auto_planner.py<br/>candidate strategies:<br/>balanced · muon_shard_aware ·<br/>muon_zero_copy · min_comm · ..."]
    BASE["planner.py<br/>base planners:<br/>parameter_boundary · fsdp2_chunk ·<br/>ordered/load_balanced matrix_owner_tail ·<br/>expert_owner_tail · hinted_ordered_group"]
    EVAL["planner_eval.py<br/>evaluate_group_planner →<br/>PlannerResult(layout, cost breakdown,<br/>memory/comm/optimizer estimates)"]
    PICK["select_best_group_planner<br/>weighted cost comparison"]
    VAL["layout_validator.py<br/>runtime compatibility:<br/>matrix_shard / segment_runtime /<br/>flat_reorder"]
    OUT["MatrixGroupLayout → ShardPlan per unit<br/>(consumed by runtime)"]

    PARAMS --> HINTS
    HINTS -- "ParamShardHint per param" --> CAND
    CAND -- "wraps" --> BASE
    CAND --> EVAL
    EVAL --> PICK
    PICK --> VAL
    VAL --> OUT
```

## How the auto planner chooses

1. `default_auto_group_planner_candidates()` builds a candidate list, each
   pairing a base planner from `planner.py` with strategy-specific options
   (owner assignment `role_greedy` vs `scope_greedy`, rank rotation for
   load balance, look-ahead over upcoming groups).
2. `planner_eval.compare_group_planners()` scores every candidate with a
   weighted cost breakdown (15+ terms: comm volume, padding waste, owner
   imbalance, optimizer-state locality, ...).
3. The cheapest compatible candidate wins; `layout_validator` then classifies
   the layout into the runtime mode it requires and flags hint violations.

## Contracts with neighbors

- **Input**: `ManagedParam` + `ParamShardHint` (core), optional `RankTopology`.
- **Output**: `MatrixGroupLayout` whose per-unit flattening becomes the
  runtime's `ShardPlan` (`total_numel`, `shard_sizes`, `rank_segments`).
- **Owner semantics**: a "matrix owner" rank holds a whole 2D param within its
  shard so the Muon optimizer can run Newton-Schulz without gathering; the
  runtime's owner-segment collectives and the optimizer's role routing both
  key off this planning decision.
- Offline analysis of planning decisions lives in `tools/planner_report.py`.
