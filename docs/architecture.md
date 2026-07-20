# MatrixFSDP Architecture

Top-level map of the package and how a training step flows through it. Each
subsystem has its own design doc with detailed diagrams:
[core](core_design.md), [planning](planning_design.md),
[runtime](runtime_design.md), [kernels](kernels_design.md),
[optim](optim_design.md), [checkpoint](checkpoint_design.md).

## Package layering

The data plane flows downward: the API wraps modules, planning decides the
layout once, and the runtime executes it every iteration through the kernels.
The optimizer wrapper and checkpoint layer attach to the runtime from the side.

```mermaid
flowchart TD
    API["api.py<br/>fully_shard / matrix_fully_shard"]
    POLICY["policy/<br/>wrap policies<br/>(which modules become units)"]
    CORE["core/<br/>ManagedParam, ShardPlan, LayoutSegment,<br/>DeviceMesh dims, RankTopology, MatrixShard"]
    PLANNING["planning/<br/>shard hints → auto planner →<br/>MatrixGroupLayout + validation"]
    RUNTIME["runtime/<br/>MatrixFSDPParamGroup units, MatrixFlatBuffer,<br/>MatrixFSDPScheduler, buffer pools"]
    KERNELS["kernels/<br/>custom collectives, impl resolution,<br/>optional native CUDA/NCCL extension"]
    OPTIM["optim/<br/>MatrixFSDPOptimizer wrapper,<br/>MixedMuonAdamWOptimizer, state managers"]
    CKPT["checkpoint/<br/>save_matrix_dcp / load_matrix_dcp,<br/>resharded load"]
    TOOLS["tools/<br/>runtime profile, planner report,<br/>comm bench (offline)"]

    API --> POLICY
    API --> PLANNING
    POLICY --> CORE
    PLANNING --> CORE
    API --> RUNTIME
    PLANNING -- "ShardPlan per unit" --> RUNTIME
    RUNTIME --> KERNELS
    KERNELS --> CORE
    OPTIM -- "drives finalize / step lifecycle" --> RUNTIME
    CKPT -- "reads/writes local shards + layout metadata" --> RUNTIME
    TOOLS -.-> RUNTIME
```

Cross-cutting runtime hardening (all in `runtime/`): `runtime_config`
(cross-rank env consistency check at scheduler init), `collective_ledger`
(per-step collective launch symmetry validation), `fail_fast` (abort the
process when a hook raises, instead of letting peers spin in NCCL).

## One training iteration

```mermaid
sequenceDiagram
    participant U as User loop
    participant Unit as MatrixFSDPParamGroup
    participant FB as MatrixFlatBuffer
    participant K as kernels (NCCL)
    participant S as Scheduler
    participant O as MatrixFSDPOptimizer

    U->>Unit: forward() — pre-forward hook
    Unit->>FB: start_all_gather_full_params()
    FB->>K: all-gather / owner broadcast (async)
    Unit->>S: on_pre_forward → forward prefetch next unit
    Note over Unit: compute with full params
    U->>Unit: post-forward hook
    Unit->>FB: clear_full_params(pending_backward_revival=True)
    Note over FB: storage shrunk in place,<br/>pinned for backward revival
    U->>Unit: loss.backward() — pre-backward unshard
    FB->>K: re-gather into the same storage
    Unit->>FB: collect_grad_bucket → copy-in plan
    FB->>K: reduce-scatter grads (async)
    S->>S: backward prefetch / pending-reduce budget
    U->>O: optimizer.step()
    O->>S: wait pending reduces, finalize units
    S->>S: validate collective ledger (debug)
    O->>O: inner optimizers step (Muon owner / AdamW shard)
```

## Design invariants

- **Layout is immutable.** Planning produces frozen `ShardPlan` /
  `LayoutSegment` tuples once; the runtime caches every structural derivation
  (copy-in plans, packed offsets, coalesced segments) keyed by them and only
  touches live tensors per iteration.
- **Storage identity is pinned across forward→backward.** With saved-tensor
  hooks off, backward revives autograd-saved param views by resizing the same
  storage back up; the full-param buffer must not migrate to the shared pool
  in that window (`FullParamStorageState.SHRUNK_PENDING_BACKWARD`).
- **Collective decisions are rank-symmetric.** Anything that changes
  whether/when a rank launches a collective must be a pure function of
  replicated state (layout, step counters, env config — validated identical at
  init), never of physical timing such as CUDA event completion.
- **Everything degrades gracefully.** Native CUDA kernels, topology-aware
  collectives, and fast copy-in paths all fall back to plain torch ops.
