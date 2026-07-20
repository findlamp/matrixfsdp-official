# Static and Elastic Param Buffer Design

Last updated: 2026-06-13

This note records how parameter communication buffers are split in the MatrixFSDP
runtime. The goal is to keep symmetric FSDP2-like communication simple and fast
while leaving asymmetric matrix-owner and owner-segment layouts room to evolve
toward a DeepEP-like backend (see `deepep_v2_gap_analysis.md`).

## Naming

Three distinct concepts, each with a concrete type today:

- `MatrixFlatBuffer` (`runtime/flat_buffer.py`): owns parameter lifecycle and
  tensor views (the local shard, the transient full buffer, `param.data`/`param.grad`
  views, and the lifecycle state machine).
- `StaticParamBuffer` (`runtime/static_param_buffer.py`): describes and plans
  static, symmetric parameter communication.
- `ElasticParamBuffer` (`runtime/elastic_param_buffer.py`): describes and plans
  elastic, asymmetric / owner-based parameter communication.

For transient scratch tensors, use `CommWorkspaceCache` (`runtime/workspace_cache.py`),
not a "param buffer". `ElasticParamBufferWorkspace` / `ElasticParamBufferWorkspaceLease`
remain as back-compat aliases of `CommWorkspaceCache` / `CommWorkspaceLease`.

`StaticParamBuffer` does not mean parameters are immutable. It means the
communication layout is static: rank chunks have a fixed equal or padded-equal
shape and can use regular FSDP2-style collectives. `ElasticParamBuffer` means the
communication layout can be uneven or owner-based: rank payloads, owner
assignments, or segment metadata may differ across ranks.

## Component structure (as shipped)

`MatrixFlatBuffer` is the lifecycle shell and **holds both** comm-buffer objects
at once — it does not swap between an abstract interface. They are constructed
together in `MatrixFlatBuffer.__init__` (`flat_buffer.py:229` and `:236`), each
wrapping a frozen `*Layout` built from the same plan:

```text
MatrixFSDPParamGroup
  └── MatrixFlatBuffer                       # lifecycle + tensor views
        ├── local_shard / full_buffer
        ├── param.data / param.grad views
        ├── full_param_storage_state         # SHARDED ↔ UNSHARDED ↔ pending-backward
        ├── static_param_buffer  : StaticParamBuffer(StaticParamBufferLayout)
        └── elastic_param_buffer : ElasticParamBuffer(ElasticParamBufferLayout)
              └── CommWorkspaceCache          # reusable scratch tensors
```

The flat buffer owns lifecycle and views; the two param buffers own layout metrics
and communication planning for their respective regimes.

### MatrixFlatBuffer (lifecycle)

Owns the parameter-lifecycle surface, including:

- local parameter shard storage and the transient full-parameter storage;
- `param.data` transitions between local-shard and full-buffer views;
- local grad shard exposure and grad-bucket packing;
- autograd/lifecycle bookkeeping (`full_param_storage_state`, the
  storage-identity invariant — see `runtime_design.md`);
- optimizer-visible parameter views.

Param all-gather and grad reduce are driven through flat-buffer methods —
`start_all_gather_full_params` / `finish_all_gather_full_params` /
`use_full_param_buffer` for unshard, and `prepare_grad_bucket` /
`collect_grad_bucket` / `start_reduce_grad_bucket_to_local_shard` for reduce. The
flat buffer chooses the concrete collective strategy (equal all-gather vs.
owner-segment collectives vs. owner broadcast) from cached, replicated predicates
(`_should_use_owner_segment_collectives_cache`, `_can_owner_broadcast_full_params_cache`,
`_packed_rank_shards_full_order_cache`), consulting the two param buffers'
layouts to decide.

### StaticParamBuffer (symmetric communication)

Plans symmetric or padded-symmetric communication: contiguous-even shard,
FSDP2-like flat bucket, equal `all_gather_into_tensor` / `reduce_scatter_tensor`,
and padded rank chunks when padding waste is acceptable. This is the default path
for AdamW/SGD-style dense FSDP behavior. `StaticParamBufferLayout` exposes the
metrics used to gate the fast path (`rank_chunk_fast_path`,
`packed_rank_shards_are_full_tensor_order`, padding-waste ratios); the buffer
exposes `workspace_plan(...)`, `communication_summary(...)`, and
`effective_param_gather_backend(...)`.

### ElasticParamBuffer (asymmetric communication)

Plans asymmetric communication: matrix-owner (Muon) and whole-parameter owner
layouts, block/expert-owner metadata, unequal rank payloads, and owner-segment
allgatherv/reduce-scatterv with custom p2p/grouped-sendrecv/native owner
collectives. `ElasticParamBufferLayout` adds owner-imbalance/segment metrics on
top of the shared layout properties. The buffer manages reusable and persistent
rank-chunk workspaces (`acquire_rank_chunk_workspace`,
`acquire_persistent_rank_chunk_workspace`, `persistent_workspace_stats`) and
exposes the same `workspace_plan` / `communication_summary` /
`effective_param_gather_backend` surface as the static buffer.

This path is used only when the planner output cannot be expressed as a static
equal or padded-equal collective without losing the intended optimizer or
ownership semantics. Owner semantics override static convenience: a matrix-owner
Muon layout stays elastic even if its bytes could be padded into an equal
collective, because the optimizer depends on whole-matrix ownership.

### CommWorkspaceCache

A scratch tensor cache only — not parameter storage. It offers
`acquire(reference, numel)` / `release(lease)`, per-`(device, dtype, numel)` reuse,
acquire/reuse/allocate counters, and a max-cached-entries-per-key bound. The
flat buffer's `set_elastic_workspace_cache_limit(...)` tunes it. Both buffer
types may use a workspace cache, but neither exposes scratch tensors as parameter
storage.

## Layout → buffer mapping

| Layout or training path | Communication regime |
| --- | --- |
| Contiguous even shard | static |
| Padded equal chunk | static |
| FSDP2-like flat bucket | static |
| AdamW/SGD dense sharding | static |
| Matrix-owner Muon | elastic |
| Whole-parameter owner | elastic |
| Expert-owner metadata | elastic |
| Block-wise asymmetric owner layout | elastic |
| Custom allgatherv/reduce-scatterv backend | elastic |

## Current state

The split described above is in place:

- The scratch cache is `CommWorkspaceCache` (the old `ElasticParamBufferWorkspace`
  name survives only as an alias).
- Symmetric vs. asymmetric communication planning is separated into
  `StaticParamBuffer` and `ElasticParamBuffer`, each behind a frozen `*Layout`.
- `MatrixFlatBuffer` composes both and routes param gather / grad reduce through
  its own methods, keeping ownership of lifecycle and param views while delegating
  layout metrics and workspace planning to the comm buffers.

## Remaining direction

Backend evolution happens on the elastic path only, so the static AdamW/FSDP2
path stays clean while the asymmetric Muon path becomes more aggressive:

- persistent owner-segment workspaces with high-water accounting;
- coarser grouped-chunk fast paths to cut small-message overhead;
- topology-aware direct/hybrid owner-segment movement;
- NCCL-GIN/NVSHMEM-like backend experiments;
- finer kernel/wait/copy timing splits.

These are tracked in detail in `deepep_v2_gap_analysis.md`.

## Design principle

Let the planner describe the layout, let the comm buffers describe the
communication regime, and let the flat buffer keep ownership of parameter
lifecycle and view transitions:

```text
MatrixFlatBuffer   = lifecycle and views
StaticParamBuffer  = symmetric FSDP2-like communication
ElasticParamBuffer = asymmetric owner-segment communication
CommWorkspaceCache = reusable scratch tensors
```
