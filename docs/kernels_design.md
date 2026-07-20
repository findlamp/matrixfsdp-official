# kernels/ Design

`kernels/` owns the collective implementations beneath `runtime/collectives`.
It may import `core/` but never `runtime/` (env-flag caching is mirrored
locally for this reason). Everything has a pure-torch fallback; the native
CUDA/NCCL extension is optional.

```mermaid
flowchart TD
    RC["runtime/collectives.py<br/>(async handle layer)"]
    CC["custom_collectives.py<br/>all_gatherv / reduce_scatterv over<br/>rank segments, impl resolution"]
    SF["segment_fusion.py<br/>coalesce_rank_segments<br/>(precomputed, reused)"]
    NATIVE["native.py → _matrix_fsdp_cuda<br/>batched copy kernels,<br/>NCCL group sendrecv lanes"]
    GIN["gin/ — experimental RMA/NCCL<br/>device-API probes"]

    RC --> CC
    CC --> SF
    CC --> NATIVE
    CC -.-> GIN
    NATIVE -- "unavailable → torch fallback" --> CC
```

## All-gatherv impl resolution

Resolved per launch (memoized: layout checks via `lru_cache` on the immutable
segments tuple, env flags via raw-string-keyed caches):

```mermaid
flowchart TD
    START["resolve_custom_allgatherv_impl(rank_segments)"]
    ENVSET{"MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL<br/>explicitly set?"}
    TOPO{"topology configured AND<br/>layout is simple rank chunks?"}
    NATIVEOK{"auto native sendrecv enabled AND<br/>native kernel available AND<br/>rank-chunk layout?"}
    H["topology_hierarchical<br/>(island-relay broadcast)"]
    N["native_sendrecv<br/>(fused NCCL group launch)"]
    U["uneven_all_gather<br/>(plain torch fallback)"]

    START --> ENVSET
    ENVSET -- yes --> EXPL["use that impl"]
    ENVSET -- "auto" --> TOPO
    TOPO -- yes --> H
    TOPO -- no --> NATIVEOK
    NATIVEOK -- yes --> N
    NATIVEOK -- no --> U
```

The reduce-scatter side mirrors this
(`MATRIX_FSDP_CUSTOM_REDUCE_SCATTERV_IMPL`), and owner-segment prefetch
eligibility (`custom_allgatherv_allows_owner_prefetch`) is derived from the
same resolution so the scheduler and the kernels never disagree.

## Conventions

- **Hot-path metadata is precomputed.** Coalesced segments come in from the
  caller (`coalesced_rank_segments` parameter) rather than being recomputed;
  rank-chunk validation (`_rank_chunk_shard_sizes`) is memoized on the
  segments tuple.
- **One NCCL group launch per logical collective** where possible: owner
  broadcasts/reduces batch their per-segment sends inside a single coalescing
  context.
- **Impl choice must be rank-symmetric**: it depends only on env config
  (validated identical across ranks at scheduler init) and the immutable
  layout — never on local runtime state.
- Native kernel availability is probed once (`native_kernel_status()`);
  `MATRIX_FSDP_DISABLE_NATIVE_KERNELS=1` forces the torch fallbacks.
