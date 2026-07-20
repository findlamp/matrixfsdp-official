# core/ Design

`core/` holds the immutable vocabulary types shared by every other subsystem.
It depends only on torch; both `kernels/` and `runtime/` import it freely, so
nothing here may import upward.

```mermaid
flowchart LR
    subgraph layout.py
        LS["LayoutSegment<br/>(global_start, global_end, local_start)<br/>frozen + hashable"]
        SP["ShardPlan<br/>total_numel, shard_sizes,<br/>shard_offsets, rank_segments"]
        MGL["MatrixGroupLayout<br/>params → per-rank segments"]
    end
    subgraph managed_param.py
        MP["ManagedParam<br/>fqn, param, shape, dtype,<br/>numel, offset, end"]
        REG["ManagedParamRegistry<br/>fqn-indexed tuple"]
        HINT["ParamShardHint<br/>split granularity, block shape,<br/>optimizer role"]
    end
    subgraph mesh.py
        MESH["DataParallelMeshDims<br/>shard / replicate dim selection"]
    end
    subgraph topology.py
        TOPO["RankTopology<br/>islands, rank→island<br/>(parsed from env, memoized)"]
    end
    subgraph placement.py
        SHARD["MatrixShard<br/>per-param placement metadata"]
    end
    MISC["mixed_precision.py · state.py · torch_dtensor.py<br/>MP policy validation, sharded state, DTensor adapters"]

    MP --> MGL
    HINT --> MP
    LS --> SP
    LS --> MGL
    MGL -- "flattened per unit" --> SP
```

## Key conventions

- **Frozen dataclasses everywhere.** `LayoutSegment`, `ManagedParam`,
  `ShardPlan` contents are immutable and hashable. This is load-bearing: the
  runtime and kernels memoize structural plans (copy-in plans, rank-chunk
  validation, coalesced segments) keyed directly by these tuples.
- **Two coordinate systems.** A param lives at `[offset, end)` in the unit's
  flattened global space; a `LayoutSegment` maps a global interval to a rank's
  local shard offset (`local_start`). All copy-in/copy-out math is interval
  intersection between the two.
- **`ParamShardHint` is the planning contract.** Hint rules (MoE experts,
  Muon 2D matrices, embeddings, norms/biases) are attached per param in
  `core`, consumed by `planning/`, and surface at runtime as owner roles.
- **`topology_from_env` is memoized by raw env strings** so per-collective
  resolution stays cheap while env mutations in tests still take effect.
