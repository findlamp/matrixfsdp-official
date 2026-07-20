# runtime/ Design

`runtime/` executes the planned layout on every iteration. One
`MatrixFSDPParamGroup` (unit) per wrapped module, each owning a
`MatrixFlatBuffer`; one `MatrixFSDPScheduler` per process coordinating across
units.

## Component graph

```mermaid
flowchart TD
    UNIT["fsdp_unit.py — MatrixFSDPParamGroup<br/>module hooks, lifecycle state machine,<br/>grad accumulation, no_sync"]
    FB["flat_buffer.py — MatrixFlatBuffer<br/>local_shard ⇄ full_buffer,<br/>param data views, grad buckets,<br/>dtype casts"]
    SCHED["scheduler.py — MatrixFSDPScheduler<br/>forward/backward prefetch windows,<br/>pending-reduce limits, buffer budgets"]
    GB["grad_bucket.py<br/>copy-in plans: flat_cat / chunk_cat /<br/>owner_cat / compact owner / generic"]
    COLL["collectives.py<br/>async all-gather / reduce-scatter /<br/>owner broadcast handles"]
    POOL["buffer_pool.py — FullParamBufferPool<br/>elastic/static param buffers,<br/>workspace caches"]
    LEDGER["collective_ledger.py<br/>cross-rank launch symmetry check"]
    CFG["runtime_config.py<br/>env snapshot + init consistency check"]
    FF["fail_fast.py<br/>abort process on hook error"]

    UNIT --> FB
    UNIT <--> SCHED
    FB --> GB
    FB --> COLL
    FB --> POOL
    SCHED --> POOL
    SCHED --> LEDGER
    SCHED --> CFG
    UNIT --> FF
    COLL -- "impl dispatch" --> KERNELS["kernels/"]
```

## Unit lifecycle (per iteration)

```mermaid
stateDiagram-v2
    [*] --> SHARDED
    SHARDED --> UNSHARDED: pre-forward hook<br/>all-gather full params
    UNSHARDED --> FORWARD_RESHARDED: post-forward hook<br/>(reshard_after_forward,<br/>backward pending)
    UNSHARDED --> SHARDED: post-forward, no backward<br/>(eval / no_grad)
    FORWARD_RESHARDED --> UNSHARDED: pre-backward unshard<br/>(revival re-gather)
    UNSHARDED --> SHARDED: post-backward<br/>grads reduced, full params cleared
```

## Full-param storage states (the pinning invariant)

With saved-tensor hooks off (default), backward revives autograd-saved param
views by resizing the **same storage** back up. Between post-forward reshard
and pre-backward unshard the storage identity is pinned: it must never reach
the shared `FullParamBufferPool`, because identically-shaped units share one
pool key and would overwrite or zero-resize it (symptom: `setStorage ...
storage size 0`, or a NCCL hang when the crashed rank's peers keep waiting).

```mermaid
stateDiagram-v2
    [*] --> RELEASED
    RELEASED --> FULL: all-gather<br/>(acquire from pool or alloc)
    FULL --> SHRUNK_PENDING_BACKWARD: clear_full_params(<br/>pending_backward_revival=True)<br/>resize_(0) in place, PINNED
    SHRUNK_PENDING_BACKWARD --> FULL: pre-backward unshard<br/>resize back + re-gather
    FULL --> SHRUNK: post-backward shrink<br/>(tensor kept for realloc reuse)
    SHRUNK --> FULL: next forward
    FULL --> RELEASED: full clear →<br/>pool release allowed
    SHRUNK_PENDING_BACKWARD --> RELEASED: full clear —<br/>guard refuses pool, storage dropped
```

`_release_full_buffer_if_inactive` enforces the pin centrally: any release
path hitting `SHRUNK_PENDING_BACKWARD` is refused, regardless of caller.

## Backward grad path

```mermaid
flowchart LR
    GRADS["param.grad per param<br/>(autograd)"]
    BUCKET["collect_grad_bucket<br/>MatrixGradBucket"]
    PLAN["structural copy-in plan<br/>(cached by bucket layout):<br/>flat_cat | chunk_cat | owner_cat |<br/>compact owner | generic"]
    PACKED["packed rank chunks<br/>(workspace lease)"]
    RS["async reduce-scatter /<br/>owner segment reduce"]
    LOCAL["local_grad_shard →<br/>optimizer-visible views"]

    GRADS --> BUCKET --> PLAN --> PACKED --> RS --> LOCAL
```

Zero-copy variant: when compute/reduce dtypes allow, grads are written
directly into the packed layout during backward (`prepare_grad_bucket`) and
the copy-in stage disappears.

## Cross-rank symmetry tooling

Collective-launch decisions must be pure functions of replicated state. Two
debug nets catch violations: the env snapshot comparison at scheduler init
(`runtime_config`), and the per-step collective ledger
(`MATRIX_FSDP_COLLECTIVE_LEDGER=1`) which raises on the first divergent launch
instead of letting NCCL hang. `MATRIX_FSDP_ABORT_ON_HOOK_ERROR=1` converts a
mid-step rank failure into an immediate process exit so launchers tear the job
down. The supported flag combinations are pinned by
`test/fsdp/test_runtime_profiles.py`.
