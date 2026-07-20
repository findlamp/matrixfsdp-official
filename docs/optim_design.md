# optim/ Design

`optim/` wraps ordinary torch optimizers with MatrixFSDP lifecycle handling.
The wrapper guarantees that by the time the inner optimizer runs, every unit's
grads are reduced into optimizer-visible shard views.

```mermaid
flowchart TD
    CFG["configure_optimizer(module, 'adamw'|'sgd'|'muon'|mixed)"]
    WRAP["wrapper.py — MatrixFSDPOptimizer<br/>step/zero_grad lifecycle driver,<br/>owns the MatrixFSDPScheduler"]
    MIXED["MixedMuonAdamWOptimizer<br/>routes params by planning role"]
    MUON["torch.optim.Muon<br/>(owner-rank whole matrices)"]
    ADAMW["torch.optim.AdamW<br/>(sharded 1D/leftover params)"]
    STATE["state.py / adamw_state.py<br/>optimizer-state ⇄ flat-buffer views,<br/>flat AdamW state init (cached)"]

    CFG --> WRAP
    CFG --> MIXED
    MIXED --> MUON
    MIXED --> ADAMW
    WRAP --> STATE
    MIXED -- "wrapped by" --> WRAP
```

## step() sequence

```mermaid
sequenceDiagram
    participant U as user
    participant W as MatrixFSDPOptimizer
    participant S as Scheduler
    participant Units as units
    participant Inner as Muon / AdamW

    U->>W: step()
    W->>Units: raise if no_sync active
    W->>S: wait_pending_backward_reduce()
    loop每个 unit
        W->>Units: finalize_backward() / discard unused prefetch
        W->>Units: assert_optimizer_ready()
    end
    W->>S: finish_backward_iteration()
    Note over S: collective ledger validation (debug),<br/>prefetch bookkeeping reset
    W->>Inner: muon.step() then adamw.step()
    W->>S: record_post_optimizer_event(), maybe trim CUDA cache
```

## Muon owner routing

Planning marks 2D matrices with an owner rank whose shard contains the whole
matrix. `MixedMuonAdamWOptimizer` splits the param set by that role:

- **Owner-Muon params**: the owner rank runs Newton–Schulz directly on its
  local shard view — no gather, which is where the 1.4–2.5× optimizer-step
  speedup over FSDP2+Muon comes from. Non-owner ranks hold no slice of these
  matrices.
- **Everything else** (1D params, embeddings, leftovers): standard sharded
  AdamW on local shard views.

## State management

- `state.py` (`MatrixFSDPOptimizerStateManager`) maps optimizer state tensors
  onto flat-buffer-shaped local views for checkpointing (used by
  `checkpoint/_optimizer_utils`).
- `adamw_state.py` pre-initializes AdamW state as views into per-device flat
  buffers so allocation shapes match across ranks. The param→view layout is
  cached by flat-buffer identity and the whole pass short-circuits once every
  param has state (it runs inside `step()`).
- `param_groups` / `state` properties on the mixed optimizer merge the inner
  optimizers' views; `add_param_group` is unsupported by design.
