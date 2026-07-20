# checkpoint/ Design

`checkpoint/` persists MatrixFSDP shard state through PyTorch DCP. Tensor
payloads go through `dcp.save/load`; layout metadata travels separately as a
single global `.pt` written by rank 0, so a load can detect and bridge layout
changes (resharded load).

```mermaid
flowchart TD
    APIPUB["_api.py<br/>matrix_get/set_state_dict,<br/>optional state_dict monkeypatch"]
    SD["state_dict.py<br/>matrix_state_dict ⇄ load_matrix_state_dict<br/>(local shards keyed by global offsets)"]
    DCPU["_dcp_utils.py<br/>tensor keys, metadata gather,<br/>dedup-replicates payload rank"]
    META["_metadata.py<br/>per-rank layout + param metadata +<br/>shard hints serialization"]
    OPTU["_optimizer_utils.py<br/>param_group validation,<br/>reshard remapping"]
    DCP["torch.distributed.checkpoint"]
    FB["runtime MatrixFlatBuffer<br/>(local shards, layout)"]

    APIPUB --> SD
    SD --> FB
    SD --> META
    DCPU --> DCP
    DCPU --> META
    APIPUB --> OPTU
```

## Save path

```mermaid
flowchart LR
    A["save_matrix_dcp(module, ckpt_id, optimizer)"]
    B["extract per-rank tensors<br/>from MatrixFlatBuffer<br/>+ optimizer state views"]
    C["build per-rank metadata:<br/>rank_segments, param segments,<br/>owners, shard hints"]
    D["all-gather metadata →<br/>rank 0 saves global metadata.pt"]
    E["dcp.save(tensor_state)<br/>keys: {payload_rank}.unit_{i}.{param}"]
    A --> B --> C --> D --> E
```

## Load path

```mermaid
flowchart TD
    L["load_matrix_dcp(module, ckpt_id)"]
    M["load global metadata<br/>(legacy per-rank sidecar fallback)"]
    Q{"saved layout ==<br/>current layout?"}
    SAME["build DCP keys for this rank's segments<br/>→ dcp.load → fill local shards"]
    RESHARD["allow_reshard=True:<br/>gather all ranks' saved metadata,<br/>reconstruct global tensors,<br/>re-slice by current rank_segments,<br/>remap optimizer param refs"]

    L --> M --> Q
    Q -- yes --> SAME
    Q -- no --> RESHARD
```

## Conventions

- **State dict keys are layout-independent**: tensors are addressed by param
  fqn + global offsets, so the same checkpoint loads under a different world
  size or planner via the reshard branch.
- **Metadata is decoupled from payloads**: changing layout metadata never
  invalidates DCP tensor files; the global metadata file is the source of
  truth for what each payload rank holds.
- **Dedup replicates**: under HSDP replication only one representative rank
  saves each shard; load broadcasts to replicas.
- Optimizer state rides the same machinery via the flat-buffer-shaped views
  from `optim/state.py`.
