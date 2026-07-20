<div align="center">

# MatrixFSDP

**Communication-Free Matrix Optimizers under ZeRO-3 Parameter Sharding**

[![Paper](https://img.shields.io/badge/arXiv-2607.05895-b31b1b.svg)](https://arxiv.org/abs/2607.05895)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

[Paper](https://arxiv.org/abs/2607.05895) |
[Quick Start](#quick-start) |
[Documentation](#documentation) |
[Results](#results) |
[Citation](#citation)

</div>

MatrixFSDP is a PyTorch distributed-training runtime for matrix-aware
optimizers under ZeRO-3 parameter sharding. Matrix optimizers such as Muon need
the complete 2D gradient for each weight, while conventional FSDP2 layouts give
the optimizer an equal shard of every parameter. Existing integrations
therefore reconstruct matrices after backward or keep full parameters resident.

MatrixFSDP changes the ZeRO-3 placement instead. Each 2D matrix is stored whole
on one data-parallel owner rank, while other ranks hold empty shards for that
matrix. The normal backward reduction delivers the complete gradient to its
owner, where Muon runs locally. This removes matrix communication from the
optimizer step without giving up ZeRO-3-scale parameter memory.

> [!IMPORTANT]
> "Communication-free" refers to the matrix optimizer step. Forward and
> backward still materialize, reduce, and reshard parameters as required by
> FSDP.

## Why MatrixFSDP?

```mermaid
flowchart LR
    subgraph Equal["Conventional equal-sharded integration"]
        A1["Sharded matrix gradient"] --> A2["Reconstruct full matrix"]
        A2 --> A3["Matrix optimizer"]
        A3 --> A4["Redistribute update"]
    end

    subgraph Owner["MatrixFSDP owner placement"]
        B1["Backward reduction"] --> B2["Full gradient at owner"]
        B2 --> B3["Local matrix optimizer"]
        B3 --> B4["No optimizer-step matrix collective"]
    end
```

The runtime provides the pieces needed to make this uneven placement practical:

- **Owner-shaped ZeRO-3 shards.** `MatrixShard` represents whole matrices on
  owner ranks and empty shards elsewhere while preserving a DTensor-compatible
  placement model.
- **Communication-free Muon steps.** Backward places the complete matrix
  gradient at its owner, so Newton-Schulz runs locally without a post-backward
  gather or update redistribution.
- **Global balance planning.** The planner assigns matrix and non-matrix tail
  roles across the model to balance resident bytes and optimizer work.
- **Block-local exact-segment communication.** Deterministic owner-segment P2P
  collectives move only nonempty payloads, without padding every rank to the
  largest owner shard.
- **FSDP-style overlap and lifecycle management.** Block-level materialization,
  forward/backward prefetch, resharding, buffer pinning, and autograd storage
  revival share one runtime schedule.
- **Mixed optimizer routing.** Matrix parameters use Muon; embeddings,
  normalization parameters, biases, and other non-2D tensors remain on AdamW.
- **Checkpoint portability.** Distributed Checkpoint save/load preserves owner
  metadata and supports resharding across data-parallel world sizes.
- **DP and HSDP integration.** Named `DeviceMesh` dimensions select shard and
  optional replicate groups. Parameters owned by TP or EP can be excluded from
  MatrixFSDP management.

## Results

The table below summarizes the weak-scaling experiment from the
[paper](https://arxiv.org/abs/2607.05895). Each node contains 8 NVIDIA
A100-SXM4-80GB GPUs. Model depth grows with shard span so per-rank model work
remains approximately constant.

| Nodes | GPUs | Model | Stock FSDP2-Muon optimizer | MatrixFSDP optimizer | Optimizer speedup | End-to-end speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 3.2B | 367 ms | 87 ms | 4.2x | 1.37x |
| 2 | 16 | 6.4B | 1,285 ms | 89 ms | 14.5x | 1.75x |
| 4 | 32 | 12.9B | 3,079 ms | 91 ms | 34.0x | 2.15x |
| 8 | 64 | 25.8B | 5,064 ms | 93 ms | 54.6x | 2.01x |

On 64 GPUs, MatrixFSDP uses 6.3 GB/rank of peak parameter memory for the
14B-class model and 10.0 GB/rank for the 32B-class model. The full-parameter
resident owner regime exceeds an 80 GB GPU at 14B and above.

These numbers use BF16 training, sequence length 4096, activation
checkpointing, 2 Newton-Schulz steps, and mixed Muon/AdamW routing. See the
paper for the complete methodology, baselines, correctness checks, and
limitations.

## Requirements

- Python 3.11 or newer
- PyTorch 2.10 or newer
- CUDA and NCCL for distributed GPU training
- Linux for the supported multi-GPU runtime path

## Installation

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/findlamp/matrixfsdp-official.git
cd matrixfsdp-official
python -m pip install -r requirements.txt
python -m pip install -e .
```

The Python implementation is the default path. Build the optional CUDA
collective extension with:

```bash
PYTHON=python scripts/build_cuda_kernels.sh
```

## Quick Start

Create the `DeviceMesh`, shard the model, and then create the optimizer. The
optimizer must be constructed after `fully_shard(...)` so it sees the local
owner-shaped parameter views.

```python
import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from matrix_fsdp import (
    DataParallelMeshDims,
    configure_optimizer,
    fully_shard,
)


dist.init_process_group("nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)

world_size = dist.get_world_size()
mesh = DeviceMesh(
    "cuda",
    torch.arange(world_size),
    mesh_dim_names=("dp_shard",),
)

model = build_model().to(device=device, dtype=torch.bfloat16)
model = fully_shard(
    model,
    mesh=mesh,
    dp_mesh_dims=DataParallelMeshDims(shard="dp_shard"),
    optimizer_policy="mixed_muon_adamw",
)

optimizer = configure_optimizer(
    model,
    "mixed_muon_adamw",
    lr=3e-4,
    weight_decay=0.01,
    muon_momentum=0.5,
    muon_ns_steps=2,
    muon_adjust_lr_fn="match_rms_adamw",
)

for input_ids, labels in train_loader:
    loss = model(input_ids, labels)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
```

Launch the script with `torchrun`:

```bash
torchrun --standalone --nproc_per_node=8 train.py
```

For transformer-block wrapping, HSDP meshes, mixed precision, activation
checkpointing, MoE ownership boundaries, and distributed checkpointing, see
the [tutorial](docs/tutorial.md).

## Public API

Most integrations need only four entry points:

| API | Purpose |
| --- | --- |
| `fully_shard(...)` | Apply the FSDP2-style runtime and select an optimizer-aware placement policy. |
| `DataParallelMeshDims(...)` | Map named `DeviceMesh` dimensions to DP shard and optional DP replicate roles. |
| `configure_optimizer(...)` | Construct AdamW, SGD, Muon, or mixed Muon/AdamW over sharded parameters. |
| `save_matrix_dcp(...)` / `load_matrix_dcp(...)` | Save and load owner-sharded model and optimizer state with PyTorch DCP. |

The lower-level `matrix_fully_shard(...)` API exposes planner, collective,
prefetch, buffer, and tracing controls for systems experiments.

## Documentation

- [Introduction and API guide](docs/introduction.md)
- [Training and checkpoint tutorial](docs/tutorial.md)
- [Architecture overview](docs/architecture.md)
- [Placement and core data model](docs/core_design.md)
- [Global planner](docs/planning_design.md)
- [Runtime lifecycle and scheduling](docs/runtime_design.md)
- [Communication kernels](docs/kernels_design.md)
- [Optimizer integration](docs/optim_design.md)
- [Checkpoint design](docs/checkpoint_design.md)
- [Parameter buffer design](docs/param_buffer_design.md)
- [DMuon comparison protocol](docs/dmuon_comparison.md)

## Repository Layout

```text
matrix_fsdp/
  core/          MatrixShard placement, mesh, topology, and state
  planning/      owner assignment, constraints, validation, and reports
  runtime/       FSDP lifecycle, scheduling, buffers, and collectives
  kernels/       Python, C++, and CUDA communication paths
  optim/         Muon/AdamW routing and optimizer-state management
  checkpoint/    distributed state dict and cross-world-size resharding
  tools/         planner, runtime, and communication diagnostics
docs/            design and user documentation
scripts/         build, profiling, and multi-node utilities
test/fsdp/       unit, distributed, regression, and research benchmarks
```

## Validation

Run the CPU and local distributed test suite:

```bash
python -m pytest test/fsdp -q
```

Validate the installable wheel and source distribution:

```bash
PYTHON=python scripts/check_package.sh
```

GPU and multi-node experiments live under `test/fsdp/`. The main benchmark
driver is `test/fsdp/bench_fsdp2_compare.py`; `test/fsdp/launch_mlp.sh`
documents the scaling, memory, convergence, correctness, ablation, and DMuon
comparison modes used by the research artifact.

## Project Status

MatrixFSDP is a research release. Its public API, checkpoint format, and native
kernel interfaces may evolve. The current implementation focuses on
data-parallel-sharded 2D matrices; tensor-parallel-owned fragments should be
left to the TP runtime through `ignored_params`.

Please use GitHub Issues for bug reports, reproducibility questions, and
feature requests.

## Citation

If MatrixFSDP is useful in your work, please cite:

```bibtex
@misc{gao2026matrixfsdp,
  title         = {{MatrixFSDP}: Communication-Free Matrix Optimizers under {ZeRO}-3 Parameter Sharding},
  author        = {Ming Gao and Yanwu Xu and Hao Zhang},
  year          = {2026},
  eprint        = {2607.05895},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2607.05895}
}
```

## License

MatrixFSDP is released under the [Apache License 2.0](LICENSE).
