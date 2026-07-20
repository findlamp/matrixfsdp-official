"""Cross-machine env-divergence payload: scheduler init must raise, not hang.

The last rank sets one MATRIX_FSDP_* flag that the other machines don't have.
Every rank must get a RuntimeError naming the flag from
validate_runtime_env_consistency at scheduler init; reaching a training step
(or hanging) is a failure.
"""

import os
import pathlib
import socket
import sys

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

REPO_DIR = str(pathlib.Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO_DIR)

DIVERGENT_FLAG = "MATRIX_FSDP_AUTO_NATIVE_SENDRECV_CHUNKS"

rank = int(os.environ["MFSDP_RANK"])
world = int(os.environ["MFSDP_WORLD_SIZE"])
if rank == world - 1:
    os.environ[DIVERGENT_FLAG] = "1"

from matrix_fsdp import MatrixFSDPOptimizer, matrix_fully_shard  # noqa: E402

dist.init_process_group(
    backend="gloo",
    init_method=os.environ["MFSDP_INIT_METHOD"],
    rank=rank,
    world_size=world,
)
try:
    torch.manual_seed(0)
    mesh = DeviceMesh("cpu", torch.arange(world))
    model = matrix_fully_shard(
        nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)),
        mesh,
        wrap_policy=lambda module: isinstance(module, nn.Linear),
        reshard_after_forward=True,
    )
    MatrixFSDPOptimizer(torch.optim.SGD(model.parameters(), lr=0.1), model)
    result = "FAIL"
    detail = " scheduler init did not raise despite divergent env"
except RuntimeError as exc:
    if DIVERGENT_FLAG in str(exc):
        result = "OK"
        detail = f" raised-as-expected naming {DIVERGENT_FLAG}"
    else:
        result = "FAIL"
        detail = f" wrong error: {exc}"
print(
    f"rank={rank}/{world} host={socket.gethostname()} env_divergence MFSDP_NODE_DONE={result}{detail}",
    flush=True,
)
dist.destroy_process_group()
