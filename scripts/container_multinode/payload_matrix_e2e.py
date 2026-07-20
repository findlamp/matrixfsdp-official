"""Cross-machine matrix-fsdp training payload: ledger-validated, eager-matching.

One rank per container machine. The repo is imported straight from the shared
home mount; the collective ledger validates launch symmetry across machines on
every optimizer step.
"""

import copy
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
os.environ["MATRIX_FSDP_COLLECTIVE_LEDGER"] = "1"

from matrix_fsdp import MatrixFSDPOptimizer, matrix_fully_shard  # noqa: E402

rank = int(os.environ["MFSDP_RANK"])
world = int(os.environ["MFSDP_WORLD_SIZE"])
dist.init_process_group(
    backend="gloo",
    init_method=os.environ["MFSDP_INIT_METHOD"],
    rank=rank,
    world_size=world,
)
try:
    torch.manual_seed(0)
    base_model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 8))
    eager_model = copy.deepcopy(base_model)
    eager_optim = torch.optim.SGD(eager_model.parameters(), lr=0.1)

    mesh = DeviceMesh("cpu", torch.arange(world))
    sharded_model = matrix_fully_shard(
        base_model,
        mesh,
        wrap_policy=lambda module: isinstance(module, nn.Linear),
        reshard_after_forward=True,
    )
    sharded_optim = MatrixFSDPOptimizer(torch.optim.SGD(sharded_model.parameters(), lr=0.1), sharded_model)

    for _ in range(2):
        x = torch.randn(4, 8)
        y = torch.randn(4, 8)
        eager_loss = (eager_model(x) - y).pow(2).mean()
        eager_loss.backward()
        eager_optim.step()
        eager_optim.zero_grad()

        sharded_loss = (sharded_model(x) - y).pow(2).mean()
        torch.testing.assert_close(sharded_loss, eager_loss)
        sharded_loss.backward()
        sharded_optim.step()  # finish_backward_iteration validates the ledger
        sharded_optim.zero_grad()

    for unit in sharded_optim.runtime_param_groups:
        unit.unshard()
    for sharded_param, eager_param in zip(sharded_model.parameters(), eager_model.parameters()):
        torch.testing.assert_close(sharded_param, eager_param)
    result = "OK"
    detail = ""
except Exception as exc:  # surface the failure in the collected log
    result = "FAIL"
    detail = f" {type(exc).__name__}: {exc}"
print(
    f"rank={rank}/{world} host={socket.gethostname()} matrix_e2e MFSDP_NODE_DONE={result}{detail}",
    flush=True,
)
dist.destroy_process_group()
