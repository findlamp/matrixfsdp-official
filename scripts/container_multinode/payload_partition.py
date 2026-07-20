"""Cross-machine partition payload: a silently-hung peer must hit the pg timeout.

Unlike a killed process (connection reset, detected in <1s — see
payload_failfast.py), a network partition leaves TCP connections open and the
peer just goes silent. The last rank simulates this by blocking inside the
step without exiting; survivors run with a 30s process-group timeout and must
get a timeout error in roughly that window instead of hanging forever (gloo's
default timeout is 30 minutes).
"""

import datetime
import os
import pathlib
import socket
import sys
import threading
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

REPO_DIR = str(pathlib.Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO_DIR)

from matrix_fsdp import MatrixFSDPOptimizer, matrix_fully_shard  # noqa: E402

HANG_STEP = 3
PG_TIMEOUT_SECONDS = 30
HANG_SECONDS = 75  # longer than the survivors' timeout window

rank = int(os.environ["MFSDP_RANK"])
world = int(os.environ["MFSDP_WORLD_SIZE"])
victim = world - 1

dist.init_process_group(
    backend="gloo",
    init_method=os.environ["MFSDP_INIT_METHOD"],
    rank=rank,
    world_size=world,
    timeout=datetime.timedelta(seconds=PG_TIMEOUT_SECONDS),
)
torch.manual_seed(0)
mesh = DeviceMesh("cpu", torch.arange(world))
model = matrix_fully_shard(
    nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64), nn.Linear(64, 64)),
    mesh,
    wrap_policy=lambda module: isinstance(module, nn.Linear),
    reshard_after_forward=True,
)
optimizer = MatrixFSDPOptimizer(torch.optim.SGD(model.parameters(), lr=0.1), model)

result = "FAIL"
detail = " finished all steps despite the partitioned peer"
hang_started = None
for step in range(20):
    if step == HANG_STEP:
        hang_started = time.monotonic()
        if rank == victim:
            threading.Event().wait(HANG_SECONDS)  # silent hang: no exit, no RST
            result = "OK"
            detail = f" victim resumed after {HANG_SECONDS}s silent hang"
            break
    try:
        loss = model(torch.randn(4, 64)).pow(2).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    except Exception as exc:
        elapsed = time.monotonic() - (hang_started or time.monotonic())
        in_window = PG_TIMEOUT_SECONDS * 0.5 <= elapsed <= PG_TIMEOUT_SECONDS * 2.5
        result = "OK" if in_window else "FAIL"
        detail = (
            f" pg-timeout at step {step} elapsed={elapsed:.1f}s"
            f" (budget {PG_TIMEOUT_SECONDS}s) error={type(exc).__name__}"
        )
        break

print(
    f"rank={rank}/{world} host={socket.gethostname()} partition MFSDP_NODE_DONE={result}{detail}",
    flush=True,
)
os._exit(0)  # skip destroy_process_group: the group is wedged by design
