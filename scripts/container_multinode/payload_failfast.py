"""Cross-machine fail-fast payload: a faulting rank must kill itself fast.

The last rank injects a fault into a runtime hook (the unit's all-gather) at
step 3 with MATRIX_FSDP_ABORT_ON_HOOK_ERROR=1: it must print the abort banner
and os._exit(1) immediately (so its log has no MFSDP_NODE_DONE line). Every
surviving rank must observe the peer death as a fast collective error — not a
multi-minute timeout — and report how long detection took.

Expected launcher output: the victim rank FAILED (abort banner in its log),
all other ranks MFSDP_NODE_DONE=OK with a small detect_seconds.
"""

import os
import pathlib
import socket
import sys
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

REPO_DIR = str(pathlib.Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO_DIR)

FAULT_STEP = 3
DETECT_BUDGET_SECONDS = 60.0

rank = int(os.environ["MFSDP_RANK"])
world = int(os.environ["MFSDP_WORLD_SIZE"])
victim = world - 1
# The abort flag is rank-local (listed in RANK_LOCAL_ENV_FLAGS): only the
# victim aborts via fail_fast; survivors catch the resulting collective error
# in user code so the payload can measure detection latency. With the flag on
# everywhere, survivors abort inside their own hooks too (verified) — the
# whole job dies in seconds, which is the intended production behavior.
if rank == victim:
    os.environ["MATRIX_FSDP_ABORT_ON_HOOK_ERROR"] = "1"

from matrix_fsdp import MatrixFSDPOptimizer, matrix_fully_shard  # noqa: E402

dist.init_process_group(
    backend="gloo",
    init_method=os.environ["MFSDP_INIT_METHOD"],
    rank=rank,
    world_size=world,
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

step_box = {"step": 0}
if rank == victim:
    unit = optimizer.runtime_param_groups[0]
    original_start = unit.flat_buffer.start_all_gather_full_params

    def faulty_start(*args, **kwargs):
        if step_box["step"] >= FAULT_STEP:
            raise RuntimeError("injected hook fault for fail-fast verification")
        return original_start(*args, **kwargs)

    unit.flat_buffer.start_all_gather_full_params = faulty_start

result = "FAIL"
detail = " survivor finished all steps without observing the victim's death"
fault_wall_clock = None
for step in range(20):
    step_box["step"] = step
    if step == FAULT_STEP:
        fault_wall_clock = time.monotonic()
    try:
        loss = model(torch.randn(4, 64)).pow(2).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    except Exception as exc:  # surviving ranks land here when the victim dies
        elapsed = time.monotonic() - (fault_wall_clock or time.monotonic())
        fast_enough = elapsed < DETECT_BUDGET_SECONDS
        result = "OK" if fast_enough else "FAIL"
        detail = (
            f" peer-death detected at step {step} detect_seconds={elapsed:.1f}"
            f" error={type(exc).__name__}"
        )
        break

print(
    f"rank={rank}/{world} host={socket.gethostname()} failfast MFSDP_NODE_DONE={result}{detail}",
    flush=True,
)
