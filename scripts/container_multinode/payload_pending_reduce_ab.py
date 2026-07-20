"""Cross-machine pending-reduce cap A/B under genuinely slow comm.

The vmnet between container machines is a real network, so a comm-heavy
model (large params, tiny compute) makes grad reduce-scatters genuinely slow
relative to backward compute — the regime where the pending-reduce cap and
the opportunistic-finalize path matter. Each rank trains the same model with
max_pending_backward_reduces in {1, 2, uncapped} and reports mean step time
plus the forced-wait vs opportunistic-finalize counters.

Qualitative expectation: uncapped/2 should not be slower than cap=1, and
opportunistic finalizes should replace forced waits when reduces complete
during compute. Numbers are NOT representative of GPU/NVLink performance.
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

from matrix_fsdp import MatrixFSDPOptimizer, matrix_fully_shard  # noqa: E402

rank = int(os.environ["MFSDP_RANK"])
world = int(os.environ["MFSDP_WORLD_SIZE"])
dist.init_process_group(
    backend="gloo",
    init_method=os.environ["MFSDP_INIT_METHOD"],
    rank=rank,
    world_size=world,
)

HIDDEN = 1024
LAYERS = 6
BATCH = int(os.environ.get("MFSDP_AB_BATCH", "2"))
WARMUP = 2
STEPS = 8
CONFIGS = (("cap1", 1), ("cap2", 2), ("uncapped", None))

results = []
for label, cap in CONFIGS:
    torch.manual_seed(0)
    mesh = DeviceMesh("cpu", torch.arange(world))
    model = matrix_fully_shard(
        nn.Sequential(*[nn.Linear(HIDDEN, HIDDEN) for _ in range(LAYERS)]),
        mesh,
        wrap_policy=lambda module: isinstance(module, nn.Linear),
        reshard_after_forward=True,
    )
    optimizer = MatrixFSDPOptimizer(
        torch.optim.SGD(model.parameters(), lr=0.1),
        model,
        max_pending_backward_reduces=cap,
    )
    x = torch.randn(BATCH, HIDDEN)
    y = torch.randn(BATCH, HIDDEN)
    for _ in range(WARMUP):
        loss = (model(x) - y).pow(2).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    scheduler = optimizer.scheduler
    waits_before = scheduler.backward_reduce_waits
    opportunistic_before = scheduler.backward_reduce_opportunistic_finalizes
    started = time.monotonic()
    for _ in range(STEPS):
        loss = (model(x) - y).pow(2).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    elapsed_ms = (time.monotonic() - started) * 1000.0 / STEPS
    results.append(
        f"{label}: step_ms={elapsed_ms:.1f}"
        f" waits={scheduler.backward_reduce_waits - waits_before}"
        f" opportunistic={scheduler.backward_reduce_opportunistic_finalizes - opportunistic_before}"
    )

print(
    f"rank={rank}/{world} host={socket.gethostname()} pending_ab batch=" f"{BATCH}" f" [{' | '.join(results)}] MFSDP_NODE_DONE=OK",
    flush=True,
)
dist.destroy_process_group()
