"""
Supported runtime-profile end-to-end matrix.

Each profile is a named combination of lifecycle flags that MatrixFSDP commits
to keeping correct together. Every profile trains a small multi-unit model on
2 CPU gloo ranks with the collective ledger enabled (cross-rank launch-sequence
validation at every step) and compares losses and updated params against an
eager model. Combinations outside this matrix are experimental: when adding a
lifecycle feature, either fold it into an existing profile or add a new one
here.
"""

import copy
import os
import socket
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from matrix_fsdp import MatrixFSDPOptimizer, matrix_fully_shard

PROFILES: dict[str, dict[str, dict[str, object]]] = {
    # FSDP2-like fast path: reshard after forward, storage-resize backward
    # revival (saved-tensor hooks off), no buffer pooling.
    "default": {"shard": {}, "optim": {}},
    # Shared full-param buffer pool (the combination behind the 2026-06
    # pre-backward storage migration bug).
    "buffer_pool": {"shard": {}, "optim": {"max_cached_full_param_buffers_per_key": 1}},
    # Strict memory caps: exercises the prefetch budget gating, which must
    # stay rank-symmetric.
    "memory_strict": {
        "shard": {},
        "optim": {"max_active_full_param_buffers": 1},
    },
    # Saved-tensor-hook re-materialization instead of storage-resize revival.
    "saved_tensor_hooks": {"shard": {"use_saved_tensor_hooks": True}, "optim": {}},
    # Bucketed grad reduce with deferred finalization (matrix_default-style).
    "bucket_reduce": {
        "shard": {"finalize_after_backward": True, "backward_reduce_strategy": "bucket_reduce_scatter"},
        "optim": {},
    },
}


def _loopback_interface_name() -> str:
    names = {name for _, name in socket.if_nameindex()}
    for candidate in ("lo0", "lo"):
        if candidate in names:
            return candidate
    return "lo"


def _run_profile_step(rank: int, world_size: int, init_file: str, profile_name: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", _loopback_interface_name())
    os.environ["MATRIX_FSDP_COLLECTIVE_LEDGER"] = "1"
    profile = PROFILES[profile_name]
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(0)
        base_model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 8))
        eager_model = copy.deepcopy(base_model)
        eager_optim = torch.optim.SGD(eager_model.parameters(), lr=0.1)

        mesh = DeviceMesh("cpu", torch.arange(world_size))
        sharded_model = matrix_fully_shard(
            base_model,
            mesh,
            wrap_policy=lambda module: isinstance(module, nn.Linear),
            reshard_after_forward=True,
            **profile["shard"],
        )
        sharded_optim = MatrixFSDPOptimizer(
            torch.optim.SGD(sharded_model.parameters(), lr=0.1),
            sharded_model,
            **profile["optim"],
        )

        for step in range(2):
            x = torch.randn(4, 8)
            y = torch.randn(4, 8)

            eager_loss = (eager_model(x) - y).pow(2).mean()
            eager_loss.backward()
            eager_optim.step()
            eager_optim.zero_grad()

            sharded_loss = (sharded_model(x) - y).pow(2).mean()
            torch.testing.assert_close(sharded_loss, eager_loss, msg=f"loss mismatch at step {step}")
            sharded_loss.backward()
            # step() runs finish_backward_iteration, which validates the
            # collective ledger across ranks and raises on divergence.
            sharded_optim.step()
            sharded_optim.zero_grad()

        for unit in sharded_optim.runtime_param_groups:
            unit.unshard()
        for sharded_param, eager_param in zip(sharded_model.parameters(), eager_model.parameters()):
            torch.testing.assert_close(sharded_param, eager_param)
    finally:
        dist.destroy_process_group()


class RuntimeProfileMatrixTest(unittest.TestCase):
    def _run_profile(self, profile_name: str) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mp.spawn(
                _run_profile_step,
                args=(2, os.path.join(tmpdir, "init"), profile_name),
                nprocs=2,
                join=True,
            )

    def test_profile_default(self):
        self._run_profile("default")

    def test_profile_buffer_pool(self):
        self._run_profile("buffer_pool")

    def test_profile_memory_strict(self):
        self._run_profile("memory_strict")

    def test_profile_saved_tensor_hooks(self):
        self._run_profile("saved_tensor_hooks")

    def test_profile_bucket_reduce(self):
        self._run_profile("bucket_reduce")


if __name__ == "__main__":
    unittest.main()
