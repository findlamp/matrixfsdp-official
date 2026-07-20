import os
import socket
import tempfile
import unittest
from unittest import mock

import torch.distributed as dist
import torch.multiprocessing as mp

from matrix_fsdp.runtime.runtime_config import (
    RANK_LOCAL_ENV_FLAGS,
    runtime_env_snapshot,
    validate_runtime_env_consistency,
)


def _loopback_interface_name() -> str:
    names = {name for _, name in socket.if_nameindex()}
    for candidate in ("lo0", "lo"):
        if candidate in names:
            return candidate
    return "lo"


def _run_env_consistency_check(
    rank: int,
    world_size: int,
    init_file: str,
    divergent_env_name: str | None,
    skip_check: bool,
) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", _loopback_interface_name())
    os.environ["MATRIX_FSDP_OWNER_SEGMENT_PREFETCH"] = "auto"
    if divergent_env_name is not None and rank == 1:
        os.environ[divergent_env_name] = "on"
    if skip_check:
        os.environ["MATRIX_FSDP_SKIP_ENV_CONSISTENCY_CHECK"] = "1"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        validate_runtime_env_consistency()
    finally:
        dist.destroy_process_group()


class RuntimeEnvSnapshotTest(unittest.TestCase):
    def test_snapshot_collects_matrix_fsdp_flags_only(self):
        env = {
            "MATRIX_FSDP_OWNER_SEGMENT_PREFETCH": "auto",
            "MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL": "uneven_all_gather",
            "MATRIX_FSDP_DEBUG_OWNER_PREFETCH_QUEUE": "1",
            "MATRIX_FSDP_SKIP_ENV_CONSISTENCY_CHECK": "1",
            "NCCL_DEBUG": "INFO",
            "PATH": "/usr/bin",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            snapshot = runtime_env_snapshot()

        self.assertEqual(
            snapshot,
            {
                "MATRIX_FSDP_OWNER_SEGMENT_PREFETCH": "auto",
                "MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL": "uneven_all_gather",
            },
        )

    def test_rank_local_flags_are_excluded(self):
        for flag in RANK_LOCAL_ENV_FLAGS:
            with mock.patch.dict(os.environ, {flag: "1"}, clear=True):
                self.assertNotIn(flag, runtime_env_snapshot())

    def test_validation_is_noop_without_process_group(self):
        validate_runtime_env_consistency()


class RuntimeEnvConsistencyDistributedTest(unittest.TestCase):
    def test_consistent_env_passes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mp.spawn(
                _run_env_consistency_check,
                args=(2, os.path.join(tmpdir, "init"), None, False),
                nprocs=2,
                join=True,
            )

    def test_divergent_env_raises_with_flag_name(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(Exception) as raised:
                mp.spawn(
                    _run_env_consistency_check,
                    args=(2, os.path.join(tmpdir, "init"), "MATRIX_FSDP_AUTO_NATIVE_SENDRECV_CHUNKS", False),
                    nprocs=2,
                    join=True,
                )
            self.assertIn("MATRIX_FSDP_AUTO_NATIVE_SENDRECV_CHUNKS", str(raised.exception))

    def test_divergent_env_passes_with_skip_flag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mp.spawn(
                _run_env_consistency_check,
                args=(2, os.path.join(tmpdir, "init"), "MATRIX_FSDP_AUTO_NATIVE_SENDRECV_CHUNKS", True),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
