import os
import socket
import tempfile
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from matrix_fsdp import MatrixFSDPOptimizer, matrix_fully_shard
from matrix_fsdp.runtime.collective_ledger import CollectiveLedger
from matrix_fsdp.runtime.fail_fast import fail_fast_hook

_LEDGER_ENV = {"MATRIX_FSDP_COLLECTIVE_LEDGER": "1"}


def _loopback_interface_name() -> str:
    names = {name for _, name in socket.if_nameindex()}
    for candidate in ("lo0", "lo"):
        if candidate in names:
            return candidate
    return "lo"


def _run_ledger_validation(
    rank: int,
    world_size: int,
    init_file: str,
    divergence: str | None,
) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", _loopback_interface_name())
    os.environ["MATRIX_FSDP_COLLECTIVE_LEDGER"] = "1"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ledger = CollectiveLedger()
        ledger.record("all_gather_full_params", key="unit0", numel=128)
        if divergence == "extra" and rank == 1:
            ledger.record("all_gather_full_params", key="unit1", numel=128)
        if divergence == "reorder":
            keys = ("unit1", "unit2") if rank == 0 else ("unit2", "unit1")
            for key in keys:
                ledger.record("reduce_grad_bucket", key=key, numel=64)
        ledger.validate_across_ranks()
    finally:
        dist.destroy_process_group()


def _run_two_rank_train_step_with_ledger(rank: int, world_size: int, init_file: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", _loopback_interface_name())
    os.environ["MATRIX_FSDP_COLLECTIVE_LEDGER"] = "1"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(0)
        mesh = DeviceMesh("cpu", torch.arange(world_size))
        model = matrix_fully_shard(
            nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)),
            mesh,
            wrap_policy=lambda module: isinstance(module, nn.Linear),
            reshard_after_forward=True,
        )
        optimizer = MatrixFSDPOptimizer(torch.optim.SGD(model.parameters(), lr=0.1), model)
        for _ in range(2):
            loss = model(torch.randn(4, 8)).pow(2).mean()
            loss.backward()
            # finish_backward_iteration validates the ledger across ranks and
            # raises here if the ranks issued divergent collective sequences.
            optimizer.step()
            optimizer.zero_grad()
    finally:
        dist.destroy_process_group()


class CollectiveLedgerUnitTest(unittest.TestCase):
    def test_record_is_noop_when_disabled(self):
        with mock.patch.dict(os.environ, {"MATRIX_FSDP_COLLECTIVE_LEDGER": "0"}):
            ledger = CollectiveLedger()
            ledger.record("all_gather_full_params", key="unit0", numel=128)
            self.assertEqual(ledger.records(), ())

    def test_record_collects_when_enabled(self):
        with mock.patch.dict(os.environ, _LEDGER_ENV):
            ledger = CollectiveLedger()
            ledger.record("all_gather_full_params", key="unit0", numel=128)
            records = ledger.records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].kind, "all_gather_full_params")
        self.assertEqual(records[0].key, "unit0")
        self.assertEqual(records[0].numel, 128)

    def test_overflow_increments_dropped(self):
        with mock.patch.dict(os.environ, _LEDGER_ENV):
            ledger = CollectiveLedger(capacity=2)
            for index in range(3):
                ledger.record("reduce_grad_bucket", key=f"unit{index}")
            self.assertEqual(ledger.dropped, 1)

    def test_validate_is_noop_without_process_group(self):
        with mock.patch.dict(os.environ, _LEDGER_ENV):
            ledger = CollectiveLedger()
            ledger.record("all_gather_full_params", key="unit0")
            ledger.validate_across_ranks()
            self.assertEqual(ledger.records(), ())


class CollectiveLedgerDistributedTest(unittest.TestCase):
    def _spawn(self, divergence: str | None) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mp.spawn(
                _run_ledger_validation,
                args=(2, os.path.join(tmpdir, "init"), divergence),
                nprocs=2,
                join=True,
            )

    def test_symmetric_sequences_pass(self):
        self._spawn(None)

    def test_extra_collective_on_one_rank_raises(self):
        with self.assertRaises(Exception) as raised:
            self._spawn("extra")
        self.assertIn("diverged", str(raised.exception))

    def test_reordered_collectives_raise_with_divergence_index(self):
        with self.assertRaises(Exception) as raised:
            self._spawn("reorder")
        message = str(raised.exception)
        self.assertIn("diverged", message)
        self.assertIn("#1", message)

    def test_two_rank_train_step_passes_ledger_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mp.spawn(
                _run_two_rank_train_step_with_ledger,
                args=(2, os.path.join(tmpdir, "init")),
                nprocs=2,
                join=True,
            )


class FailFastHookTest(unittest.TestCase):
    def test_disabled_propagates_exception_without_abort(self):
        @fail_fast_hook
        def hook():
            raise ValueError("boom")

        with mock.patch.dict(os.environ, {"MATRIX_FSDP_ABORT_ON_HOOK_ERROR": "0"}):
            with mock.patch("matrix_fsdp.runtime.fail_fast.os._exit") as fake_exit:
                with self.assertRaises(ValueError):
                    hook()
        fake_exit.assert_not_called()

    def test_enabled_aborts_process_on_error(self):
        @fail_fast_hook
        def hook():
            raise ValueError("boom")

        with mock.patch.dict(os.environ, {"MATRIX_FSDP_ABORT_ON_HOOK_ERROR": "1"}):
            with mock.patch("matrix_fsdp.runtime.fail_fast.os._exit") as fake_exit:
                with self.assertRaises(ValueError):
                    hook()
        fake_exit.assert_called_once_with(1)

    def test_enabled_passes_through_on_success(self):
        @fail_fast_hook
        def hook():
            return 7

        with mock.patch.dict(os.environ, {"MATRIX_FSDP_ABORT_ON_HOOK_ERROR": "1"}):
            self.assertEqual(hook(), 7)


if __name__ == "__main__":
    unittest.main()
