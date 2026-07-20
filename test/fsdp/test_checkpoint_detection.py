import sys
import unittest
import unittest.mock

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from matrix_fsdp.runtime import fsdp_unit as fsdp_unit_module


def _legacy_is_in_checkpoint_recompute() -> bool:
    frame = sys._getframe()
    depth = 0
    recompute_frames = {"recompute_fn", "unpack_hook", "_run_fn_with_dynamo_disabled"}
    while frame is not None and depth < 256:
        filename = frame.f_code.co_filename.replace("\\", "/")
        if filename.endswith("torch/utils/checkpoint.py") and frame.f_code.co_name in recompute_frames:
            return True
        frame = frame.f_back
        depth += 1
    return False


def _legacy_is_in_torch_checkpoint() -> bool:
    frame = sys._getframe()
    depth = 0
    while frame is not None and depth < 256:
        if frame.f_code.co_filename.replace("\\", "/").endswith("torch/utils/checkpoint.py"):
            return True
        frame = frame.f_back
        depth += 1
    return False


class _Probe(nn.Module):
    def __init__(self, records: list) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.records = records

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.records.append(
            {
                "recompute": fsdp_unit_module._is_in_checkpoint_recompute(),
                "legacy_recompute": _legacy_is_in_checkpoint_recompute(),
                "in_checkpoint": fsdp_unit_module._is_in_torch_checkpoint(),
                "legacy_in_checkpoint": _legacy_is_in_torch_checkpoint(),
            }
        )
        return self.linear(x)


class CheckpointDetectionTest(unittest.TestCase):
    def _collect_records(self) -> list:
        records: list = []
        probe = _Probe(records)
        x = torch.randn(2, 4, requires_grad=True)

        probe(x).sum().backward()
        checkpoint(probe, x, use_reentrant=False).sum().backward()
        checkpoint(probe, x, use_reentrant=True).sum().backward()
        return records

    def _assert_records(self, records: list) -> None:
        # plain forward, non-reentrant forward + recompute,
        # reentrant forward + recompute
        self.assertEqual(len(records), 5)
        for record in records:
            self.assertEqual(record["recompute"], record["legacy_recompute"], record)
            self.assertEqual(record["in_checkpoint"], record["legacy_in_checkpoint"], record)

        self.assertFalse(records[0]["recompute"])
        self.assertFalse(records[0]["in_checkpoint"])

        self.assertFalse(records[1]["recompute"])
        self.assertTrue(records[1]["in_checkpoint"])
        self.assertTrue(records[2]["recompute"])
        self.assertTrue(records[2]["in_checkpoint"])

        # Reentrant recompute is intentionally only visible to
        # _is_in_torch_checkpoint, matching the historical frame matching.
        self.assertFalse(records[3]["recompute"])
        self.assertTrue(records[3]["in_checkpoint"])
        self.assertFalse(records[4]["recompute"])
        self.assertTrue(records[4]["in_checkpoint"])

    def test_detection_matches_legacy_frame_walk(self):
        self._assert_records(self._collect_records())

    def test_frame_walk_fallback_without_hook_introspection(self):
        with unittest.mock.patch.object(fsdp_unit_module, "_TOP_SAVED_TENSORS_HOOKS", None):
            self._assert_records(self._collect_records())

    def test_fast_path_detects_nonreentrant_recompute(self):
        if fsdp_unit_module._TOP_SAVED_TENSORS_HOOKS is None or fsdp_unit_module._RECOMPUTE_PACK_CODE is None:
            self.skipTest("torch build does not expose saved-tensor hook introspection")
        observed: list = []
        linear = nn.Linear(4, 4)

        def fn(x: torch.Tensor) -> torch.Tensor:
            observed.append(fsdp_unit_module._top_saved_tensors_pack_code())
            return linear(x)

        x = torch.randn(2, 4, requires_grad=True)
        checkpoint(fn, x, use_reentrant=False).sum().backward()

        self.assertEqual(len(observed), 2)
        self.assertIs(observed[0], fsdp_unit_module._CHECKPOINT_PACK_CODE)
        self.assertIs(observed[1], fsdp_unit_module._RECOMPUTE_PACK_CODE)


if __name__ == "__main__":
    unittest.main()
