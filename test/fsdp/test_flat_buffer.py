import os
import unittest
import tempfile
from unittest import mock

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch import nn

from matrix_fsdp.buffer_pool import FullParamBufferPool
from matrix_fsdp.collectives import MatrixCollectiveHandle, MatrixTensorCollectiveHandle
from matrix_fsdp.flat_buffer import FullParamStorageState, MatrixFlatBuffer
from matrix_fsdp.grad_bucket import (
    BucketParamGrad,
    MatrixGradBucket,
    _can_use_chunk_cat_fast_path,
    _can_use_flat_cat_fast_path,
    _can_use_owner_param_cat_fast_path,
    build_reduce_scatter_input,
    classify_copy_in_layout,
    fill_reduce_scatter_input,
)
from matrix_fsdp.layout import LayoutSegment, ShardPlan
from matrix_fsdp.managed_param import ManagedParam
from matrix_fsdp.planner import fsdp2_chunk_plan
from matrix_fsdp.state import MatrixShardedState


def _managed_param(param: nn.Parameter) -> ManagedParam:
    return ManagedParam(
        fqn="weight",
        param=param,
        shape=param.shape,
        dtype=param.dtype,
        device=param.device,
        numel=param.numel(),
        offset=0,
        end=param.numel(),
    )


def _managed_params(*params: tuple[str, nn.Parameter]) -> list[ManagedParam]:
    managed_params = []
    offset = 0
    for fqn, param in params:
        managed_params.append(
            ManagedParam(
                fqn=fqn,
                param=param,
                shape=param.shape,
                dtype=param.dtype,
                device=param.device,
                numel=param.numel(),
                offset=offset,
                end=offset + param.numel(),
            )
        )
        offset += param.numel()
    return managed_params


class _FakeEvent:
    def __init__(self, complete: bool = False) -> None:
        self.complete = complete

    def query(self) -> bool:
        return self.complete


class FlatBufferTest(unittest.TestCase):
    def test_mesh_sharded_state_keeps_local_tensor_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dist.init_process_group("gloo", init_method=f"file://{tmpdir}/init", rank=0, world_size=1)
            try:
                mesh = DeviceMesh("cpu", torch.arange(1))
                param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
                plan = ShardPlan(
                    total_numel=6,
                    shard_sizes=(6,),
                    shard_offsets=(0,),
                )

                flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0, mesh=mesh)

                self.assertIsInstance(flat_buffer.param_state, MatrixShardedState)
                self.assertFalse(flat_buffer.param_state.uses_dtensor)
                self.assertIsNone(flat_buffer.param_state.dtensor)
                self.assertTrue(flat_buffer.param_state.has_same_data_ptr(flat_buffer.local_shard))
                self.assertIs(flat_buffer.param_state.fallback_tensor, flat_buffer.local_shard)
                self.assertEqual(flat_buffer.param_state.mesh_metadata["shape"], (1,))
                self.assertEqual(flat_buffer.param_state.mesh_metadata["shard_mesh_dim"], 0)
                self.assertEqual(flat_buffer.param_state.mesh_metadata["shard_mesh_size"], 1)
                self.assertIsNone(flat_buffer.local_shard_dtensor)
                self.assertIs(flat_buffer.sharded_param, flat_buffer.param_state)
                self.assertIs(flat_buffer._local_shard_fallback, flat_buffer.local_shard)
                self.assertEqual(
                    flat_buffer.param_state.as_metadata()["matrix_shard"],
                    {"type": "MatrixShard", "dims": (0,), "local_units": (1,)},
                )

                local_grad_shard = torch.arange(6, dtype=torch.float32)
                flat_buffer.use_local_grad_shard(local_grad_shard)

                self.assertIsInstance(flat_buffer.grad_state, MatrixShardedState)
                self.assertFalse(flat_buffer.grad_state.uses_dtensor)
                self.assertIsNone(flat_buffer.grad_state.dtensor)
                self.assertTrue(flat_buffer.grad_state.has_same_data_ptr(local_grad_shard))
                self.assertEqual(flat_buffer.grad_state.mesh_metadata, flat_buffer.param_state.mesh_metadata)
                self.assertIsNone(flat_buffer.local_grad_shard_dtensor)
                self.assertIs(flat_buffer.sharded_grad, flat_buffer.grad_state)
                self.assertIs(flat_buffer._local_grad_shard_fallback, local_grad_shard)
            finally:
                dist.destroy_process_group()

    def test_2d_mesh_sharded_state_records_replicate_and_matrix_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dist.init_process_group("gloo", init_method=f"file://{tmpdir}/init", rank=0, world_size=1)
            try:
                mesh = DeviceMesh(
                    "cpu",
                    torch.arange(1).reshape(1, 1),
                    mesh_dim_names=("dp_replicate", "dp_shard"),
                )
                param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
                plan = ShardPlan(
                    total_numel=6,
                    shard_sizes=(6,),
                    shard_offsets=(0,),
                )

                flat_buffer = MatrixFlatBuffer(
                    [_managed_param(param)],
                    plan,
                    rank=0,
                    mesh=mesh,
                    dp_shard_mesh_dim="dp_shard",
                )

                self.assertIsNone(flat_buffer.local_shard_dtensor)
                self.assertIs(flat_buffer.sharded_param, flat_buffer.param_state)
                self.assertFalse(flat_buffer.param_state.uses_dtensor)
                self.assertEqual(flat_buffer.param_state.mesh_metadata["mesh_dim_names"], ("dp_replicate", "dp_shard"))
                self.assertEqual(flat_buffer.param_state.mesh_metadata["shard_mesh_dim_name"], "dp_shard")
                self.assertEqual(flat_buffer.param_state.mesh_metadata["replicate_mesh_dim_name"], "dp_replicate")
                self.assertEqual(
                    flat_buffer.param_state.as_metadata()["matrix_shard"],
                    {"type": "MatrixShard", "dims": (0,), "local_units": (1,)},
                )
            finally:
                dist.destroy_process_group()

    def test_rank_ordered_shards_are_backed_by_matrix_shard_placement(self):
        param = nn.Parameter(torch.arange(16, dtype=torch.float32))
        plan = ShardPlan(
            total_numel=16,
            shard_sizes=(4, 8, 4),
            shard_offsets=(0, 4, 12),
        )

        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=1)

        self.assertIsNotNone(flat_buffer.placement)
        self.assertTrue(flat_buffer.placement_compatibility.compatible)
        self.assertEqual(flat_buffer.placement.local_units, (1, 2, 1))
        self.assertEqual(flat_buffer.shard_sizes, (4, 8, 4))
        self.assertEqual((flat_buffer.local_start, flat_buffer.local_end), (4, 12))
        torch.testing.assert_close(flat_buffer.local_shard, torch.arange(4, 12, dtype=torch.float32))

    def test_runtime_rejects_non_matrix_shard_compatible_plan(self):
        param = nn.Parameter(torch.arange(8, dtype=torch.float32))
        plan = ShardPlan(
            total_numel=8,
            shard_sizes=(4, 4),
            shard_offsets=(0, 4),
            rank_segments=(
                (LayoutSegment(0, 2, 0), LayoutSegment(6, 8, 2)),
                (LayoutSegment(2, 6, 0),),
            ),
        )

        with self.assertRaisesRegex(ValueError, "MatrixShard-compatible"):
            MatrixFlatBuffer([_managed_param(param)], plan, rank=0)

    def test_local_shard_views_full_local_param_with_original_shape(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0)

        flat_buffer.use_local_shards()

        self.assertEqual(param.shape, torch.Size([2, 3]))
        self.assertEqual(param.data.data_ptr(), flat_buffer.local_shard.data_ptr())

    def test_async_all_gather_finish_maps_full_param_views(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0)
        flat_buffer.use_local_shards()

        handle = flat_buffer.start_all_gather_full_params()

        self.assertEqual(param.data.data_ptr(), flat_buffer.local_shard.data_ptr())
        self.assertTrue(flat_buffer.param_data_alias_local_shard())
        self.assertFalse(flat_buffer.param_data_alias_full_buffer())

        flat_buffer.finish_all_gather_full_params(handle)

        self.assertIsNotNone(flat_buffer.full_buffer)
        self.assertEqual(param.shape, torch.Size([2, 3]))
        self.assertEqual(param.data.data_ptr(), flat_buffer.full_buffer.data_ptr())
        self.assertFalse(flat_buffer.param_data_alias_local_shard())
        self.assertTrue(flat_buffer.param_data_alias_full_buffer())
        torch.testing.assert_close(param.detach(), torch.arange(6, dtype=torch.float32).view(2, 3))

    def test_param_data_views_alias_flat_storage_across_multiple_params(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(3, dtype=torch.float32))
        plan = ShardPlan(
            total_numel=9,
            shard_sizes=(9,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer(_managed_params(("weight", weight), ("bias", bias)), plan, rank=0)

        flat_buffer.use_local_shards()

        self.assertTrue(flat_buffer.param_data_alias_local_shard())
        self.assertEqual(weight.data_ptr(), flat_buffer.local_shard[:6].view(2, 3).data_ptr())
        self.assertEqual(bias.data_ptr(), flat_buffer.local_shard[6:9].data_ptr())

        flat_buffer.all_gather_full_params()

        self.assertTrue(flat_buffer.param_data_alias_full_buffer())
        self.assertEqual(weight.data_ptr(), flat_buffer.full_buffer[:6].view(2, 3).data_ptr())
        self.assertEqual(bias.data_ptr(), flat_buffer.full_buffer[6:9].data_ptr())

        flat_buffer.use_local_shards()

        self.assertTrue(flat_buffer.param_data_alias_local_shard())
        self.assertEqual(weight.data_ptr(), flat_buffer.local_shard[:6].view(2, 3).data_ptr())
        self.assertEqual(bias.data_ptr(), flat_buffer.local_shard[6:9].data_ptr())

    def test_native_finalize_reset_local_views_matches_python_path(self):
        # Differential test: the C++ core-extension path for resetting param
        # .data to local-shard views (and clearing grads) must produce
        # bit-identical state to the Python fallback. Skips when the optional
        # extension is not built.
        from matrix_fsdp.kernels.native_finalize import core_ext_available

        if not core_ext_available():
            self.skipTest("core C++ extension not built (set MATRIX_FSDP_BUILD_CORE_EXT=1)")

        def run(enable_native: bool) -> dict:
            torch.manual_seed(0)
            weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
            bias = nn.Parameter(torch.arange(3, dtype=torch.float32))
            plan = ShardPlan(total_numel=9, shard_sizes=(9,), shard_offsets=(0,))
            fb = MatrixFlatBuffer(_managed_params(("weight", weight), ("bias", bias)), plan, rank=0)
            fb.all_gather_full_params()
            # Give the params grads so we can confirm clear_grad behavior.
            weight.grad = torch.ones_like(weight)
            bias.grad = torch.ones_like(bias)
            env = {"MATRIX_FSDP_ENABLE_NATIVE_FINALIZE": "1" if enable_native else "0"}
            with mock.patch.dict(os.environ, env):
                fb.use_local_shards()
            # Compare each path against its OWN flat buffer's expected local-shard
            # views (absolute pointers differ across independent constructions;
            # what must match is the aliasing/shape/grad semantics).
            return {
                "weight_aliases_local": weight.data_ptr() == fb.local_shard[:6].view(2, 3).data_ptr(),
                "weight_shape": tuple(weight.shape),
                "bias_aliases_local": bias.data_ptr() == fb.local_shard[6:9].data_ptr(),
                "bias_shape": tuple(bias.shape),
                "weight_grad_none": weight.grad is None,
                "bias_grad_none": bias.grad is None,
                "alias_local": fb.param_data_alias_local_shard(),
                "weight_value": weight.detach().clone(),
                "bias_value": bias.detach().clone(),
            }

        python_state = run(enable_native=False)
        native_state = run(enable_native=True)
        # Tensor values compared separately (dict == on tensors is ambiguous).
        torch.testing.assert_close(native_state.pop("weight_value"), python_state.pop("weight_value"))
        torch.testing.assert_close(native_state.pop("bias_value"), python_state.pop("bias_value"))
        self.assertEqual(python_state, native_state)
        self.assertTrue(native_state["alias_local"])
        self.assertTrue(native_state["weight_aliases_local"] and native_state["bias_aliases_local"])
        self.assertTrue(native_state["weight_grad_none"] and native_state["bias_grad_none"])

    def test_full_param_buffer_pool_reuses_inactive_full_storage(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        pool = FullParamBufferPool(max_cached_per_key=1)
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0, full_param_buffer_pool=pool)

        flat_buffer.all_gather_full_params()
        first_ptr = flat_buffer.full_buffer.data_ptr()
        self.assertEqual(pool.stats()["allocations"], 1)

        flat_buffer.use_local_shards()
        flat_buffer.clear_full_params()

        self.assertIsNone(flat_buffer.full_buffer)
        self.assertEqual(pool.stats()["cached_buffers"], 1)

        flat_buffer.all_gather_full_params()
        second_ptr = flat_buffer.full_buffer.data_ptr()

        self.assertEqual(second_ptr, first_ptr)
        self.assertTrue(flat_buffer.param_data_alias_full_buffer())
        self.assertEqual(pool.stats()["reuses"], 1)

    def test_full_param_view_cache_does_not_survive_full_buffer_clear(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0)

        flat_buffer.all_gather_full_params()

        self.assertTrue(flat_buffer._full_param_data_views)
        flat_buffer.use_local_shards()
        flat_buffer.clear_full_params()

        self.assertEqual(flat_buffer._full_param_data_views, ())
        self.assertIsNone(flat_buffer._full_param_data_view_cache_key)
        self.assertTrue(flat_buffer.param_data_alias_local_shard())

    def test_full_param_buffer_pool_defers_reuse_until_release_event_completes(self):
        pool = FullParamBufferPool(max_cached_per_key=1)
        buffer = torch.arange(6, dtype=torch.float32)
        release_event = _FakeEvent(complete=False)

        release = pool.release(buffer, cuda_event=release_event)

        self.assertEqual(release.kind, "pending_event")
        self.assertEqual(release.numel, buffer.numel())
        self.assertEqual(release.bytes, buffer.numel() * buffer.element_size())
        stats = pool.stats()
        self.assertEqual(stats["cached_buffers"], 0)
        self.assertEqual(stats["pending_buffers"], 1)
        self.assertEqual(stats["pending_releases"], 1)

        fresh = pool.acquire(buffer, buffer.numel())
        self.assertNotEqual(fresh.data_ptr(), buffer.data_ptr())

        release_event.complete = True
        acquired = pool.acquire(buffer, buffer.numel())

        self.assertEqual(acquired.data_ptr(), buffer.data_ptr())
        stats = pool.stats()
        self.assertEqual(stats["pending_buffers"], 0)
        self.assertEqual(stats["reuses"], 1)

    def test_all_gather_handle_reports_full_buffer_materialization_reuse(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        pool = FullParamBufferPool(max_cached_per_key=1)
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0, full_param_buffer_pool=pool)

        first_handle = flat_buffer.start_all_gather_full_params()
        flat_buffer.finish_all_gather_full_params(first_handle)
        flat_buffer.use_local_shards()
        flat_buffer.clear_full_params()
        second_handle = flat_buffer.start_all_gather_full_params()

        self.assertEqual(first_handle.param_materialization_kind, "single_rank_copy")
        self.assertEqual(first_handle.param_materialization_numel, 6)
        self.assertEqual(first_handle.param_materialization_bytes, 24)
        self.assertFalse(first_handle.param_materialization_reused)
        self.assertTrue(first_handle.param_materialization_rank_chunk_fast_path)
        self.assertTrue(first_handle.param_materialization_packed_full_order)
        self.assertTrue(second_handle.param_materialization_reused)

    def test_shrink_full_params_uses_pool_when_cache_capacity_exists(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        pool = FullParamBufferPool(max_cached_per_key=1)
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0, full_param_buffer_pool=pool)

        flat_buffer.all_gather_full_params()
        first_ptr = flat_buffer.full_buffer.data_ptr()
        flat_buffer.use_local_shards()

        flat_buffer.clear_full_params(shrink_storage=True)

        self.assertIsNone(flat_buffer.full_buffer)
        self.assertEqual(pool.stats()["cached_buffers"], 1)

        flat_buffer.all_gather_full_params()

        self.assertEqual(flat_buffer.full_buffer.data_ptr(), first_ptr)
        self.assertEqual(pool.stats()["reuses"], 1)

    def test_shrink_pending_backward_revival_keeps_storage_out_of_pool(self):
        plan = ShardPlan(total_numel=6, shard_sizes=(6,), shard_offsets=(0,))
        pool = FullParamBufferPool(max_cached_per_key=1)
        param_a = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        param_b = nn.Parameter(torch.arange(6, 12, dtype=torch.float32).view(2, 3))
        buffer_a = MatrixFlatBuffer([_managed_param(param_a)], plan, rank=0, full_param_buffer_pool=pool)
        buffer_b = MatrixFlatBuffer([_managed_param(param_b)], plan, rank=0, full_param_buffer_pool=pool)

        buffer_a.all_gather_full_params()
        self.assertEqual(buffer_a.full_param_storage_state, FullParamStorageState.FULL)
        # Simulates a param view captured by autograd for backward.
        saved_view = buffer_a.full_buffer[:6].view(2, 3)
        buffer_a.use_local_shards()
        buffer_a.clear_full_params(shrink_storage=True, pending_backward_revival=True)

        self.assertIsNotNone(buffer_a.full_buffer)
        self.assertEqual(buffer_a.full_buffer.untyped_storage().nbytes(), 0)
        self.assertEqual(buffer_a.full_param_storage_state, FullParamStorageState.SHRUNK_PENDING_BACKWARD)
        self.assertEqual(pool.stats()["cached_buffers"], 0)

        # A same-key unit materializing inside the forward->backward window
        # must not be handed A's pinned storage.
        buffer_b.all_gather_full_params()
        self.assertEqual(pool.stats()["reuses"], 0)
        self.assertNotEqual(
            buffer_b.full_buffer.untyped_storage().data_ptr(),
            buffer_a.full_buffer.untyped_storage().data_ptr(),
        )

        # Pre-backward revival resizes the same storage back up; the saved
        # view must observe A's params again.
        buffer_a.all_gather_full_params()
        self.assertEqual(buffer_a.full_param_storage_state, FullParamStorageState.FULL)
        self.assertEqual(saved_view.data_ptr(), buffer_a.full_buffer.data_ptr())
        torch.testing.assert_close(saved_view, torch.arange(6, dtype=torch.float32).view(2, 3))

    def test_full_release_during_pending_backward_revival_skips_pool(self):
        plan = ShardPlan(total_numel=6, shard_sizes=(6,), shard_offsets=(0,))
        pool = FullParamBufferPool(max_cached_per_key=1)
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0, full_param_buffer_pool=pool)

        flat_buffer.all_gather_full_params()
        flat_buffer.use_local_shards()
        flat_buffer.clear_full_params(shrink_storage=True, pending_backward_revival=True)

        stats = flat_buffer.clear_full_params()

        self.assertEqual(stats.kind, "released:pending_backward_revival")
        self.assertIsNone(flat_buffer.full_buffer)
        self.assertEqual(flat_buffer.full_param_storage_state, FullParamStorageState.RELEASED)
        self.assertEqual(pool.stats()["cached_buffers"], 0)

    def test_pending_backward_revival_requires_keeping_shrunk_tensor(self):
        plan = ShardPlan(total_numel=6, shard_sizes=(6,), shard_offsets=(0,))
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0)

        flat_buffer.all_gather_full_params()
        flat_buffer.use_local_shards()

        with self.assertRaises(ValueError):
            flat_buffer.clear_full_params(
                shrink_storage=True,
                keep_shrunk_tensor=False,
                pending_backward_revival=True,
            )

    def test_full_grad_buffer_maps_param_grad_views(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0)
        flat_buffer.all_gather_full_params()

        flat_buffer.prepare_full_grad_buffer()

        self.assertIsNotNone(flat_buffer.full_grad_buffer)
        self.assertTrue(flat_buffer.param_grads_alias_full_grad_buffer())
        self.assertEqual(param.grad.data_ptr(), flat_buffer.full_grad_buffer.data_ptr())
        param.grad.add_(1.0)
        torch.testing.assert_close(flat_buffer.full_grad_buffer, torch.ones(6))

    def test_cast_to_local_dtype_after_wait_defers_inner_wait(self):
        from matrix_fsdp.runtime.flat_buffer import _cast_to_local_dtype_after_wait

        source = torch.arange(4, dtype=torch.float32)
        inner_waits = []

        def inner_wait() -> torch.Tensor:
            inner_waits.append(True)
            return source

        inner = MatrixTensorCollectiveHandle(
            source,
            inner_wait,
            collective_kind="reduce_scatter",
            collective_backend="test_backend",
            collective_impl="test_impl",
            collective_numel=4,
            collective_bytes=16,
            collective_count=1,
            collective_sync_mode="work_wait",
        )
        inner.collective_phase_timings["enqueue_ms"] = 1.0
        out = torch.empty(4, dtype=torch.bfloat16)

        handle = _cast_to_local_dtype_after_wait(inner, out)

        self.assertFalse(handle._waited)
        self.assertEqual(inner_waits, [])
        self.assertIs(handle.tensor, out)

        result = handle.wait()

        self.assertIs(result, out)
        self.assertIs(handle.tensor, out)
        self.assertEqual(inner_waits, [True])
        self.assertEqual(result.dtype, torch.bfloat16)
        torch.testing.assert_close(result.float(), source)
        self.assertEqual(handle.collective_kind, "reduce_scatter")
        self.assertEqual(handle.collective_sync_mode, "work_wait")
        self.assertIs(handle.collective_phase_timings, inner.collective_phase_timings)

    def test_reduce_dtype_casts_communication_result_back_to_local_shard_dtype(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.bfloat16).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0, reduce_dtype=torch.float32)
        flat_buffer.all_gather_full_params()
        flat_buffer.prepare_full_grad_buffer()
        param.grad.copy_(torch.arange(6, dtype=torch.bfloat16).view(2, 3))

        local_grad_shard = flat_buffer.reduce_full_grads_to_local_shard()

        self.assertEqual(local_grad_shard.dtype, torch.bfloat16)
        torch.testing.assert_close(local_grad_shard.float(), torch.arange(6, dtype=torch.float32))

    def test_param_dtype_casts_full_params_without_casting_local_shard(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0, param_dtype=torch.bfloat16)

        flat_buffer.all_gather_full_params()

        self.assertEqual(flat_buffer.local_shard.dtype, torch.float32)
        self.assertEqual(flat_buffer.full_buffer.dtype, torch.bfloat16)
        self.assertEqual(param.dtype, torch.bfloat16)
        torch.testing.assert_close(param.float(), torch.arange(6, dtype=torch.float32).view(2, 3))

    def test_full_grad_buffer_accumulation_reuses_existing_storage(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0)
        flat_buffer.all_gather_full_params()
        flat_buffer.prepare_full_grad_buffer()
        flat_buffer.full_grad_buffer.copy_(torch.arange(6, dtype=torch.float32))
        first_ptr = flat_buffer.full_grad_buffer.data_ptr()
        param.grad = None

        reused = flat_buffer.prepare_full_grad_buffer(accumulate=True)

        self.assertTrue(reused)
        self.assertEqual(flat_buffer.full_grad_buffer.data_ptr(), first_ptr)
        self.assertTrue(flat_buffer.param_grads_alias_full_grad_buffer())
        torch.testing.assert_close(flat_buffer.full_grad_buffer, torch.arange(6, dtype=torch.float32))

    def test_grad_bucket_packs_rank_major_reduce_scatter_input(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(4, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(4, 6),
            shard_offsets=(0, 4),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)
        weight.grad = torch.arange(10, 16, dtype=torch.float32).view(2, 3)
        bias.grad = torch.arange(20, 24, dtype=torch.float32)

        bucket = flat_buffer.collect_grad_bucket()
        packed = build_reduce_scatter_input(bucket, flat_buffer.local_shard)

        self.assertIsNone(weight.grad)
        self.assertIsNone(bias.grad)
        torch.testing.assert_close(
            packed,
            torch.tensor(
                [
                    10.0,
                    11.0,
                    12.0,
                    13.0,
                    0.0,
                    0.0,
                    14.0,
                    15.0,
                    20.0,
                    21.0,
                    22.0,
                    23.0,
                ]
            ),
        )

    def test_grad_bucket_uses_flat_cat_fast_path_for_equal_contiguous_layout(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(4, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(5, 5),
            shard_offsets=(0, 5),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)
        weight.grad = torch.arange(10, 16, dtype=torch.float32).view(2, 3)
        bias.grad = torch.arange(20, 24, dtype=torch.float32)

        bucket = flat_buffer.collect_grad_bucket()
        packed = flat_buffer.local_shard.new_empty(bucket.world_size * bucket.max_shard_size)
        filled = fill_reduce_scatter_input(bucket, packed)

        self.assertTrue(_can_use_flat_cat_fast_path(bucket))
        self.assertEqual(classify_copy_in_layout(bucket), "flat_contiguous")
        self.assertEqual(filled.data_ptr(), packed.data_ptr())
        torch.testing.assert_close(
            filled,
            torch.tensor([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 20.0, 21.0, 22.0, 23.0]),
        )

    def test_grad_bucket_foreach_copy_matches_flat_cat_for_equal_contiguous_layout(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(4, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(5, 5),
            shard_offsets=(0, 5),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)
        weight.grad = torch.arange(10, 16, dtype=torch.float32).view(2, 3)
        bias.grad = torch.arange(20, 24, dtype=torch.float32)

        bucket = flat_buffer.collect_grad_bucket()
        expected = flat_buffer.local_shard.new_empty(bucket.world_size * bucket.max_shard_size)
        actual = flat_buffer.local_shard.new_empty(bucket.world_size * bucket.max_shard_size)

        fill_reduce_scatter_input(bucket, expected, backend="flat_cat")
        fill_reduce_scatter_input(bucket, actual, backend="foreach_copy")

        torch.testing.assert_close(actual, expected)

    def test_grad_bucket_chunk_cat_matches_segment_copy_for_fsdp2_style_layout(self):
        weight = nn.Parameter(torch.empty(5, dtype=torch.float32))
        bias = nn.Parameter(torch.empty(6, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        weight_grad = torch.arange(5, dtype=torch.float32)
        bias_grad = torch.arange(10, 16, dtype=torch.float32)
        rank_segments = (
            (
                LayoutSegment(0, 3, 0),
                LayoutSegment(5, 8, 3),
            ),
            (
                LayoutSegment(3, 5, 0),
                LayoutSegment(8, 11, 3),
            ),
        )
        bucket = MatrixGradBucket(
            param_grads=(
                BucketParamGrad(managed_params[0], weight_grad),
                BucketParamGrad(managed_params[1], bias_grad),
            ),
            total_numel=11,
            shard_sizes=(6, 6),
            rank_segments=rank_segments,
        )
        expected = torch.empty(12, dtype=torch.float32)
        actual = torch.empty(12, dtype=torch.float32)

        fill_reduce_scatter_input(bucket, expected, backend="segment_copy")
        fill_reduce_scatter_input(bucket, actual, backend="chunk_cat")

        self.assertTrue(_can_use_chunk_cat_fast_path(bucket))
        self.assertEqual(classify_copy_in_layout(bucket), "fsdp2_chunk")
        torch.testing.assert_close(
            actual,
            torch.tensor([0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 3.0, 4.0, 0.0, 13.0, 14.0, 15.0]),
        )
        torch.testing.assert_close(actual, expected)

    def test_grad_bucket_owner_cat_matches_segment_copy_for_whole_param_owner_layout(self):
        q = nn.Parameter(torch.empty(3, dtype=torch.float32))
        k = nn.Parameter(torch.empty(2, dtype=torch.float32))
        v = nn.Parameter(torch.empty(4, dtype=torch.float32))
        managed_params = _managed_params(("q", q), ("k", k), ("v", v))
        bucket = MatrixGradBucket(
            param_grads=(
                BucketParamGrad(managed_params[0], torch.tensor([1.0, 2.0, 3.0])),
                BucketParamGrad(managed_params[1], torch.tensor([4.0, 5.0])),
                BucketParamGrad(managed_params[2], torch.tensor([6.0, 7.0, 8.0, 9.0])),
            ),
            total_numel=9,
            shard_sizes=(5, 4),
            rank_segments=(
                (LayoutSegment(0, 5, 0),),
                (LayoutSegment(5, 9, 0),),
            ),
        )
        expected = torch.empty(10, dtype=torch.float32)
        actual = torch.empty(10, dtype=torch.float32)
        auto = torch.empty(10, dtype=torch.float32)

        fill_reduce_scatter_input(bucket, expected, backend="segment_copy")
        fill_reduce_scatter_input(bucket, actual, backend="owner_cat")
        fill_reduce_scatter_input(bucket, auto)

        self.assertTrue(_can_use_owner_param_cat_fast_path(bucket))
        self.assertEqual(classify_copy_in_layout(bucket), "owner_param_contiguous")
        torch.testing.assert_close(actual, torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0]))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(auto, expected)

    def test_grad_bucket_owner_cat_rejects_split_param_layout(self):
        weight = nn.Parameter(torch.empty(5, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight))
        bucket = MatrixGradBucket(
            param_grads=(BucketParamGrad(managed_params[0], torch.arange(5, dtype=torch.float32)),),
            total_numel=5,
            shard_sizes=(3, 2),
            rank_segments=(
                (LayoutSegment(0, 3, 0),),
                (LayoutSegment(3, 5, 0),),
            ),
        )

        self.assertFalse(_can_use_owner_param_cat_fast_path(bucket))
        self.assertEqual(classify_copy_in_layout(bucket), "generic_segment")
        with self.assertRaisesRegex(ValueError, "owner_cat"):
            fill_reduce_scatter_input(bucket, torch.empty(6, dtype=torch.float32), backend="owner_cat")

    def test_grad_bucket_classifies_padded_matrix_layout_as_generic_segment(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(4, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(4, 6),
            shard_offsets=(0, 4),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)
        weight.grad = torch.arange(10, 16, dtype=torch.float32).view(2, 3)
        bias.grad = torch.arange(20, 24, dtype=torch.float32)

        bucket = flat_buffer.collect_grad_bucket()

        self.assertEqual(classify_copy_in_layout(bucket), "generic_segment")

    def test_fsdp2_chunk_plan_local_shard_uses_rank_major_param_chunks(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32))
        bias = nn.Parameter(torch.arange(10, 14, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        layout = fsdp2_chunk_plan(managed_params, world_size=2)
        plan = layout.to_shard_plan()

        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=1)

        self.assertFalse(flat_buffer.placement_compatibility.compatible)
        torch.testing.assert_close(flat_buffer.local_shard, torch.tensor([3.0, 4.0, 5.0, 12.0, 13.0]))
        self.assertEqual(
            flat_buffer.local_segments,
            (LayoutSegment(3, 6, 0), LayoutSegment(8, 10, 3)),
        )

        packed = flat_buffer._pack_full_tensor_by_rank_segments(torch.cat((weight.detach(), bias.detach())))
        torch.testing.assert_close(
            packed,
            torch.tensor([0.0, 1.0, 2.0, 10.0, 11.0, 3.0, 4.0, 5.0, 12.0, 13.0]),
        )
        unpacked = flat_buffer._unpack_rank_shards_to_full_tensor(packed)
        torch.testing.assert_close(unpacked, torch.cat((weight.detach(), bias.detach())))

    def test_rank_ordered_unpack_reuses_gather_buffer(self):
        param = nn.Parameter(torch.arange(16, dtype=torch.float32))
        plan = ShardPlan(
            total_numel=16,
            shard_sizes=(4, 8, 4),
            shard_offsets=(0, 4, 12),
        )
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=1)
        gathered = torch.arange(16, dtype=torch.float32)

        unpacked = flat_buffer._unpack_rank_shards_to_full_tensor(gathered)

        self.assertEqual(unpacked.data_ptr(), gathered.data_ptr())
        torch.testing.assert_close(unpacked, gathered)

    def test_segment_runtime_unpack_copies_when_rank_order_differs_from_full_order(self):
        first = nn.Parameter(torch.arange(2, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 12, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(2, 2),
            shard_offsets=(0, 2),
            rank_segments=(
                (LayoutSegment(2, 4, 0),),
                (LayoutSegment(0, 2, 0),),
            ),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)
        packed = torch.tensor([20.0, 21.0, 10.0, 11.0])

        unpacked = flat_buffer._unpack_rank_shards_to_full_tensor(packed)

        self.assertNotEqual(unpacked.data_ptr(), packed.data_ptr())
        torch.testing.assert_close(unpacked, torch.tensor([10.0, 11.0, 20.0, 21.0]))

    def test_owner_broadcast_fast_path_accepts_whole_parameter_owner_layout(self):
        first = nn.Parameter(torch.arange(2, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 12, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(2, 2),
            shard_offsets=(0, 2),
            rank_segments=(
                (LayoutSegment(0, 2, 0),),
                (LayoutSegment(2, 4, 0),),
            ),
        )

        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, param_gather_strategy="owner_broadcast")

        self.assertTrue(flat_buffer._can_owner_broadcast_full_params())

    def test_communication_summary_reports_owner_custom_layout_cost(self):
        first = nn.Parameter(torch.arange(6, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 14, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(6, 4),
            shard_offsets=(0, 6),
            rank_segments=(
                (LayoutSegment(0, 6, 0),),
                (LayoutSegment(6, 10, 0),),
            ),
        )

        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, matrix_collective_backend="custom")
        with mock.patch("matrix_fsdp.kernels.native.native_kernel_available", return_value=True):
            summary = flat_buffer.communication_summary()

        self.assertEqual(summary["effective_param_gather_backend"], "owner_segment:custom")
        self.assertEqual(summary["param_buffer_type"], "elastic")
        self.assertEqual(summary["custom_allgatherv_policy"], "auto")
        self.assertEqual(summary["resolved_custom_allgatherv_impl"], "uneven_all_gather")
        self.assertEqual(summary["effective_grad_reduce_backend"], "uneven_reduce_scatter")
        self.assertEqual(summary["resolved_custom_reduce_scatterv_impl"], "uneven_reduce_scatter")
        self.assertTrue(summary["rank_chunk_fast_path"])
        self.assertTrue(summary["packed_rank_shards_are_full_tensor_order"])
        self.assertEqual(summary["segment_count"], 2)
        self.assertEqual(summary["padding_waste_numel"], 2)
        self.assertAlmostEqual(summary["padding_waste_ratio"], 0.2)
        self.assertAlmostEqual(summary["owner_imbalance_ratio"], 1.2)

    def test_owner_broadcast_fast_path_rejects_split_parameter_layout(self):
        param = nn.Parameter(torch.arange(4, dtype=torch.float32))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(2, 2),
            shard_offsets=(0, 2),
            rank_segments=(
                (LayoutSegment(0, 2, 0),),
                (LayoutSegment(2, 4, 0),),
            ),
        )

        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0)

        self.assertFalse(flat_buffer._can_owner_broadcast_full_params())

    def test_owner_layout_grad_bucket_uses_compact_rank_chunks(self):
        first = nn.Parameter(torch.arange(3, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 11, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(3, 1),
            shard_offsets=(0, 3),
            rank_segments=(
                (LayoutSegment(0, 3, 0),),
                (LayoutSegment(3, 4, 0),),
            ),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)

        self.assertTrue(flat_buffer.prepare_grad_bucket())

        self.assertTrue(flat_buffer.grad_bucket_input_is_compact)
        self.assertEqual(flat_buffer.grad_bucket_input.numel(), 4)
        self.assertEqual(first.grad.untyped_storage().data_ptr(), flat_buffer.grad_bucket_input.untyped_storage().data_ptr())
        self.assertEqual(second.grad.untyped_storage().data_ptr(), flat_buffer.grad_bucket_input.untyped_storage().data_ptr())

        first.grad.copy_(torch.tensor([1.0, 2.0, 3.0]))
        second.grad.copy_(torch.tensor([4.0]))
        bucket = flat_buffer.collect_grad_bucket()

        self.assertTrue(bucket.packed_input_is_compact)
        torch.testing.assert_close(bucket.packed_input, torch.tensor([1.0, 2.0, 3.0, 4.0]))

    def test_torch_collective_backend_keeps_padded_grad_bucket_for_owner_layout(self):
        first = nn.Parameter(torch.arange(3, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 11, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(3, 1),
            shard_offsets=(0, 3),
            rank_segments=(
                (LayoutSegment(0, 3, 0),),
                (LayoutSegment(3, 4, 0),),
            ),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, matrix_collective_backend="torch")

        self.assertTrue(flat_buffer.prepare_grad_bucket())

        self.assertFalse(flat_buffer.grad_bucket_input_is_compact)
        self.assertEqual(flat_buffer.grad_bucket_input.numel(), 6)

    def test_custom_collective_backend_uses_compact_owner_grad_bucket_fallback(self):
        first = nn.Parameter(torch.arange(3, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 11, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(3, 1),
            shard_offsets=(0, 3),
            rank_segments=(
                (LayoutSegment(0, 3, 0),),
                (LayoutSegment(3, 4, 0),),
            ),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, matrix_collective_backend="custom")

        self.assertTrue(flat_buffer.prepare_grad_bucket())

        self.assertTrue(flat_buffer.grad_bucket_input_is_compact)
        self.assertEqual(flat_buffer.grad_bucket_input.numel(), 4)

    def test_owner_copy_in_uses_transient_compact_workspace_by_default(self):
        first = nn.Parameter(torch.arange(3, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 11, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(3, 1),
            shard_offsets=(0, 3),
            rank_segments=(
                (LayoutSegment(0, 3, 0),),
                (LayoutSegment(3, 4, 0),),
            ),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, matrix_collective_backend="custom")
        first.grad = torch.tensor([1.0, 2.0, 3.0])
        second.grad = torch.tensor([4.0])
        captured = {}

        def fake_reduce(packed_rank_chunks, shard_sizes, rank, **kwargs):
            captured["packed"] = packed_rank_chunks.clone()
            captured["compact"] = kwargs["compact"]
            captured["shard_sizes"] = shard_sizes
            local_grad_shard = packed_rank_chunks[: shard_sizes[rank]].clone()
            return MatrixTensorCollectiveHandle(local_grad_shard, lambda: local_grad_shard, _waited=True)

        bucket = flat_buffer.collect_grad_bucket()
        with mock.patch("matrix_fsdp.runtime.flat_buffer.reduce_scatterv_owner_rank_chunks_1d_async", fake_reduce):
            result = flat_buffer.start_reduce_grad_bucket_to_local_shard_with_stats(bucket)
            torch.testing.assert_close(result.handle.wait(), torch.tensor([1.0, 2.0, 3.0]))

        self.assertEqual(result.stats.layout_kind, "compact_owner")
        self.assertEqual(result.stats.packed_numel, 4)
        self.assertEqual(result.stats.packed_bytes, 16)
        self.assertEqual(result.stats.workspace_kind, "compact_rank_chunks")
        self.assertEqual(result.stats.workspace_numel, 4)
        self.assertEqual(result.stats.workspace_padding_waste_numel, 0)
        self.assertFalse(result.stats.workspace_persistent)
        self.assertTrue(captured["compact"])
        self.assertEqual(captured["shard_sizes"], (3, 1))
        torch.testing.assert_close(captured["packed"], torch.tensor([1.0, 2.0, 3.0, 4.0]))
        self.assertEqual(flat_buffer.elastic_param_buffer.workspace.stats()["workspace_acquire_count"], 1)
        persistent_stats = flat_buffer.elastic_param_buffer.persistent_workspace_stats()
        self.assertEqual(persistent_stats["persistent_workspace_acquire_count"], 0)
        self.assertEqual(persistent_stats["persistent_workspace_allocate_count"], 0)
        self.assertEqual(persistent_stats["persistent_workspace_allocated_numel"], 0)
        self.assertEqual(persistent_stats["persistent_workspace_in_use_tensors"], 0)

    def test_compact_owner_copy_in_zeros_missing_grad_ranges(self):
        first = nn.Parameter(torch.arange(3, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 11, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(3, 1),
            shard_offsets=(0, 3),
            rank_segments=(
                (LayoutSegment(0, 3, 0),),
                (LayoutSegment(3, 4, 0),),
            ),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, matrix_collective_backend="custom")
        packed = torch.full((4,), -1.0)
        bucket = MatrixGradBucket(
            param_grads=(BucketParamGrad(managed_params[0], torch.tensor([1.0, 2.0, 3.0])),),
            total_numel=4,
            shard_sizes=(3, 1),
            rank_segments=plan.rank_segments,
        )

        flat_buffer._fill_compact_owner_reduce_scatter_input(bucket, packed)

        torch.testing.assert_close(packed, torch.tensor([1.0, 2.0, 3.0, 0.0]))

    def test_owner_copy_in_uses_persistent_compact_workspace_when_cache_enabled(self):
        first = nn.Parameter(torch.arange(3, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 11, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(3, 1),
            shard_offsets=(0, 3),
            rank_segments=(
                (LayoutSegment(0, 3, 0),),
                (LayoutSegment(3, 4, 0),),
            ),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, matrix_collective_backend="custom")
        flat_buffer.set_elastic_workspace_cache_limit(1)
        first.grad = torch.tensor([1.0, 2.0, 3.0])
        second.grad = torch.tensor([4.0])

        def fake_reduce(packed_rank_chunks, shard_sizes, rank, **kwargs):
            local_grad_shard = packed_rank_chunks[: shard_sizes[rank]].clone()
            return MatrixTensorCollectiveHandle(local_grad_shard, lambda: local_grad_shard, _waited=True)

        bucket = flat_buffer.collect_grad_bucket()
        with mock.patch("matrix_fsdp.runtime.flat_buffer.reduce_scatterv_owner_rank_chunks_1d_async", fake_reduce):
            result = flat_buffer.start_reduce_grad_bucket_to_local_shard_with_stats(bucket)
            torch.testing.assert_close(result.handle.wait(), torch.tensor([1.0, 2.0, 3.0]))

        self.assertTrue(result.stats.workspace_persistent)
        self.assertEqual(flat_buffer.elastic_param_buffer.workspace.stats()["workspace_acquire_count"], 0)
        persistent_stats = flat_buffer.elastic_param_buffer.persistent_workspace_stats()
        self.assertEqual(persistent_stats["persistent_workspace_acquire_count"], 1)
        self.assertEqual(persistent_stats["persistent_workspace_allocate_count"], 1)
        self.assertEqual(persistent_stats["persistent_workspace_allocated_numel"], 4)
        self.assertEqual(persistent_stats["persistent_workspace_in_use_tensors"], 0)

    def test_owner_all_gather_handle_reports_materialization_layout(self):
        first = nn.Parameter(torch.arange(3, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 11, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(3, 1),
            shard_offsets=(0, 3),
            rank_segments=(
                (LayoutSegment(0, 3, 0),),
                (LayoutSegment(3, 4, 0),),
            ),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, matrix_collective_backend="custom")

        captured = {}

        def fake_all_gatherv(*args, **kwargs):
            captured["rank_segments"] = args[2]
            captured["coalesced_rank_segments"] = kwargs["coalesced_rank_segments"]
            captured["rank_chunk_shard_sizes"] = kwargs["rank_chunk_shard_sizes"]
            captured["rank_chunk_segments"] = kwargs["rank_chunk_segments"]
            return MatrixCollectiveHandle(lambda: args[1])

        with (
            mock.patch.object(flat_buffer, "_is_single_rank_shard_group", return_value=False),
            mock.patch("matrix_fsdp.runtime.flat_buffer.all_gatherv_rank_segments_1d_into_async", fake_all_gatherv),
        ):
            handle = flat_buffer.start_all_gather_full_params()

        self.assertEqual(handle.param_materialization_kind, "owner_segment:custom")
        self.assertEqual(handle.param_materialization_numel, 4)
        self.assertEqual(handle.param_materialization_bytes, 16)
        self.assertFalse(handle.param_materialization_reused)
        self.assertTrue(handle.param_materialization_rank_chunk_fast_path)
        self.assertTrue(handle.param_materialization_packed_full_order)
        self.assertIs(captured["rank_segments"], flat_buffer.elastic_param_buffer.communication_plan.rank_segments)
        self.assertIs(
            captured["coalesced_rank_segments"],
            flat_buffer.elastic_param_buffer.communication_plan.coalesced_rank_segments,
        )
        self.assertEqual(captured["rank_chunk_shard_sizes"], (3, 1))
        self.assertEqual(
            captured["rank_chunk_segments"],
            (
                (LayoutSegment(0, 3, 0),),
                (LayoutSegment(3, 4, 0),),
            ),
        )

    def test_custom_collective_prefetch_skip_is_backend_aware(self):
        first = nn.Parameter(torch.arange(3, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 11, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(3, 1),
            shard_offsets=(0, 3),
            rank_segments=(
                (LayoutSegment(0, 3, 0),),
                (LayoutSegment(3, 4, 0),),
            ),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, matrix_collective_backend="custom")

        with mock.patch.dict("os.environ", {"MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL": "native_sendrecv"}), mock.patch(
            "matrix_fsdp.kernels.custom_collectives.native_kernel_available",
            return_value=True,
        ):
            self.assertIsNone(flat_buffer.owner_segment_prefetch_skip_reason())
        with mock.patch.dict(
            "os.environ",
            {"MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL": "native_group_broadcast"},
        ), mock.patch(
            "matrix_fsdp.kernels.custom_collectives.native_kernel_available",
            return_value=False,
        ):
            self.assertEqual(
                flat_buffer.owner_segment_prefetch_skip_reason(),
                "custom_allgatherv:native_group_broadcast",
            )
        with mock.patch.dict(
            "os.environ",
            {"MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL": "native_group_broadcast"},
        ), mock.patch(
            "matrix_fsdp.kernels.custom_collectives.native_kernel_available",
            return_value=True,
        ):
            self.assertIsNone(flat_buffer.owner_segment_prefetch_skip_reason())
        with mock.patch.dict(
            "os.environ",
            {
                "MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL": "native_group_broadcast",
                "MATRIX_FSDP_OWNER_SEGMENT_PREFETCH": "on",
            },
        ):
            self.assertIsNone(flat_buffer.owner_segment_prefetch_skip_reason())
        with mock.patch.dict(
            "os.environ",
            {
                "MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL": "native_sendrecv",
                "MATRIX_FSDP_OWNER_SEGMENT_PREFETCH": "on",
            },
        ):
            self.assertIsNone(flat_buffer.owner_segment_prefetch_skip_reason())

    def test_custom_collective_prefetch_skips_native_sendrecv_for_non_chunk_layout(self):
        first = nn.Parameter(torch.arange(2, dtype=torch.float32))
        second = nn.Parameter(torch.arange(10, 12, dtype=torch.float32))
        third = nn.Parameter(torch.arange(20, 22, dtype=torch.float32))
        managed_params = _managed_params(("first", first), ("second", second), ("third", third))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(4, 2),
            shard_offsets=(0, 4),
            rank_segments=(
                (
                    LayoutSegment(0, 2, 0),
                    LayoutSegment(4, 6, 2),
                ),
                (LayoutSegment(2, 4, 0),),
            ),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, matrix_collective_backend="custom")

        with mock.patch.dict("os.environ", {"MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL": "native_sendrecv"}), mock.patch(
            "matrix_fsdp.kernels.custom_collectives.native_kernel_available",
            return_value=True,
        ):
            self.assertEqual(
                flat_buffer.owner_segment_prefetch_skip_reason(),
                "custom_allgatherv:native_sendrecv",
            )

    def test_flat_buffer_rejects_unknown_matrix_collective_backend(self):
        param = nn.Parameter(torch.arange(4, dtype=torch.float32))
        plan = ShardPlan(
            total_numel=4,
            shard_sizes=(4,),
            shard_offsets=(0,),
        )

        with self.assertRaisesRegex(ValueError, "matrix_collective_backend"):
            MatrixFlatBuffer([_managed_param(param)], plan, rank=0, matrix_collective_backend="unknown")

    def test_grad_bucket_can_prepare_zero_copy_param_grad_views(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(4, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(5, 5),
            shard_offsets=(0, 5),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)

        self.assertTrue(flat_buffer.prepare_grad_bucket())
        self.assertIsNotNone(flat_buffer.grad_bucket_input)
        self.assertEqual(weight.grad.untyped_storage().data_ptr(), flat_buffer.grad_bucket_input.untyped_storage().data_ptr())
        self.assertEqual(bias.grad.untyped_storage().data_ptr(), flat_buffer.grad_bucket_input.untyped_storage().data_ptr())

        weight.grad.copy_(torch.arange(10, 16, dtype=torch.float32).view(2, 3))
        bias.grad.copy_(torch.arange(20, 24, dtype=torch.float32))
        bucket = flat_buffer.collect_grad_bucket()

        self.assertIsNone(weight.grad)
        self.assertIsNone(bias.grad)
        self.assertIsNotNone(bucket.packed_input)
        torch.testing.assert_close(
            bucket.packed_input,
            torch.tensor([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 20.0, 21.0, 22.0, 23.0]),
        )

    def test_grad_bucket_accumulation_reuses_packed_views(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(4, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(5, 5),
            shard_offsets=(0, 5),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)

        self.assertTrue(flat_buffer.prepare_grad_bucket())
        self.assertIsNotNone(flat_buffer.grad_bucket_input)
        packed = flat_buffer.grad_bucket_input
        weight.grad.copy_(torch.arange(10, 16, dtype=torch.float32).view(2, 3))
        bias.grad.copy_(torch.arange(20, 24, dtype=torch.float32))
        expected_after_first = packed.clone()

        weight.grad = None
        bias.grad = None
        self.assertTrue(flat_buffer.prepare_grad_bucket(accumulate=True))
        self.assertEqual(flat_buffer.grad_bucket_input.data_ptr(), packed.data_ptr())
        torch.testing.assert_close(flat_buffer.grad_bucket_input, expected_after_first)
        self.assertEqual(weight.grad.untyped_storage().data_ptr(), packed.untyped_storage().data_ptr())
        self.assertEqual(bias.grad.untyped_storage().data_ptr(), packed.untyped_storage().data_ptr())

        weight.grad.add_(1.0)
        bias.grad.add_(2.0)
        bucket = flat_buffer.collect_grad_bucket()

        self.assertIsNotNone(bucket.packed_input)
        torch.testing.assert_close(
            bucket.packed_input,
            torch.tensor([11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 22.0, 23.0, 24.0, 25.0]),
        )

    def test_grad_bucket_zero_copy_declines_noncontiguous_padded_param_layout(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(4, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(4, 6),
            shard_offsets=(0, 4),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)

        self.assertFalse(flat_buffer.prepare_grad_bucket())
        self.assertIsNone(flat_buffer.grad_bucket_input)
        self.assertIsNone(weight.grad)
        self.assertIsNone(bias.grad)

    def test_grad_bucket_single_rank_reduce_maps_local_grad_shard(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(4, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(10,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)
        weight.grad = torch.arange(10, 16, dtype=torch.float32).view(2, 3)
        bias.grad = torch.arange(20, 24, dtype=torch.float32)

        bucket = flat_buffer.collect_grad_bucket()
        flat_buffer.use_local_shards()
        local_grad_shard = flat_buffer.reduce_grad_bucket_to_local_shard(bucket)
        flat_buffer.use_local_grad_shard(local_grad_shard)

        torch.testing.assert_close(
            local_grad_shard,
            torch.tensor([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 20.0, 21.0, 22.0, 23.0]),
        )
        self.assertIsNotNone(flat_buffer.local_grad_shard)
        self.assertEqual(weight.grad.data_ptr(), flat_buffer.local_grad_shard.data_ptr())

    def test_grad_bucket_reduce_start_stats_reports_copy_in_and_layout(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(4, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(10,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0)
        weight.grad = torch.arange(10, 16, dtype=torch.float32).view(2, 3)
        bias.grad = torch.arange(20, 24, dtype=torch.float32)

        bucket = flat_buffer.collect_grad_bucket()
        result = flat_buffer.start_reduce_grad_bucket_to_local_shard_with_stats(bucket)

        self.assertEqual(result.stats.layout_kind, "flat_contiguous")
        self.assertTrue(result.stats.needs_copy_in)
        self.assertGreaterEqual(result.stats.copy_in_ms, 0.0)
        self.assertGreaterEqual(result.stats.reduce_scatter_enqueue_ms, 0.0)
        self.assertEqual(result.stats.packed_numel, 10)
        self.assertEqual(result.stats.packed_bytes, 40)
        torch.testing.assert_close(
            result.handle.wait(),
            torch.tensor([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 20.0, 21.0, 22.0, 23.0]),
        )

    def test_grad_bucket_copy_in_reuses_static_workspace_after_wait(self):
        weight = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        bias = nn.Parameter(torch.arange(4, dtype=torch.float32))
        managed_params = _managed_params(("weight", weight), ("bias", bias))
        plan = ShardPlan(
            total_numel=10,
            shard_sizes=(10,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer(managed_params, plan, rank=0, param_gather_strategy="matrix_all_gather")

        for _ in range(2):
            weight.grad = torch.arange(10, 16, dtype=torch.float32).view(2, 3)
            bias.grad = torch.arange(20, 24, dtype=torch.float32)
            bucket = flat_buffer.collect_grad_bucket()
            result = flat_buffer.start_reduce_grad_bucket_to_local_shard_with_stats(bucket)
            self.assertTrue(result.stats.needs_copy_in)
            torch.testing.assert_close(
                result.handle.wait(),
                torch.tensor([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 20.0, 21.0, 22.0, 23.0]),
            )

        stats = flat_buffer.static_param_buffer.workspace.stats()

        self.assertEqual(stats["workspace_acquire_count"], 2)
        self.assertEqual(stats["workspace_allocate_count"], 1)
        self.assertEqual(stats["workspace_reuse_count"], 1)
        self.assertEqual(stats["workspace_in_use_tensors"], 0)
        self.assertEqual(flat_buffer.elastic_param_buffer.workspace.stats()["workspace_acquire_count"], 0)

    def test_local_grad_shard_is_tracked_and_cleared(self):
        param = nn.Parameter(torch.arange(6, dtype=torch.float32).view(2, 3))
        plan = ShardPlan(
            total_numel=6,
            shard_sizes=(6,),
            shard_offsets=(0,),
        )
        flat_buffer = MatrixFlatBuffer([_managed_param(param)], plan, rank=0)
        local_grad_shard = torch.arange(6, dtype=torch.float32)

        flat_buffer.use_local_grad_shard(local_grad_shard)

        self.assertIs(flat_buffer.local_grad_shard, local_grad_shard)
        self.assertEqual(param.grad.data_ptr(), local_grad_shard.data_ptr())

        flat_buffer.clear_local_grad_shard()

        self.assertIsNone(flat_buffer.local_grad_shard)

    def test_direct_all_gather_fast_path_requires_equal_contiguous_rank_segments(self):
        param = nn.Parameter(torch.arange(8, dtype=torch.float32))
        direct_plan = ShardPlan(
            total_numel=8,
            shard_sizes=(4, 4),
            shard_offsets=(0, 4),
        )

        self.assertTrue(MatrixFlatBuffer([_managed_param(param)], direct_plan, rank=0)._can_direct_all_gather_full_params())


if __name__ == "__main__":
    unittest.main()
