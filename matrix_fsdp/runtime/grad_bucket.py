from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import torch

from matrix_fsdp.core.layout import LayoutSegment
from matrix_fsdp.core.managed_param import ManagedParam

CopyInBackend = Literal["auto", "flat_cat", "foreach_copy", "chunk_cat", "owner_cat", "segment_copy"]
CopyInLayoutKind = Literal["flat_contiguous", "fsdp2_chunk", "owner_param_contiguous", "generic_segment"]


@dataclass(frozen=True)
class BucketParamGrad:
    managed_param: ManagedParam
    grad: torch.Tensor


@dataclass(frozen=True)
class MatrixGradBucket:
    param_grads: tuple[BucketParamGrad, ...]
    total_numel: int
    shard_sizes: tuple[int, ...]
    rank_segments: tuple[tuple[LayoutSegment, ...], ...]
    packed_input: torch.Tensor | None = None
    packed_input_is_compact: bool = False

    @property
    def world_size(self) -> int:
        return len(self.shard_sizes)

    @cached_property
    def max_shard_size(self) -> int:
        return max(self.shard_sizes, default=0)

    @property
    def has_grads(self) -> bool:
        return bool(self.param_grads) or self.packed_input is not None


def build_reduce_scatter_input(
    bucket: MatrixGradBucket,
    reference: torch.Tensor,
    *,
    backend: CopyInBackend = "auto",
) -> torch.Tensor:
    """
    Packs full parameter gradients into rank-major reduce-scatter chunks.

    The output layout is ``[rank0_padded_chunk, rank1_padded_chunk, ...]``.
    Each rank chunk follows the runtime matrix layout's local offsets and is
    padded to the maximum local shard size so that ``reduce_scatter_tensor`` can
    consume equal-sized chunks.
    """
    if bucket.world_size == 0:
        raise ValueError("MatrixGradBucket requires at least one rank.")
    if bucket.packed_input is not None:
        return bucket.packed_input
    packed = reference.new_empty(bucket.world_size * bucket.max_shard_size)
    return fill_reduce_scatter_input(bucket, packed, backend=backend)


def new_reduce_scatter_input(bucket: MatrixGradBucket, reference: torch.Tensor) -> torch.Tensor:
    if bucket.world_size == 0:
        raise ValueError("MatrixGradBucket requires at least one rank.")
    return reference.new_empty(bucket.world_size * bucket.max_shard_size)


def fill_reduce_scatter_input(
    bucket: MatrixGradBucket,
    packed: torch.Tensor,
    *,
    backend: CopyInBackend = "auto",
) -> torch.Tensor:
    if bucket.world_size == 0:
        raise ValueError("MatrixGradBucket requires at least one rank.")
    expected_numel = bucket.world_size * bucket.max_shard_size
    if packed.ndim != 1:
        raise ValueError(f"packed must be 1D, got shape {tuple(packed.shape)}.")
    if packed.numel() != expected_numel:
        raise ValueError(f"packed has {packed.numel()} elements, expected {expected_numel}.")
    if backend not in ("auto", "flat_cat", "foreach_copy", "chunk_cat", "owner_cat", "segment_copy"):
        raise ValueError(
            "backend must be 'auto', 'flat_cat', 'foreach_copy', 'chunk_cat', 'owner_cat', or 'segment_copy'."
        )
    plan = _copy_in_plan(bucket)
    layout_kind = plan.layout_kind
    can_use_flat_fast_path = layout_kind == "flat_contiguous"
    can_use_chunk_cat_fast_path = layout_kind == "fsdp2_chunk"
    can_use_owner_cat_fast_path = layout_kind == "owner_param_contiguous"
    owner_runs = plan.owner_runs
    if backend == "owner_cat" and owner_runs is None:
        # Explicit owner_cat requests may target buckets that also satisfy an
        # earlier fast path, so resolve the runs directly.
        owner_runs = _owner_param_runs_by_rank(bucket)
        can_use_owner_cat_fast_path = owner_runs is not None
    if backend in ("flat_cat", "foreach_copy") and not can_use_flat_fast_path:
        raise ValueError(f"{backend} backend requires an equal, rank-contiguous flat bucket layout.")
    if backend == "chunk_cat" and not can_use_chunk_cat_fast_path:
        raise ValueError("chunk_cat backend requires an FSDP2-style per-parameter chunk bucket layout.")
    if backend == "owner_cat" and not can_use_owner_cat_fast_path:
        raise ValueError("owner_cat backend requires whole-parameter owner-contiguous rank segments.")
    if backend == "foreach_copy" and not hasattr(torch, "_foreach_copy_"):
        raise RuntimeError("foreach_copy backend requires torch._foreach_copy_.")
    if backend == "chunk_cat" and not hasattr(torch, "_chunk_cat"):
        raise RuntimeError("chunk_cat backend requires torch._chunk_cat.")
    if backend == "foreach_copy":
        _foreach_copy_flat_grads(bucket, packed)
        return packed
    if backend == "flat_cat" or (backend == "auto" and can_use_flat_fast_path):
        torch.cat([param_grad.grad.reshape(-1) for param_grad in bucket.param_grads], out=packed)
        return packed
    if backend == "chunk_cat" or (backend == "auto" and can_use_chunk_cat_fast_path):
        _chunk_cat_param_grads(bucket, packed)
        return packed
    if backend == "owner_cat" or (backend == "auto" and can_use_owner_cat_fast_path and packed.is_cuda):
        _owner_cat_param_grads(bucket, packed, owner_runs)
        return packed
    packed.zero_()
    packed_2d = packed.view(bucket.world_size, bucket.max_shard_size)
    for param_grad in bucket.param_grads:
        mp = param_grad.managed_param
        grad = param_grad.grad.reshape(-1)
        if grad.numel() != mp.numel:
            raise RuntimeError(
                f"Gradient for {mp.fqn} has {grad.numel()} elements, expected {mp.numel}."
            )
        _copy_param_grad_to_rank_chunks(packed_2d, mp, grad, bucket.rank_segments)
    return packed


def classify_copy_in_layout(bucket: MatrixGradBucket) -> CopyInLayoutKind:
    return _copy_in_plan(bucket).layout_kind


@dataclass(frozen=True)
class _CopyInPlan:
    layout_kind: CopyInLayoutKind
    # Per-rank runs of (local_start, param indices into bucket.param_grads);
    # only populated for the owner_param_contiguous layout.
    owner_runs: tuple[tuple[tuple[int, tuple[int, ...]], ...], ...] | None


_COPY_IN_PLAN_CACHE: dict[tuple, _CopyInPlan] = {}


def _bucket_structure_key(bucket: MatrixGradBucket) -> tuple:
    return (
        bucket.total_numel,
        bucket.shard_sizes,
        bucket.rank_segments,
        tuple((pg.managed_param.offset, pg.managed_param.end, pg.managed_param.numel) for pg in bucket.param_grads),
    )


def _copy_in_plan(bucket: MatrixGradBucket) -> _CopyInPlan:
    for param_grad in bucket.param_grads:
        if param_grad.grad.numel() != param_grad.managed_param.numel:
            # Mis-shaped grads must keep flowing through the generic path so the
            # per-param validation there raises the descriptive error.
            return _build_copy_in_plan(bucket)
    key = _bucket_structure_key(bucket)
    plan = _COPY_IN_PLAN_CACHE.get(key)
    if plan is None:
        plan = _build_copy_in_plan(bucket)
        _COPY_IN_PLAN_CACHE[key] = plan
    return plan


def _build_copy_in_plan(bucket: MatrixGradBucket) -> _CopyInPlan:
    if _can_use_flat_cat_fast_path(bucket):
        return _CopyInPlan("flat_contiguous", None)
    if _can_use_chunk_cat_fast_path(bucket):
        return _CopyInPlan("fsdp2_chunk", None)
    owner_runs = _owner_param_runs_by_rank(bucket)
    if owner_runs is not None:
        return _CopyInPlan("owner_param_contiguous", owner_runs)
    return _CopyInPlan("generic_segment", None)


def _can_use_flat_cat_fast_path(bucket: MatrixGradBucket) -> bool:
    if not bucket.param_grads:
        return False
    if len(set(bucket.shard_sizes)) != 1:
        return False

    cursor = 0
    for shard_size, segments in zip(bucket.shard_sizes, bucket.rank_segments):
        if len(segments) != 1:
            return False
        segment = segments[0]
        if segment.local_start != 0:
            return False
        if segment.global_start != cursor or segment.global_end != cursor + shard_size:
            return False
        cursor = segment.global_end
    if cursor != bucket.total_numel:
        return False

    cursor = 0
    for param_grad in bucket.param_grads:
        mp = param_grad.managed_param
        grad = param_grad.grad.reshape(-1)
        if mp.offset != cursor or mp.end != cursor + mp.numel:
            return False
        if grad.numel() != mp.numel:
            return False
        cursor = mp.end
    return cursor == bucket.total_numel


def _can_use_chunk_cat_fast_path(bucket: MatrixGradBucket) -> bool:
    if not bucket.param_grads or bucket.world_size == 0:
        return False

    chunk_offsets = []
    local_cursor = 0
    for param_grad in bucket.param_grads:
        mp = param_grad.managed_param
        grad = param_grad.grad.reshape(-1)
        if grad.numel() != mp.numel or mp.end != mp.offset + mp.numel:
            return False
        padded_chunk_size = _ceil_div(mp.numel, bucket.world_size)
        chunk_offsets.append((mp, local_cursor, padded_chunk_size))
        local_cursor += padded_chunk_size

    if bucket.max_shard_size != local_cursor:
        return False
    if any(shard_size != local_cursor for shard_size in bucket.shard_sizes):
        return False

    expected_rank_segments = []
    for rank in range(bucket.world_size):
        rank_segments = []
        for mp, local_start, padded_chunk_size in chunk_offsets:
            global_start = mp.offset + rank * padded_chunk_size
            global_end = min(mp.end, global_start + padded_chunk_size)
            if global_start < global_end:
                rank_segments.append(LayoutSegment(global_start, global_end, local_start))
        expected_rank_segments.append(tuple(rank_segments))
    return bucket.rank_segments == tuple(expected_rank_segments)


def _can_use_owner_param_cat_fast_path(bucket: MatrixGradBucket) -> bool:
    if not bucket.param_grads or bucket.world_size == 0:
        return False
    return _owner_param_runs_by_rank(bucket) is not None


def _foreach_copy_flat_grads(bucket: MatrixGradBucket, packed: torch.Tensor) -> None:
    dst_views = []
    src_views = []
    for param_grad in bucket.param_grads:
        mp = param_grad.managed_param
        dst_views.append(packed[mp.offset : mp.end])
        src_views.append(param_grad.grad.reshape(-1))
    torch._foreach_copy_(dst_views, src_views)


def _chunk_cat_param_grads(bucket: MatrixGradBucket, packed: torch.Tensor) -> None:
    out = packed.view(bucket.world_size, bucket.max_shard_size)
    torch._chunk_cat([param_grad.grad.reshape(-1) for param_grad in bucket.param_grads], 0, bucket.world_size, out=out)


def _owner_cat_param_grads(
    bucket: MatrixGradBucket,
    packed: torch.Tensor,
    runs_by_rank: tuple[tuple[tuple[int, tuple[int, ...]], ...], ...] | None = None,
) -> None:
    if runs_by_rank is None:
        runs_by_rank = _owner_param_runs_by_rank(bucket)
    if runs_by_rank is None:
        raise RuntimeError("owner_cat backend requires whole-parameter owner-contiguous rank segments.")
    packed.zero_()
    out = packed.view(bucket.world_size, bucket.max_shard_size)
    param_grads = bucket.param_grads
    for rank, runs in enumerate(runs_by_rank):
        for local_start, param_indices in runs:
            chunks = [param_grads[index].grad.reshape(-1) for index in param_indices]
            numel = sum(chunk.numel() for chunk in chunks)
            dst = out[rank, local_start : local_start + numel]
            if len(chunks) == 1:
                dst.copy_(chunks[0])
            else:
                torch.cat(chunks, out=dst)


def _owner_param_runs_by_rank(bucket: MatrixGradBucket) -> tuple[tuple[tuple[int, tuple[int, ...]], ...], ...] | None:
    if bucket.world_size == 0:
        return None
    param_index_by_offset: dict[int, int] = {}
    copied_param_count = 0
    for index, param_grad in enumerate(bucket.param_grads):
        mp = param_grad.managed_param
        if param_grad.grad.numel() != mp.numel or mp.end != mp.offset + mp.numel:
            return None
        if mp.offset in param_index_by_offset:
            return None
        param_index_by_offset[mp.offset] = index

    param_grads = bucket.param_grads
    runs_by_rank: list[tuple[tuple[int, tuple[int, ...]], ...]] = []
    for segments in bucket.rank_segments:
        rank_runs: list[tuple[int, tuple[int, ...]]] = []
        for segment in segments:
            cursor = segment.global_start
            local_cursor = segment.local_start
            run_start: int | None = None
            run_indices: list[int] = []
            while cursor < segment.global_end:
                param_index = param_index_by_offset.get(cursor)
                if param_index is None:
                    return None
                mp = param_grads[param_index].managed_param
                if mp.end > segment.global_end:
                    return None
                if run_start is None:
                    run_start = local_cursor
                run_indices.append(param_index)
                cursor = mp.end
                local_cursor += mp.numel
                copied_param_count += 1
            if run_start is not None:
                rank_runs.append((run_start, tuple(run_indices)))
        runs_by_rank.append(tuple(rank_runs))
    if copied_param_count != len(bucket.param_grads):
        return None
    return tuple(runs_by_rank)


@dataclass(frozen=True)
class CompactOwnerCopyPlan:
    covers_workspace: bool
    # Contiguous destination runs of (dst_start, dst_end, param indices into
    # the bucket's param_grads tuple, ordered by destination offset).
    runs: tuple[tuple[int, int, tuple[int, ...]], ...]


def build_compact_owner_copy_plan(
    bucket: MatrixGradBucket,
    offsets: dict[str, int | None],
    expected_numel: int,
) -> CompactOwnerCopyPlan | None:
    """
    Structural copy plan for packing bucket grads into compact owner chunks.

    Returns None when any bucket param has no compact offset. The plan only
    depends on the bucket's param composition and the packed-grad offsets, so
    callers cache it per composition and reuse it every iteration.
    """
    items: list[tuple[int, int, int]] = []
    covered_numel = 0
    for index, param_grad in enumerate(bucket.param_grads):
        mp = param_grad.managed_param
        offset = offsets.get(mp.fqn)
        if offset is None:
            return None
        items.append((offset, mp.numel, index))
        covered_numel += mp.numel
    items.sort(key=lambda item: item[0])

    cursor = 0
    covers_workspace = covered_numel == expected_numel
    for offset, numel, _index in items:
        if offset != cursor:
            covers_workspace = False
            break
        cursor = offset + numel
    if cursor != expected_numel:
        covers_workspace = False

    runs: list[tuple[int, int, tuple[int, ...]]] = []
    run_start: int | None = None
    run_cursor = 0
    run_indices: list[int] = []
    for offset, numel, index in items:
        if run_start is None:
            run_start = offset
            run_cursor = offset + numel
            run_indices = [index]
        elif offset == run_cursor:
            run_cursor += numel
            run_indices.append(index)
        else:
            runs.append((run_start, run_cursor, tuple(run_indices)))
            run_start = offset
            run_cursor = offset + numel
            run_indices = [index]
    if run_start is not None:
        runs.append((run_start, run_cursor, tuple(run_indices)))
    return CompactOwnerCopyPlan(covers_workspace=covers_workspace, runs=tuple(runs))


def fill_compact_owner_reduce_scatter_input(
    bucket: MatrixGradBucket,
    packed_rank_chunks: torch.Tensor,
    plan: CompactOwnerCopyPlan,
) -> torch.Tensor:
    if not plan.covers_workspace:
        packed_rank_chunks.zero_()
    param_grads = bucket.param_grads
    for dst_start, dst_end, param_indices in plan.runs:
        dst = packed_rank_chunks[dst_start:dst_end]
        if len(param_indices) == 1:
            dst.copy_(param_grads[param_indices[0]].grad.reshape(-1))
        else:
            torch.cat([param_grads[index].grad.reshape(-1) for index in param_indices], out=dst)
    return packed_rank_chunks


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _copy_param_grad_to_rank_chunks(
    packed: torch.Tensor,
    managed_param: ManagedParam,
    grad: torch.Tensor,
    rank_segments: tuple[tuple[LayoutSegment, ...], ...],
) -> None:
    for rank, segments in enumerate(rank_segments):
        for segment in segments:
            global_start = max(managed_param.offset, segment.global_start)
            global_end = min(managed_param.end, segment.global_end)
            if global_start >= global_end:
                continue
            src_start = global_start - managed_param.offset
            src_end = global_end - managed_param.offset
            dst_start = segment.local_start + global_start - segment.global_start
            dst_end = dst_start + (global_end - global_start)
            packed[rank, dst_start:dst_end].copy_(grad[src_start:src_end])
