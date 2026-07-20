from __future__ import annotations

import hashlib
import json
import os

import torch
import torch.distributed as dist

from matrix_fsdp.runtime.env_flags import cached_env_value, parse_bool_flag

_ENV_PREFIX = "MATRIX_FSDP_"
_SKIP_ENV_CONSISTENCY_CHECK_ENV = "MATRIX_FSDP_SKIP_ENV_CONSISTENCY_CHECK"
_VALIDATE_NCCL_ENV_CONSISTENCY_ENV = "MATRIX_FSDP_VALIDATE_NCCL_ENV_CONSISTENCY"

# Flags that are intentionally rank-local (local debug logging or build-time
# switches); they never influence which collectives a rank issues, so they are
# excluded from the cross-rank consistency snapshot.
RANK_LOCAL_ENV_FLAGS = frozenset(
    {
        "MATRIX_FSDP_ABORT_ON_HOOK_ERROR",
        "MATRIX_FSDP_BUILD_CUDA_KERNELS",
        "MATRIX_FSDP_DEBUG_OWNER_PREFETCH_QUEUE",
        _VALIDATE_NCCL_ENV_CONSISTENCY_ENV,
        _SKIP_ENV_CONSISTENCY_CHECK_ENV,
    }
)


def _dist_backend_name(group: object | None = None) -> str:
    try:
        backend = dist.get_backend(group=group)
    except TypeError:
        backend = dist.get_backend(group)
    return str(backend).lower()


def _fingerprint_collective_device(
    group: object | None = None,
    device: torch.device | None = None,
) -> torch.device:
    if "nccl" in _dist_backend_name(group):
        if device is not None and device.type == "cuda":
            return device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        raise RuntimeError("NCCL fingerprint validation requires a CUDA device.")
    return torch.device("cpu")


def _text_fingerprint(value: str) -> tuple[int, int, int]:
    payload = value.encode("utf-8", "surrogatepass")
    digest = hashlib.blake2b(payload, digest_size=16).digest()
    mask = (1 << 63) - 1
    lo = int.from_bytes(digest[:8], "little") & mask
    hi = int.from_bytes(digest[8:], "little") & mask
    return len(payload), lo, hi


def gather_text_fingerprints(
    value: str,
    *,
    group: object | None = None,
    device: torch.device | None = None,
) -> list[tuple[int, int, int]]:
    world_size = dist.get_world_size(group=group)
    local = torch.tensor(
        _text_fingerprint(value),
        dtype=torch.int64,
        device=_fingerprint_collective_device(group, device),
    )
    gathered = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local, group=group)
    return [tuple(int(part) for part in item.cpu().tolist()) for item in gathered]


def distributed_text_matches(
    value: str,
    *,
    group: object | None = None,
    device: torch.device | None = None,
) -> bool:
    if not (dist.is_available() and dist.is_initialized()):
        return True
    world_size = dist.get_world_size(group=group)
    if world_size <= 1:
        return True
    fingerprints = gather_text_fingerprints(value, group=group, device=device)
    return all(fingerprint == fingerprints[0] for fingerprint in fingerprints)


def runtime_env_snapshot() -> dict[str, str]:
    """
    Snapshot every collective-relevant ``MATRIX_FSDP_*`` environment value.

    MatrixFSDP env flags steer impl selection, prefetch policy, and validation
    collectives. If they differ across ranks, ranks can issue mismatched
    collective sequences, which surfaces as NCCL hangs rather than errors.
    """
    return {
        key: value
        for key, value in sorted(os.environ.items())
        if key.startswith(_ENV_PREFIX) and key not in RANK_LOCAL_ENV_FLAGS
    }


def validate_runtime_env_consistency(group: object | None = None) -> None:
    """
    Raise if ``MATRIX_FSDP_*`` env config differs across ranks.

    No-op when torch.distributed is unavailable/uninitialized, for single-rank
    groups, or when ``MATRIX_FSDP_SKIP_ENV_CONSISTENCY_CHECK=1`` is set. NCCL
    groups also skip this check by default to keep startup free of control-plane
    collectives; set ``MATRIX_FSDP_VALIDATE_NCCL_ENV_CONSISTENCY=1`` to enable
    hash-based validation on NCCL.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return
    if cached_env_value(_SKIP_ENV_CONSISTENCY_CHECK_ENV, parse_bool_flag):
        return
    world_size = dist.get_world_size(group=group)
    if world_size <= 1:
        return
    if "nccl" in _dist_backend_name(group):
        if not cached_env_value(_VALIDATE_NCCL_ENV_CONSISTENCY_ENV, parse_bool_flag):
            return
        local_snapshot = json.dumps(runtime_env_snapshot(), sort_keys=True, separators=(",", ":"))
        fingerprints = gather_text_fingerprints(local_snapshot, group=group)
        reference = fingerprints[0]
        for rank, fingerprint in enumerate(fingerprints):
            if fingerprint == reference:
                continue
            raise RuntimeError(
                "MATRIX_FSDP_* environment configuration differs between rank 0 and "
                f"rank {rank}. Divergent runtime config can desynchronize collective "
                f"launches across ranks (NCCL hang). Align the environment on every rank, "
                f"or set {_SKIP_ENV_CONSISTENCY_CHECK_ENV}=1 to bypass this check."
            )
        return

    local_snapshot = runtime_env_snapshot()
    gathered: list[object] = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_snapshot, group=group)
    reference = gathered[0]
    assert isinstance(reference, dict)
    for rank, snapshot in enumerate(gathered):
        assert isinstance(snapshot, dict)
        if snapshot == reference:
            continue
        differing_keys = sorted(
            set(reference).symmetric_difference(snapshot)
            | {key for key in set(reference) & set(snapshot) if reference[key] != snapshot[key]}
        )
        raise RuntimeError(
            "MATRIX_FSDP_* environment configuration differs between rank 0 and "
            f"rank {rank} for: {', '.join(differing_keys)}. Divergent runtime config "
            "can desynchronize collective launches across ranks (NCCL hang). Align "
            f"the environment on every rank, or set {_SKIP_ENV_CONSISTENCY_CHECK_ENV}=1 "
            "to bypass this check."
        )
