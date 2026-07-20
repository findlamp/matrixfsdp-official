"""Loader + gate for the device-agnostic core C++ extension.

The core extension (`matrix_fsdp._matrix_fsdp_core`, built from
`native/matrix_finalize.cpp` via a CppExtension) sinks backward-finalize
per-unit Python loops into compiled code. It is optional: when the extension
is not built or the use-gate is off, callers fall back to the pure-Python path
in flat_buffer.py, which is the source of truth. A differential test pins the
two paths to identical state.

Build gate (setup.py): MATRIX_FSDP_BUILD_CORE_EXT=1 (CPU-buildable, no nvcc;
implied by MATRIX_FSDP_BUILD_CUDA_KERNELS=1).
Use gate (here): MATRIX_FSDP_ENABLE_NATIVE_FINALIZE=1, default off.
Kill switch: MATRIX_FSDP_DISABLE_NATIVE_KERNELS=1 disables it too.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib
import os
from types import ModuleType

import torch

_CORE_MODULE_NAME = "matrix_fsdp._matrix_fsdp_core"
_DISABLE_NATIVE_ENV = "MATRIX_FSDP_DISABLE_NATIVE_KERNELS"
_ENABLE_NATIVE_FINALIZE_ENV = "MATRIX_FSDP_ENABLE_NATIVE_FINALIZE"


@dataclass(frozen=True)
class CoreExtStatus:
    available: bool
    module_name: str = _CORE_MODULE_NAME
    reason: str | None = None


@lru_cache(maxsize=1)
def core_ext_status() -> CoreExtStatus:
    if os.environ.get(_DISABLE_NATIVE_ENV, "").lower() in {"1", "true", "yes", "on"}:
        return CoreExtStatus(False, reason=f"{_DISABLE_NATIVE_ENV} is set")
    try:
        importlib.import_module(_CORE_MODULE_NAME)
    except Exception as exc:  # pragma: no cover - depends on optional ext build.
        return CoreExtStatus(False, reason=f"{type(exc).__name__}: {exc}")
    return CoreExtStatus(True)


def core_ext_available() -> bool:
    return core_ext_status().available


def native_finalize_enabled() -> bool:
    # Parsed live (not cached) so tests can toggle the use-gate mid-process.
    if not core_ext_available():
        return False
    return os.environ.get(_ENABLE_NATIVE_FINALIZE_ENV, "").lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def _core_module() -> ModuleType | None:
    if not core_ext_available():
        return None
    return importlib.import_module(_CORE_MODULE_NAME)


def native_reset_local_param_views(
    params: list[torch.Tensor],
    views: list[torch.Tensor],
    *,
    clear_grad: bool,
) -> bool:
    """Reset each param's .data to its local-shard view via the C++ extension.

    Returns True if the native path ran; False (no-op) when unavailable or the
    use-gate is off, so the caller must run the Python fallback.
    """
    if not native_finalize_enabled():
        return False
    module = _core_module()
    if module is None:
        return False
    module.reset_local_param_views(params, views, clear_grad)
    return True
