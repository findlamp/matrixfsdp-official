from __future__ import annotations

import os
import sys
import traceback
from functools import wraps

import torch.distributed as dist

from matrix_fsdp.runtime.env_flags import cached_env_value, parse_bool_flag

_ABORT_ON_HOOK_ERROR_ENV = "MATRIX_FSDP_ABORT_ON_HOOK_ERROR"


def abort_on_hook_error_enabled() -> bool:
    return cached_env_value(_ABORT_ON_HOOK_ERROR_ENV, parse_bool_flag)


def _abort_process(reason: str) -> None:
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else -1
    print(
        f"[matrix-fsdp rank {rank}] MATRIX_FSDP_ABORT_ON_HOOK_ERROR: terminating process "
        f"after runtime hook error so peer ranks fail fast instead of spinning in NCCL:\n{reason}",
        file=sys.stderr,
        flush=True,
    )
    os._exit(1)


def fail_fast_hook(fn):
    """
    Abort the process when a runtime hook raises and fail-fast is enabled.

    A rank that dies mid-step leaves its peers spinning inside NCCL kernels
    until the collective timeout (often minutes, sometimes forever). With
    ``MATRIX_FSDP_ABORT_ON_HOOK_ERROR=1``, the failing rank prints the
    traceback and exits immediately, so launchers (torchrun, mp.spawn) tear
    the job down within seconds. Off by default: aborting skips Python
    cleanup, which interactive sessions may not want.
    """

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not abort_on_hook_error_enabled():
            return fn(*args, **kwargs)
        try:
            return fn(*args, **kwargs)
        except BaseException:
            _abort_process(traceback.format_exc())
            raise

    return wrapper
