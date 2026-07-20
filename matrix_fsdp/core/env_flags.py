from __future__ import annotations

import os
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

_CACHE: dict[str, tuple[str | None, object]] = {}


def cached_env_value(name: str, parse: Callable[[str | None], T]) -> T:
    """
    Parse an environment flag, re-parsing only when the raw value changes.

    Hot runtime and kernel paths read several MatrixFSDP env flags on every
    call. Parsing is memoized per variable, keyed by the raw environment string,
    so tests and tools that mutate ``os.environ`` mid-run still observe the new
    value on the next read. Parse errors are intentionally not cached.

    This lives in ``core`` (not ``runtime``) so the kernels package can share
    the same cache without a kernels <-> runtime import cycle.
    """
    raw = os.environ.get(name)
    cached = _CACHE.get(name)
    if cached is not None and cached[0] == raw:
        return cached[1]  # type: ignore[return-value]
    value = parse(raw)
    _CACHE[name] = (raw, value)
    return value


def clear_env_value_cache() -> None:
    _CACHE.clear()


def parse_bool_flag(raw: str | None, *, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}
