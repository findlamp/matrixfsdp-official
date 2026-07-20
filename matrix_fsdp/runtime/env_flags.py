"""Back-compat re-export of the env-flag cache.

The canonical implementation moved to :mod:`matrix_fsdp.core.env_flags` so the
kernels package can share one cache (and one ``clear_env_value_cache``) with the
runtime without a kernels <-> runtime import cycle. Existing
``from matrix_fsdp.runtime.env_flags import ...`` call sites keep working.
"""

from __future__ import annotations

from matrix_fsdp.core.env_flags import cached_env_value, clear_env_value_cache, parse_bool_flag

__all__ = ["cached_env_value", "clear_env_value_cache", "parse_bool_flag"]
