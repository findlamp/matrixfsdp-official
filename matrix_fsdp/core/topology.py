from __future__ import annotations

from dataclasses import dataclass
import os


_TOPOLOGY_RANK_ISLANDS_ENV = "MATRIX_FSDP_TOPOLOGY_RANK_ISLANDS"
_TOPOLOGY_ISLAND_SIZE_ENV = "MATRIX_FSDP_TOPOLOGY_ISLAND_SIZE"
_TOPOLOGY_AWARE_COMM_ENV = "MATRIX_FSDP_TOPOLOGY_AWARE_COMM"


@dataclass(frozen=True)
class RankTopology:
    islands: tuple[tuple[int, ...], ...]
    rank_to_island: tuple[int, ...]

    @property
    def world_size(self) -> int:
        return len(self.rank_to_island)

    @property
    def has_multiple_islands(self) -> bool:
        return len(self.islands) > 1

    def island_index(self, rank: int) -> int:
        return self.rank_to_island[rank]

    def island_ranks(self, rank: int) -> tuple[int, ...]:
        return self.islands[self.island_index(rank)]

    def relay_rank(self, island_index: int) -> int:
        return self.islands[island_index][0]

    def as_summary(self) -> dict[str, object]:
        return {
            "topology_islands": self.islands,
            "topology_island_count": len(self.islands),
            "topology_rank_to_island": self.rank_to_island,
        }


def topology_aware_comm_enabled() -> bool:
    value = os.environ.get(_TOPOLOGY_AWARE_COMM_ENV, "auto").lower()
    if value in {"0", "false", "no", "off"}:
        return False
    if value in {"1", "true", "yes", "on", "auto"}:
        return True
    raise ValueError(f"{_TOPOLOGY_AWARE_COMM_ENV} must be 'auto', 'on', or 'off', got {value!r}.")


_TOPOLOGY_FROM_ENV_CACHE: dict[tuple[int, str | None, str | None, str | None], RankTopology | None] = {}


def topology_from_env(world_size: int) -> RankTopology | None:
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    # Collective hot paths resolve the topology on every launch; key the parsed
    # result by the raw env strings so mid-run env changes still take effect.
    key = (
        world_size,
        os.environ.get(_TOPOLOGY_AWARE_COMM_ENV),
        os.environ.get(_TOPOLOGY_RANK_ISLANDS_ENV),
        os.environ.get(_TOPOLOGY_ISLAND_SIZE_ENV),
    )
    if key in _TOPOLOGY_FROM_ENV_CACHE:
        return _TOPOLOGY_FROM_ENV_CACHE[key]
    topology = _topology_from_env_uncached(world_size)
    if len(_TOPOLOGY_FROM_ENV_CACHE) < 64:
        _TOPOLOGY_FROM_ENV_CACHE[key] = topology
    return topology


def _topology_from_env_uncached(world_size: int) -> RankTopology | None:
    if not topology_aware_comm_enabled():
        return None
    islands_value = os.environ.get(_TOPOLOGY_RANK_ISLANDS_ENV)
    if islands_value:
        return parse_rank_topology(islands_value, world_size)
    island_size_value = os.environ.get(_TOPOLOGY_ISLAND_SIZE_ENV)
    if island_size_value:
        island_size = int(island_size_value)
        return contiguous_rank_topology(world_size, island_size)
    return None


def parse_rank_topology(value: str, world_size: int) -> RankTopology:
    islands = []
    for island_value in value.split("|"):
        island_value = island_value.strip()
        if not island_value:
            continue
        ranks = []
        for token in island_value.split(","):
            token = token.strip()
            if not token:
                continue
            ranks.extend(_parse_rank_token(token))
        if not ranks:
            continue
        islands.append(tuple(ranks))
    return _validate_rank_topology(tuple(islands), world_size)


def contiguous_rank_topology(world_size: int, island_size: int) -> RankTopology:
    if island_size <= 0:
        raise ValueError(f"{_TOPOLOGY_ISLAND_SIZE_ENV} must be positive, got {island_size}.")
    islands = tuple(
        tuple(range(start, min(start + island_size, world_size)))
        for start in range(0, world_size, island_size)
    )
    return _validate_rank_topology(islands, world_size)


def _parse_rank_token(token: str) -> tuple[int, ...]:
    if "-" not in token:
        return (int(token),)
    start_value, end_value = token.split("-", 1)
    start = int(start_value)
    end = int(end_value)
    if end < start:
        raise ValueError(f"Rank range must be increasing, got {token!r}.")
    return tuple(range(start, end + 1))


def _validate_rank_topology(islands: tuple[tuple[int, ...], ...], world_size: int) -> RankTopology:
    if not islands:
        raise ValueError("Rank topology must contain at least one island.")
    seen: dict[int, int] = {}
    for island_index, island in enumerate(islands):
        if not island:
            raise ValueError("Rank topology islands must be non-empty.")
        for rank in island:
            if rank < 0 or rank >= world_size:
                raise ValueError(f"Rank {rank} is outside world size {world_size}.")
            if rank in seen:
                raise ValueError(f"Rank {rank} appears in multiple topology islands.")
            seen[rank] = island_index
    missing = tuple(rank for rank in range(world_size) if rank not in seen)
    if missing:
        raise ValueError(f"Rank topology is missing ranks: {missing}.")
    rank_to_island = tuple(seen[rank] for rank in range(world_size))
    return RankTopology(islands=islands, rank_to_island=rank_to_island)
