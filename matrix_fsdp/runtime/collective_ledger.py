from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch.distributed as dist

from matrix_fsdp.runtime.env_flags import cached_env_value, parse_bool_flag

_COLLECTIVE_LEDGER_ENV = "MATRIX_FSDP_COLLECTIVE_LEDGER"
_LEDGER_CAPACITY = 8192


@dataclass(frozen=True)
class CollectiveRecord:
    kind: str
    key: str
    numel: int


def collective_ledger_enabled() -> bool:
    return cached_env_value(_COLLECTIVE_LEDGER_ENV, parse_bool_flag)


class CollectiveLedger:
    """
    Debug ledger of logical collective launches for cross-rank symmetry checks.

    Ranks must issue the same logical collective sequence or NCCL deadlocks
    with no diagnostic. When ``MATRIX_FSDP_COLLECTIVE_LEDGER=1``, runtime hot
    paths append a record per logical collective and the scheduler validates
    the sequence across ranks at the end of every backward iteration, raising
    with the first divergence instead of hanging.
    """

    def __init__(self, *, capacity: int = _LEDGER_CAPACITY) -> None:
        self._records: deque[CollectiveRecord] = deque(maxlen=capacity)
        self.dropped = 0
        self.validations = 0

    def record(self, kind: str, *, key: object = None, numel: int = 0) -> None:
        if not collective_ledger_enabled():
            return
        if len(self._records) == self._records.maxlen:
            self.dropped += 1
        self._records.append(CollectiveRecord(kind=kind, key=str(key), numel=int(numel)))

    def reset(self) -> None:
        self._records.clear()
        self.dropped = 0

    def records(self) -> tuple[CollectiveRecord, ...]:
        return tuple(self._records)

    def validate_across_ranks(self, group: object | None = None) -> None:
        """
        Compare the recorded sequence across ranks; raise on the first divergence.

        Must be called collectively on every rank of ``group``. Clears the
        ledger afterwards so each validation window starts fresh.
        """
        if not collective_ledger_enabled():
            return
        if not (dist.is_available() and dist.is_initialized()):
            self.reset()
            return
        world_size = dist.get_world_size(group=group)
        if world_size <= 1:
            self.reset()
            return
        local = (self.dropped, tuple(self._records))
        gathered: list[object] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local, group=group)
        self.validations += 1
        self.reset()
        reference_dropped, reference_records = gathered[0]
        for rank, (dropped, records) in enumerate(gathered[1:], start=1):
            if dropped or reference_dropped:
                raise RuntimeError(
                    "Collective ledger overflowed before validation "
                    f"(rank 0 dropped {reference_dropped}, rank {rank} dropped {dropped}); "
                    "validate more frequently or raise the ledger capacity."
                )
            if records == reference_records:
                continue
            divergence_index = next(
                (
                    index
                    for index, (lhs, rhs) in enumerate(zip(reference_records, records))
                    if lhs != rhs
                ),
                min(len(reference_records), len(records)),
            )
            rank0_record = (
                reference_records[divergence_index] if divergence_index < len(reference_records) else "<missing>"
            )
            rank_record = records[divergence_index] if divergence_index < len(records) else "<missing>"
            raise RuntimeError(
                "Collective launch sequences diverged between rank 0 and rank "
                f"{rank} at logical collective #{divergence_index}: rank 0 issued "
                f"{rank0_record}, rank {rank} issued {rank_record} "
                f"(rank 0 total {len(reference_records)}, rank {rank} total {len(records)}). "
                "Without the ledger this desync surfaces as an NCCL hang."
            )


_GLOBAL_COLLECTIVE_LEDGER = CollectiveLedger()


def global_collective_ledger() -> CollectiveLedger:
    return _GLOBAL_COLLECTIVE_LEDGER


def record_collective(kind: str, *, key: object = None, numel: int = 0) -> None:
    _GLOBAL_COLLECTIVE_LEDGER.record(kind, key=key, numel=numel)


def validate_collective_ledger(group: object | None = None) -> None:
    _GLOBAL_COLLECTIVE_LEDGER.validate_across_ranks(group=group)
