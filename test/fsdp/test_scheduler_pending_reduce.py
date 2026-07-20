import unittest

from torch import nn

from matrix_fsdp import matrix_fully_shard
from matrix_fsdp.runtime.scheduler import MatrixFSDPScheduler


class _FakePendingUnit:
    """Duck-typed pending unit for exercising the prune path deterministically."""

    def __init__(self, *, complete: bool) -> None:
        self.has_pending_backward_reduce = True
        self._complete = complete
        self.waited = 0

    def backward_reduce_is_complete(self) -> bool:
        return self._complete

    def wait_post_backward_reduce(self) -> None:
        self.waited += 1
        self.has_pending_backward_reduce = False


def _make_scheduler(**kwargs) -> MatrixFSDPScheduler:
    model = nn.Sequential(
        matrix_fully_shard(nn.Linear(4, 8), reshard_after_forward=True),
        matrix_fully_shard(nn.Linear(8, 2), reshard_after_forward=True),
    )
    units = [model[0]._matrix_fsdp_param_group, model[1]._matrix_fsdp_param_group]
    return MatrixFSDPScheduler(units, **kwargs)


class PendingBackwardReducePruneTest(unittest.TestCase):
    def test_capacity_prefers_finalizing_completed_reduce(self):
        scheduler = _make_scheduler(max_pending_backward_reduces=1)
        done = _FakePendingUnit(complete=True)
        scheduler._pending_backward_reduce_units = [done]

        next_unit = _FakePendingUnit(complete=False)
        scheduler.before_backward_reduce(next_unit)  # type: ignore[arg-type]

        self.assertEqual(done.waited, 1)
        self.assertEqual(scheduler.backward_reduce_waits, 0)
        self.assertEqual(scheduler.backward_reduce_opportunistic_finalizes, 1)
        self.assertEqual(scheduler._pending_backward_reduce_units, [])

    def test_capacity_prefers_completed_even_when_older_reduce_is_running(self):
        scheduler = _make_scheduler(max_pending_backward_reduces=2)
        running = _FakePendingUnit(complete=False)
        done = _FakePendingUnit(complete=True)
        scheduler._pending_backward_reduce_units = [running, done]

        next_unit = _FakePendingUnit(complete=False)
        scheduler.before_backward_reduce(next_unit)  # type: ignore[arg-type]

        self.assertEqual(done.waited, 1)
        self.assertEqual(running.waited, 0)
        self.assertEqual(scheduler.backward_reduce_waits, 0)
        self.assertEqual(scheduler.backward_reduce_opportunistic_finalizes, 1)
        self.assertEqual(scheduler._pending_backward_reduce_units, [running])

    def test_capacity_still_forces_wait_when_all_reduces_running(self):
        scheduler = _make_scheduler(max_pending_backward_reduces=1)
        running = _FakePendingUnit(complete=False)
        scheduler._pending_backward_reduce_units = [running]

        next_unit = _FakePendingUnit(complete=False)
        scheduler.before_backward_reduce(next_unit)  # type: ignore[arg-type]

        self.assertEqual(running.waited, 1)
        self.assertEqual(scheduler.backward_reduce_waits, 1)
        self.assertEqual(scheduler.backward_reduce_opportunistic_finalizes, 0)
        self.assertEqual(scheduler._pending_backward_reduce_units, [])

    def test_no_capacity_pressure_leaves_pending_reduces_in_flight(self):
        scheduler = _make_scheduler(max_pending_backward_reduces=2)
        done = _FakePendingUnit(complete=True)
        scheduler._pending_backward_reduce_units = [done]

        next_unit = _FakePendingUnit(complete=False)
        scheduler.before_backward_reduce(next_unit)  # type: ignore[arg-type]

        self.assertEqual(done.waited, 0)
        self.assertEqual(scheduler._pending_backward_reduce_units, [done])
        self.assertEqual(scheduler.backward_reduce_opportunistic_finalizes, 0)

if __name__ == "__main__":
    unittest.main()
