import pytest

from worker.loop import AgentLoop


class W:
    def __init__(self, name, results):
        self.name, self.results, self.calls = name, list(results), 0

    def run_once(self):
        self.calls += 1
        r = self.results.pop(0) if self.results else False
        if isinstance(r, Exception):
            raise r
        return r


def test_prioritizes_first_queue_and_bounds_batch_starvation():
    live, batch = W("live", [True] * 4), W("batch", [True] * 4)
    loop = AgentLoop(
        [live, batch],
        poll_interval_seconds=1,
        max_consecutive_priority_jobs=2,
    )
    for _ in range(5):
        assert loop.tick()
    assert (live.calls, batch.calls) == (4, 1)


def test_lower_priority_queue_gets_first_claim_after_priority_streak():
    live, batch = W("live", [True] * 3), W("batch", [True])
    loop = AgentLoop(
        [live, batch],
        poll_interval_seconds=1,
        max_consecutive_priority_jobs=2,
    )
    assert loop.tick() is True
    assert loop.tick() is True
    assert loop.tick() is True
    assert (live.calls, batch.calls) == (2, 1)


def test_priority_queue_keeps_working_when_lower_priority_queue_is_idle():
    live, batch = W("live", [True] * 3), W("batch", [False])
    loop = AgentLoop(
        [live, batch],
        poll_interval_seconds=1,
        max_consecutive_priority_jobs=1,
    )
    assert loop.tick() is True
    assert loop.tick() is True
    assert (live.calls, batch.calls) == (2, 1)


def test_falls_through_to_next_queue_when_first_idle():
    a, b = W("a", []), W("b", [True])
    assert AgentLoop([a, b], poll_interval_seconds=1).tick() is True


def test_failing_queue_does_not_starve_or_crash():
    a, b = W("a", [RuntimeError("down")]), W("b", [True])
    assert AgentLoop([a, b], poll_interval_seconds=1).tick() is True


def test_idle_backoff_then_reset_after_work():
    sleeps = []
    w = W("w", [False, False, False, True, False])

    class Stop(Exception):
        pass

    def fake_sleep(s):
        sleeps.append(s)
        if len(sleeps) == 4:
            raise Stop

    loop = AgentLoop([w], poll_interval_seconds=2, max_idle_delay_seconds=5, sleep=fake_sleep)
    with pytest.raises(Stop):
        loop.run_forever()
    assert sleeps == [2, 4, 5, 2]


def test_requires_workers():
    with pytest.raises(ValueError):
        AgentLoop([], poll_interval_seconds=1)


def test_requires_positive_priority_streak():
    with pytest.raises(ValueError):
        AgentLoop([W("live", [True])], poll_interval_seconds=1, max_consecutive_priority_jobs=0)
