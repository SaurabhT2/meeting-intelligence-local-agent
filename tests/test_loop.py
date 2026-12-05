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


def test_round_robin_alternates_when_both_have_work():
    a, b = W("a", [True] * 4), W("b", [True] * 4)
    loop = AgentLoop([a, b], poll_interval_seconds=1)
    for _ in range(4):
        assert loop.tick()
    assert (a.calls, b.calls) == (2, 2)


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
