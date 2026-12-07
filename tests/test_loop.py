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


def test_gpu_admission_defers_all_workers_below_configured_headroom():
    live, batch = W("live", [True]), W("batch", [True])
    loop = AgentLoop(
        [live, batch],
        poll_interval_seconds=1,
        gpu_min_free_mib=2048,
        gpu_memory_probe=lambda: 1024,
    )
    assert loop.tick() is False
    assert (live.calls, batch.calls) == (0, 0)


def test_gpu_admission_dispatches_when_headroom_is_sufficient():
    live = W("live", [True])
    loop = AgentLoop(
        [live],
        poll_interval_seconds=1,
        gpu_min_free_mib=2048,
        gpu_memory_probe=lambda: 4096,
    )
    assert loop.tick() is True
    assert live.calls == 1


def test_gpu_admission_fails_closed_when_telemetry_is_unavailable():
    live = W("live", [True])

    def unavailable():
        raise RuntimeError("nvidia-smi unavailable")

    loop = AgentLoop(
        [live],
        poll_interval_seconds=1,
        gpu_min_free_mib=1,
        gpu_memory_probe=unavailable,
    )
    assert loop.tick() is False
    assert live.calls == 0


def test_gpu_admission_requires_probe_and_nonnegative_threshold():
    with pytest.raises(ValueError, match="gpu_memory_probe"):
        AgentLoop([W("live", [True])], poll_interval_seconds=1, gpu_min_free_mib=1)
    with pytest.raises(ValueError, match="cannot be negative"):
        AgentLoop([W("live", [True])], poll_interval_seconds=1, gpu_min_free_mib=-1)


def test_sustained_live_and_batch_contention_bounds_batch_queue_turn_delay():
    """A continuously non-empty live queue must not starve batch transcription."""
    dispatches = []

    class AlwaysBacklogged:
        def __init__(self, name):
            self.name = name

        def run_once(self):
            dispatches.append(self.name)
            return True

    loop = AgentLoop(
        [AlwaysBacklogged("live"), AlwaysBacklogged("batch")],
        poll_interval_seconds=1,
        max_consecutive_priority_jobs=3,
    )

    for _ in range(80):
        assert loop.tick() is True

    assert dispatches.count("live") == 60
    assert dispatches.count("batch") == 20
    assert all(
        dispatches[index] == "batch"
        for index in range(3, len(dispatches), 4)
    )
