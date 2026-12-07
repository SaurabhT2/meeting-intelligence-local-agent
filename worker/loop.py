"""The agent's polling loop: priority scheduling, bounded fairness and idle backoff."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Protocol

logger = logging.getLogger(__name__)


class Pollable(Protocol):
    name: str

    def run_once(self) -> bool: ...


class AgentLoop:
    def __init__(
        self,
        workers: Sequence[Pollable],
        *,
        poll_interval_seconds: float,
        max_idle_delay_seconds: float = 30.0,
        max_consecutive_priority_jobs: int = 3,
        gpu_min_free_mib: int = 0,
        gpu_memory_probe: Callable[[], int | None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not workers:
            raise ValueError("At least one worker is required.")
        if max_consecutive_priority_jobs < 1:
            raise ValueError("max_consecutive_priority_jobs must be positive.")
        if gpu_min_free_mib < 0:
            raise ValueError("gpu_min_free_mib cannot be negative.")
        if gpu_min_free_mib > 0 and gpu_memory_probe is None:
            raise ValueError("gpu_memory_probe is required when gpu_min_free_mib is enabled.")
        self._workers = list(workers)
        self._base_delay = poll_interval_seconds
        self._max_delay = max(max_idle_delay_seconds, poll_interval_seconds)
        self._max_priority_streak = max_consecutive_priority_jobs
        self._priority_streak = 0
        self._lower_cursor = 0
        self._sleep = sleep
        self._gpu_min_free_mib = gpu_min_free_mib
        self._gpu_memory_probe = gpu_memory_probe

    def tick(self) -> bool:
        """Run one job, favouring the first worker while bounding lower-priority queue delay.

        The first worker is the latency-sensitive queue (live transcription in production).
        After a bounded streak, lower-priority queues get first claim opportunity. Empty or
        failing lower-priority queues never block the priority queue.
        """
        if self._gpu_min_free_mib:
            try:
                free_mib = self._gpu_memory_probe()
            except Exception as exc:
                logger.warning("GPU admission probe failed closed: %s", exc)
                return False
            if free_mib is None or free_mib < self._gpu_min_free_mib:
                logger.info(
                    "GPU admission deferred: free VRAM %s MiB; configured minimum %s MiB",
                    free_mib,
                    self._gpu_min_free_mib,
                )
                return False

        lower = list(range(1, len(self._workers)))
        if not lower:
            order = [0]
        else:
            rotated_lower = lower[self._lower_cursor :] + lower[: self._lower_cursor]
            order = (
                rotated_lower + [0]
                if self._priority_streak >= self._max_priority_streak
                else [0] + rotated_lower
            )

        for index in order:
            worker = self._workers[index]
            try:
                processed = worker.run_once()
            except Exception:
                logger.exception("[%s] queue poll failed", worker.name)
                continue
            if processed:
                if index == 0:
                    self._priority_streak += 1
                else:
                    self._priority_streak = 0
                    self._lower_cursor = (lower.index(index) + 1) % len(lower)
                return True
        return False

    def run_forever(self) -> None:
        delay = self._base_delay
        logger.info("Agent running: %s", ", ".join(w.name for w in self._workers))
        while True:
            if self.tick():
                delay = self._base_delay
                continue
            self._sleep(delay)
            delay = min(delay * 2, self._max_delay)
