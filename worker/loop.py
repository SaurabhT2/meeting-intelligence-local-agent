"""The agent's polling loop: fair rotation across queues, isolation of failures, idle backoff."""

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
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not workers:
            raise ValueError("At least one worker is required.")
        self._workers = list(workers)
        self._base_delay = poll_interval_seconds
        self._max_delay = max(max_idle_delay_seconds, poll_interval_seconds)
        self._sleep = sleep
        self._cursor = 0

    def tick(self) -> bool:
        """Offer each queue a turn, starting after the one served last. True if a job ran.

        A queue that raises is logged and skipped, so one broken queue cannot starve the others
        or take down the agent.
        """
        count = len(self._workers)
        for offset in range(count):
            index = (self._cursor + offset) % count
            worker = self._workers[index]
            try:
                processed = worker.run_once()
            except Exception:
                logger.exception("[%s] queue poll failed", worker.name)
                continue
            if processed:
                self._cursor = (index + 1) % count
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
