"""Background lease renewal while a job is being processed."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from types import TracebackType

from models.errors import JobLeaseLost

logger = logging.getLogger(__name__)


class LeaseHeartbeat:
    """Context manager that calls `renew` every `interval_seconds` on a daemon thread.

    `lost` becomes True only when the queue reports the lease is gone. A transient failure (for
    example a network blip) is logged and retried at the next beat, so long GPU work is not
    abandoned while the lease is still valid.
    """

    def __init__(self, renew: Callable[[], None], interval_seconds: float, label: str) -> None:
        self._renew = renew
        self._interval = interval_seconds
        self._label = label
        self._stop = threading.Event()
        self._lost = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"lease-{label}", daemon=True)

    @property
    def lost(self) -> bool:
        return self._lost.is_set()

    def __enter__(self) -> LeaseHeartbeat:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self._renew()
            except JobLeaseLost:
                logger.error("Lease lost for %s; its result will be discarded.", self._label)
                self._lost.set()
                return
            except Exception:
                logger.warning("Lease renewal failed for %s; will retry.", self._label, exc_info=True)
