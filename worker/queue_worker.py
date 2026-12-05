"""One generic claim -> process (with heartbeat) -> complete/fail cycle for any job queue."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic

import httpx

from models.errors import JobLeaseLost, ProcessingError
from worker.lease import LeaseHeartbeat
from worker.ports import JobProcessor, JobQueue, JobT, ResultT

logger = logging.getLogger(__name__)

UNEXPECTED_ERROR_CODE = "WORKER_UNEXPECTED_ERROR"

# Seconds to wait between attempts to save a job's outcome after a network hiccup. The total (about
# 80 s) stays well inside the default 300 s lease, and the heartbeat keeps the lease alive meanwhile.
DELIVERY_RETRY_DELAYS: tuple[float, ...] = (2, 5, 10, 20, 40)


def is_transient(error: Exception) -> bool:
    """Network trouble and temporary server errors are worth retrying; anything else is a bug."""
    if isinstance(error, httpx.TransportError):  # DNS failure, refused connection, timeout, ...
        return True
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in (408, 425, 429) or error.response.status_code >= 500
    return False


@dataclass(frozen=True)
class LeasePolicy:
    lease_seconds: int
    heartbeat_seconds: int
    retry_delay_seconds: int

    def __post_init__(self) -> None:
        if not 0 < self.heartbeat_seconds < self.lease_seconds:
            raise ValueError("heartbeat_seconds must be positive and smaller than lease_seconds.")


class QueueWorker(Generic[JobT, ResultT]):
    """Owns the lifecycle of a job; knows nothing about what the job actually does."""

    def __init__(
        self,
        name: str,
        queue: JobQueue[JobT, ResultT],
        processor: JobProcessor[JobT, ResultT],
        policy: LeasePolicy,
        *,
        delivery_delays: Sequence[float] = DELIVERY_RETRY_DELAYS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = name
        self.worker_id = f"{name}-{uuid.uuid4()}"
        self._queue = queue
        self._processor = processor
        self._policy = policy
        self._delivery_delays = tuple(delivery_delays)
        self._sleep = sleep

    def run_once(self) -> bool:
        """Process at most one job. Returns True if a job was claimed."""
        job = self._queue.claim_next(self.worker_id, self._policy.lease_seconds)
        if job is None:
            return False
        logger.info("[%s] claimed job %s", self.name, job.job_id)

        result: ResultT | None = None
        error: Exception | None = None
        # Saving the outcome stays inside the heartbeat, so the lease is renewed while we retry.
        with LeaseHeartbeat(
            lambda: self._queue.renew_lease(job, self.worker_id, self._policy.lease_seconds),
            self._policy.heartbeat_seconds,
            label=f"{self.name} job {job.job_id}",
        ) as heartbeat:
            try:
                result = self._processor.process(job)
            except Exception as exc:
                error = exc
            if heartbeat.lost:
                return True  # another worker owns the job now; do not touch it
            self._deliver(job, result, error)
        return True

    def _deliver(self, job: JobT, result: ResultT | None, error: Exception | None) -> None:
        """Save the outcome, riding out short network failures instead of discarding finished work."""
        if error is None:
            def save_complete() -> None:
                self._queue.complete(job, self.worker_id, result)  # type: ignore[arg-type]

            save = save_complete
        else:
            code, retryable = self._describe_failure(job, error)

            def save_failure() -> None:
                self._queue.fail(
                    job, self.worker_id, code, retryable, self._policy.retry_delay_seconds
                )

            save = save_failure

        delays = self._delivery_delays
        for attempt in range(len(delays) + 1):
            try:
                save()
                if error is None:
                    logger.info("[%s] completed job %s", self.name, job.job_id)
                return
            except JobLeaseLost:
                logger.error("[%s] lease for job %s expired before its outcome was saved.", self.name, job.job_id)
                return
            except Exception as exc:
                if not is_transient(exc):
                    raise
                if attempt == len(delays):
                    logger.error(
                        "[%s] could not save the outcome of job %s after %d attempts (%s). "
                        "It will be picked up again when its lease expires.",
                        self.name, job.job_id, attempt + 1, exc.__class__.__name__,
                    )
                    return
                logger.warning(
                    "[%s] saving the outcome of job %s failed (%s); retrying in %ss",
                    self.name, job.job_id, exc.__class__.__name__, delays[attempt],
                )
                self._sleep(delays[attempt])

    def _describe_failure(self, job: JobT, error: Exception) -> tuple[str, bool]:
        """Log the failure once and return (error_code, retryable)."""
        if isinstance(error, ProcessingError):
            logger.warning(
                "[%s] job %s failed: %s (retryable=%s)", self.name, job.job_id, error.code, error.retryable,
                exc_info=error if error.__cause__ else None,
            )
            return error.code, error.retryable
        logger.error("[%s] job %s crashed", self.name, job.job_id, exc_info=error)
        return UNEXPECTED_ERROR_CODE, True
