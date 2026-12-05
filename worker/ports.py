"""Minimal ports for local inference and API-brokered task execution."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, TypeVar

from models.diarization import DiarizationResult


class HasJobId(Protocol):
    @property
    def job_id(self) -> str: ...


JobT = TypeVar("JobT", bound=HasJobId)
ResultT = TypeVar("ResultT")


class JobQueue(Protocol[JobT, ResultT]):
    """API-backed lease queue. State transitions are executed by the API."""

    def claim_next(self, worker_id: str, lease_seconds: int) -> JobT | None: ...
    def renew_lease(self, job: JobT, worker_id: str, lease_seconds: int) -> None: ...
    def complete(self, job: JobT, worker_id: str, result: ResultT) -> None: ...
    def fail(
        self, job: JobT, worker_id: str, error_code: str, retryable: bool, retry_delay_seconds: int
    ) -> None: ...


class JobProcessor(Protocol[JobT, ResultT]):
    """Runs one local inference task; raises ProcessingError for expected failures."""

    def process(self, job: JobT) -> ResultT: ...


class AudioStore(Protocol):
    def download(self, signed_url: str, destination: Path) -> None: ...


class Diarizer(Protocol):
    provider_id: str
    model_name: str

    def diarize(self, audio_path: Path, segments: list[dict[str, Any]]) -> DiarizationResult: ...
