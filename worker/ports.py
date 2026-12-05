"""Interfaces the worker layer depends on. Adapters in other packages satisfy them structurally."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, TypeVar

from models.diarization import DiarizationResult
from models.jobs import NotesResult
from models.meeting import MeetingTranscript


class HasJobId(Protocol):
    @property
    def job_id(self) -> str: ...


JobT = TypeVar("JobT", bound=HasJobId)
ResultT = TypeVar("ResultT")


class JobQueue(Protocol[JobT, ResultT]):
    """A lease-based queue. Every state change raises JobLeaseLost if the lease is gone."""

    def claim_next(self, worker_id: str, lease_seconds: int) -> JobT | None: ...
    def renew_lease(self, job: JobT, worker_id: str, lease_seconds: int) -> None: ...
    def complete(self, job: JobT, worker_id: str, result: ResultT) -> None: ...
    def fail(
        self, job: JobT, worker_id: str, error_code: str, retryable: bool, retry_delay_seconds: int
    ) -> None: ...


class JobProcessor(Protocol[JobT, ResultT]):
    """Does the actual work for one job; raises ProcessingError for expected failures."""

    def process(self, job: JobT) -> ResultT: ...


class AudioStore(Protocol):
    def download(self, object_path: str, destination: Path) -> None: ...


class Diarizer(Protocol):
    provider_id: str
    model_name: str

    def diarize(self, audio_path: Path, segments: list[dict[str, Any]]) -> DiarizationResult: ...


class MeetingReader(Protocol):
    def get_transcript(self, owner_id: str, meeting_id: str) -> MeetingTranscript | None: ...


class NotesGenerator(Protocol):
    def generate(self, source: MeetingTranscript, model_override: str | None = None) -> NotesResult: ...
