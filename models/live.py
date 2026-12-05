"""Contracts for live (near-real-time) transcription chunks."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ClaimedLiveChunk:
    session_id: str
    chunk_index: int
    owner_id: str
    audio_object_path: str | None
    start_seconds: float
    duration_seconds: float
    language: str | None
    previous_text: str | None
    attempt_count: int
    max_attempts: int
    requested_model: str | None = None

    @property
    def job_id(self) -> str:
        return f"{self.session_id}:{self.chunk_index}"


@dataclass(frozen=True)
class LiveChunkResult:
    text: str
    segments: list[dict[str, Any]] = field(default_factory=list)
    language: str | None = None
    language_probability: float = 0.0
