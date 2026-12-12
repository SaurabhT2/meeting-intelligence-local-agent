"""Queue job and result contracts.

Claimed jobs carry only the fields a worker needs, so an unrelated schema change in the
queue tables can never make a freshly claimed job unparseable.
"""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ClaimedTranscriptionJob:
    job_id: str
    owner_id: str
    audio_object_path: str | None
    requested_model: str | None
    language: str | None
    attempt_count: int
    max_attempts: int
    initial_prompt: str | None = None


@dataclass(frozen=True)
class TranscriptionResult:
    provider_id: str
    text: str
    language: str
    language_probability: float
    duration_seconds: float
    segments: list[dict[str, Any]]
    model: str
    faster_whisper_version: str
    ctranslate2_version: str
    device: str
    compute_type: str
    gpu_name: str | None
    speakers: list[dict[str, Any]]
    diarization_provider: str | None
    diarization_model: str | None

    def as_payload(self) -> dict[str, Any]:
        """The `p_result` JSON stored with the completed job (everything but the provider id)."""
        payload = asdict(self)
        payload.pop("provider_id")
        return payload


@dataclass(frozen=True, slots=True)
class ClaimedMeetingNotesJob:
    job_id: str
    owner_id: str
    meeting_id: str
    transcript: str
    segments: list[dict[str, Any]]
    speakers: list[dict[str, Any]]
    human_notes: list[dict[str, Any]]
    template: dict[str, Any] | None
    requested_model: str | None
    tone: str
    output_language: str
    attempt_count: int
    max_attempts: int


@dataclass(frozen=True)
class MeetingNotesResult:
    generated_by: str
    notes: dict[str, Any]
