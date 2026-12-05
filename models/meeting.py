"""Read model of the transcript a meeting-notes job works from."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MeetingTranscript:
    transcript: str
    segments: list[dict[str, Any]] = field(default_factory=list)
    speakers: list[dict[str, Any]] = field(default_factory=list)
