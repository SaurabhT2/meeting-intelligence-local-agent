"""Speaker-diarization contract."""

from pydantic import Field

from models.base import ContractModel


class Speaker(ContractModel):
    speaker_id: str
    label: str
    speaking_seconds: float = Field(ge=0)


class TranscriptSegment(ContractModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str
    speaker_id: str | None = None


class DiarizationResult(ContractModel):
    speakers: list[Speaker] = Field(default_factory=list)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    provider: str
    model: str
