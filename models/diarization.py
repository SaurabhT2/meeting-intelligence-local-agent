"""Speaker-diarization contract."""

from pydantic import Field, model_validator

from models.base import ContractModel


class Speaker(ContractModel):
    speaker_id: str
    label: str
    speaking_seconds: float = Field(ge=0)


class TranscriptWord(ContractModel):
    word: str = Field(min_length=1)
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    probability: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def validate_interval(self):
        if self.end < self.start:
            raise ValueError("Word end cannot be before its start.")
        return self


class TranscriptSegment(ContractModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str
    speaker_id: str | None = None
    words: list[TranscriptWord] = Field(default_factory=list)


class DiarizationResult(ContractModel):
    speakers: list[Speaker] = Field(default_factory=list)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    provider: str
    model: str
