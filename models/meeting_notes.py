"""Structured meeting-notes contract (also the schema the LLM output is validated against)."""

from datetime import date

from pydantic import Field

from models.base import ContractModel


class EvidencePoint(ContractModel):
    text: str = Field(min_length=1)
    start_seconds: float | None = Field(default=None, ge=0)


class MeetingDecision(EvidencePoint):
    rationale: str | None = None


class MeetingActionItem(EvidencePoint):
    owner: str | None = None
    due_date: date | None = None
    status: str = "open"


class MeetingNotes(ContractModel):
    title: str
    executive_summary: str
    key_points: list[EvidencePoint] = Field(default_factory=list)
    decisions: list[MeetingDecision] = Field(default_factory=list)
    action_items: list[MeetingActionItem] = Field(default_factory=list)
    open_questions: list[EvidencePoint] = Field(default_factory=list)
    participants: list[str] = Field(default_factory=list)
