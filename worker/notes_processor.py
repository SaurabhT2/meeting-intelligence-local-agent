"""Turns a claimed meeting-notes job into structured notes."""

from __future__ import annotations

from models.errors import ProcessingError
from models.jobs import ClaimedNotesJob, NotesResult
from notes.errors import InvalidModelOutput, LLMUnavailable, TranscriptTooLong
from worker.ports import MeetingReader, NotesGenerator


class MeetingNotesProcessor:
    def __init__(self, meetings: MeetingReader, generator: NotesGenerator) -> None:
        self._meetings = meetings
        self._generator = generator

    def process(self, job: ClaimedNotesJob) -> NotesResult:
        meeting = self._meetings.get_transcript(job.owner_id, job.meeting_id)
        if meeting is None:
            raise ProcessingError("MEETING_NOT_FOUND")
        if not meeting.transcript.strip():
            raise ProcessingError("MEETING_TRANSCRIPT_EMPTY")
        try:
            return self._generator.generate(meeting, job.requested_model)
        except TranscriptTooLong as exc:
            raise ProcessingError("MEETING_NOTES_TRANSCRIPT_TOO_LONG") from exc
        except InvalidModelOutput as exc:
            raise ProcessingError("MEETING_NOTES_INVALID_OUTPUT", retryable=True) from exc
        except LLMUnavailable as exc:
            raise ProcessingError("MEETING_NOTES_LLM_UNAVAILABLE", retryable=True) from exc
