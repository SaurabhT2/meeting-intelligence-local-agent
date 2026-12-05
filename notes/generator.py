"""Meeting-notes generation: chunk, prompt the model, validate, merge."""

from __future__ import annotations

from typing import Protocol

from models.jobs import NotesResult
from models.meeting import MeetingTranscript
from models.meeting_notes import MeetingNotes
from notes.chunking import build_chunks
from notes.errors import TranscriptTooLong
from notes.merging import merge_notes
from notes.prompts import SYSTEM_PROMPT, build_user_prompt
from notes.sanitize import parse_notes_json


class ChatClient(Protocol):
    def complete_json(
        self, *, model: str, system_prompt: str, user_prompt: str, temperature: float = ...
    ) -> str: ...


class MeetingNotesGenerator:
    def __init__(
        self,
        llm: ChatClient,
        default_model: str,
        chunk_chars: int = 16000,
        max_chunks: int = 40,
    ) -> None:
        if chunk_chars < 1000 or max_chunks < 1:
            raise ValueError("Chunk configuration is invalid.")
        self._llm = llm
        self._default_model = default_model
        self._chunk_chars = chunk_chars
        self._max_chunks = max_chunks

    def generate(self, source: MeetingTranscript, model_override: str | None = None) -> NotesResult:
        if not source.transcript.strip():
            raise ValueError("A non-empty transcript is required.")
        chunks = build_chunks(source.transcript, source.segments, self._chunk_chars)
        if len(chunks) > self._max_chunks:
            raise TranscriptTooLong("Transcript exceeds the configured chunk limit.")

        model = model_override or self._default_model
        partials = [self._notes_for_chunk(chunk, source.speakers, model) for chunk in chunks]
        notes = partials[0] if len(partials) == 1 else merge_notes(partials)
        return NotesResult(notes=notes, generated_by=model)

    def _notes_for_chunk(self, chunk: str, speakers: list[dict], model: str) -> MeetingNotes:
        content = self._llm.complete_json(
            model=model,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=build_user_prompt(chunk, speakers),
        )
        return parse_notes_json(content)
