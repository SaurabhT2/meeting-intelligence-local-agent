"""Prompt text for meeting-notes generation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

SYSTEM_PROMPT = """You create accurate, useful meeting notes from a transcript.
Return only JSON matching the requested schema. Do not invent facts, attendees,
owners, dates, decisions, or commitments. Use null when an owner, due date, or
timestamp is not explicit. Distinguish a proposal from an agreed decision.
Preserve technical names and numbers. Keep the executive summary concise.
Transcript lines may start with a start time such as [12.5s] and a speaker label such
as [speaker_1]. When they do, attach the closest supporting start time (in seconds) to
each key point, decision, action, or question.
If speakers are labelled, use those labels when identifying participants or
action owners; never infer a person's real name from a speaker label.
Types matter: participants is an array of plain strings (a speaker label such as
"speaker_1", or a name that is explicitly spoken), never objects. status is always
the string "open", never null. Use null only for owner, due_date, rationale and
start_seconds when they are not explicit; title and executive_summary are strings."""

_SCHEMA_HINT = (
    "Create structured meeting notes from this source data. "
    "Return JSON with fields: title, executive_summary, key_points "
    "(text,start_seconds), decisions (text,rationale,start_seconds), "
    "action_items (text,owner,due_date,status,start_seconds), "
    "open_questions (text,start_seconds), participants. "
    'Shape: {"title": "...", "executive_summary": "...", "key_points": [{"text": "...", "start_seconds": 12.5}], '
    '"decisions": [], "action_items": [{"text": "...", "owner": null, "due_date": null, "status": "open", '
    '"start_seconds": null}], "open_questions": [], "participants": ["speaker_1"]}. '
    "Do not add markdown fences."
)


def _speaker_names(speakers: Sequence[dict[str, Any]]) -> list[str]:
    """Plain labels or names (not the raw objects, which small models tend to echo back)."""
    names: list[str] = []
    for speaker in speakers:
        name = ""
        if isinstance(speaker, dict):
            name = str(speaker.get("name") or speaker.get("label") or speaker.get("speaker_id") or "").strip()
        elif isinstance(speaker, str):
            name = speaker.strip()
        if name and name not in names:
            names.append(name)
    return names


def build_user_prompt(transcript_text: str, speakers: Sequence[dict[str, Any]]) -> str:
    parts = [_SCHEMA_HINT]
    names = _speaker_names(speakers)
    if names:
        parts.append(f"Speakers: {', '.join(names)}")
    parts.append(f"Transcript:\n{transcript_text}")
    return "\n\n".join(parts)
