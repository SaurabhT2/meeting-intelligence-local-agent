"""Turn the language model's JSON into valid meeting notes, forgiving its usual slips.

Small local models follow a schema loosely: they put ``null`` where a string is required, return
objects where a plain string was asked for, add extra keys, or wrap the JSON in markdown fences.
The persisted contract (`MeetingNotes`) stays strict; this layer repairs *form* only. It never
invents content: anything it cannot interpret is dropped or reset to a neutral default.
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

from pydantic import ValidationError

from models.meeting_notes import MeetingNotes
from notes.errors import InvalidModelOutput

_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CLOCK = re.compile(r"^\[?\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*\]?$")
_EMPTY_WORDS = {"", "null", "none", "n/a", "na", "unknown", "unassigned", "tbd", "-"}
_TEXT_KEYS = ("text", "description", "summary", "title", "action", "item", "point", "question", "decision")


def parse_notes_json(raw: str) -> MeetingNotes:
    """Parse and validate model output; raises InvalidModelOutput if it cannot be rescued."""
    data = _load_object(raw)
    try:
        return MeetingNotes.model_validate(normalize_notes(data))
    except ValidationError as exc:
        raise InvalidModelOutput("Model output did not match the notes schema.") from exc


def _load_object(raw: str) -> dict[str, Any]:
    text = _FENCE.sub("", (raw or "").strip()).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise InvalidModelOutput("Model output was not JSON.")
    try:
        data = json.loads(text[start : end + 1])
    except ValueError as exc:
        raise InvalidModelOutput("Model output was not valid JSON.") from exc
    if not isinstance(data, dict):
        raise InvalidModelOutput("Model output was not a JSON object.")
    return data


def normalize_notes(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": _text(data.get("title")) or "Meeting notes",
        "executive_summary": _text(data.get("executive_summary") or data.get("summary")),
        "key_points": _points(data.get("key_points")),
        "decisions": _points(data.get("decisions"), rationale=True),
        "action_items": _points(data.get("action_items"), action=True),
        "open_questions": _points(data.get("open_questions")),
        "participants": _participants(data.get("participants")),
    }


def _points(value: Any, *, rationale: bool = False, action: bool = False) -> list[dict[str, Any]]:
    items = value if isinstance(value, list) else []
    result: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            source = item
        elif isinstance(item, str):
            source = {"text": item}
        else:
            continue  # a bare number or null is not a point
        text = next((_text(source.get(k)) for k in _TEXT_KEYS if _text(source.get(k))), "")
        if not text:
            continue
        point: dict[str, Any] = {"text": text, "start_seconds": _seconds(source.get("start_seconds"))}
        if rationale:
            point["rationale"] = _text(source.get("rationale")) or None
        if action:
            point["owner"] = _person(source.get("owner"))
            point["due_date"] = _date(source.get("due_date"))
            point["status"] = (_text(source.get("status")).lower() or "open")[:40]
        result.append(point)
    return result


def _participants(value: Any) -> list[str]:
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, list):
        return []
    names = (_person(item) for item in value)
    return list(dict.fromkeys(name for name in names if name))


def _person(value: Any) -> str | None:
    """A name from a string, or from {'name': ..., 'label': ...} (models copy the speaker list)."""
    if isinstance(value, dict):
        value = value.get("name") or value.get("label") or value.get("speaker_id")
    elif isinstance(value, list):
        value = ", ".join(filter(None, (_person(v) for v in value)))
    text = _text(value)
    return None if text.lower() in _EMPTY_WORDS else text


def _text(value: Any) -> str:
    if value is None or isinstance(value, (dict, bool)):
        return ""
    if isinstance(value, list):
        return " ".join(filter(None, (_text(v) for v in value)))
    return str(value).strip()


def _seconds(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if value >= 0 else None
    text = str(value).strip()
    clock = _CLOCK.match(text)
    if clock:
        a, b, c = clock.groups()
        return float(int(a) * 3600 + int(b) * 60 + int(c)) if c else float(int(a) * 60 + int(b))
    number = _NUMBER.search(text)
    return float(number.group()) if number and "-" not in text[: number.start()] else None


def _date(value: Any) -> str | None:
    """Only a real calendar date survives; 'next Friday' is not a due date."""
    match = _ISO_DATE.match(_text(value))
    if not match:
        return None
    try:
        return date.fromisoformat(match.group()).isoformat()
    except ValueError:  # e.g. 2026-02-31
        return None
