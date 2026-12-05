"""Merge per-chunk notes into one document."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TypeVar

from models.meeting_notes import EvidencePoint, MeetingNotes

P = TypeVar("P", bound=EvidencePoint)


def merge_notes(partials: Sequence[MeetingNotes]) -> MeetingNotes:
    summaries = dict.fromkeys(s for p in partials if (s := p.executive_summary.strip()))
    return MeetingNotes(
        title=partials[0].title,
        executive_summary=" ".join(summaries),
        key_points=_unique(pt for p in partials for pt in p.key_points),
        decisions=_unique(pt for p in partials for pt in p.decisions),
        action_items=_unique(pt for p in partials for pt in p.action_items),
        open_questions=_unique(pt for p in partials for pt in p.open_questions),
        participants=list(dict.fromkeys(name for p in partials for name in p.participants)),
    )


def _unique(items: Iterable[P]) -> list[P]:
    """Drop repeats by case-insensitive text, keeping first occurrence order."""
    seen: set[str] = set()
    merged: list[P] = []
    for item in items:
        key = item.text.strip().casefold()
        if key and key not in seen:
            seen.add(key)
            merged.append(item)
    return merged
