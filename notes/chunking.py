"""Split a transcript into bounded windows for the LLM."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def build_chunks(
    transcript: str,
    segments: Sequence[Mapping[str, Any]],
    chunk_chars: int,
) -> list[str]:
    """Return text windows of roughly `chunk_chars`.

    With segments, each line carries its start time and speaker label, and windows break only
    between segments. Without usable segments the plain transcript is split on spaces.
    """
    lines = [line for line in map(_format_segment, segments) if line]
    if not lines:
        return _split_plain_text(transcript, chunk_chars)

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for line in lines:
        if current and size + len(line) > chunk_chars:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    chunks.append("\n".join(current))
    return chunks


def _format_segment(segment: Mapping[str, Any]) -> str:
    text = str(segment.get("text", "")).strip()
    if not text:
        return ""
    start = segment.get("start")
    prefix = f"[{start}s]" if start is not None else ""
    speaker = segment.get("speaker_id")
    if speaker:
        prefix = f"{prefix} [{speaker}]".strip()
    return f"{prefix} {text}".strip()


def _split_plain_text(text: str, chunk_chars: int) -> list[str]:
    text = text.strip()
    chunks: list[str] = []
    pos, end = 0, len(text)
    while pos < end:
        if end - pos <= chunk_chars:
            chunks.append(text[pos:])
            break
        split = text.rfind(" ", pos, pos + chunk_chars + 1)
        if split < pos + chunk_chars // 2:
            split = pos + chunk_chars
        chunks.append(text[pos:split])
        pos = split
        while pos < end and text[pos].isspace():
            pos += 1
    return chunks
