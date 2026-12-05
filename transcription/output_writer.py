"""Local output files for the standalone CLI: `<stem>.transcript.txt` and `<stem>.metadata.json`."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from transcription.formatting import format_timestamp
from transcription.transcription_engine import Segment

logger = logging.getLogger("transcribe")


def write_transcript(segments: Sequence[Segment], output_dir: Path, input_stem: str) -> Path:
    """Write timestamped lines; partial segment lists (after an interrupt) are fine."""
    lines = [
        f"[{format_timestamp(s.start)} --> {format_timestamp(s.end)}] {s.text}" for s in segments
    ]
    path = output_dir / f"{input_stem}.transcript.txt"
    _write(path, "\n".join(lines) + ("\n" if lines else ""))
    logger.debug("Transcript written to %s (%d segments)", path, len(segments))
    return path


def write_metadata(metadata: dict[str, Any], output_dir: Path, input_stem: str) -> Path:
    path = output_dir / f"{input_stem}.metadata.json"
    _write(path, json.dumps(metadata, indent=2, ensure_ascii=False))
    logger.debug("Metadata written to %s", path)
    return path


def _write(path: Path, content: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Failed to write {path}: {exc}") from exc
