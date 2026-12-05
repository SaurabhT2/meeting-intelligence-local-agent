"""Media validation and inspection.

faster-whisper decodes audio itself (through PyAV), so no pre-conversion is needed. Duration is
read with PyAV too, which removes the need for an FFmpeg install on PATH; ffprobe is only a
fallback.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

logger = logging.getLogger("transcribe")

SUPPORTED_EXTENSIONS = frozenset({".mp3", ".wav", ".m4a", ".aac", ".mp4", ".mkv", ".mov"})


class UnsupportedFileError(Exception):
    """The input is not a supported media file."""


class MediaProbeError(Exception):
    """The media file could not be inspected."""


def is_supported_extension(suffix: str) -> bool:
    return suffix.lower() in SUPPORTED_EXTENSIONS


def validate_input_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if not path.is_file():
        raise UnsupportedFileError(f"Input path is not a file: {path}")
    if not is_supported_extension(path.suffix):
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileError(
            f"Unsupported file extension '{path.suffix}'. Supported: {supported}"
        )


def probe_duration_seconds(path: Path) -> float:
    """Media duration in seconds; 0.0 when it cannot be determined."""
    try:
        return _duration_with_av(path)
    except ImportError:
        return _duration_with_ffprobe(path)
    except Exception as exc:  # corrupt/odd container: duration is best-effort metadata
        logger.warning("Could not read duration of %s: %s", path, exc)
        return 0.0


def get_file_size_bytes(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError as exc:
        logger.warning("Could not determine file size for %s: %s", path, exc)
        return 0


def _duration_with_av(path: Path) -> float:
    import av

    with av.open(str(path)) as container:
        return float(container.duration) / av.time_base if container.duration else 0.0


def _duration_with_ffprobe(path: Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
    except FileNotFoundError as exc:
        raise MediaProbeError("Neither PyAV nor ffprobe is available to read media duration.") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaProbeError(f"ffprobe timed out while probing {path}") from exc
    except subprocess.CalledProcessError as exc:
        logger.warning("ffprobe failed for %s: %s", path, exc.stderr.strip())
        return 0.0
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except (KeyError, ValueError) as exc:
        logger.warning("Could not parse duration for %s: %s", path, exc)
        return 0.0
