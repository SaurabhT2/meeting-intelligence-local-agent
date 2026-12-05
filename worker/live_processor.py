"""Transcribes one ~30 s chunk of a live session, using the previous chunk's text as context."""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from models.errors import ProcessingError
from models.live import ClaimedLiveChunk, LiveChunkResult
from transcription.audio_utils import is_supported_extension
from worker.transcription_processor import FasterWhisperProcessor

logger = logging.getLogger(__name__)

# Live text appears a few seconds after each chunk, so favour speed over the last bit of accuracy:
# the finished recording is re-transcribed in full (with speakers) anyway.
LIVE_BEAM_SIZE = 3
PROMPT_CHARS = 400  # tail of the previous chunk; Whisper only looks at the last ~224 tokens


def prompt_from(previous_text: str | None) -> str | None:
    """Context for the next chunk: the end of what was just said, cut at a word boundary."""
    text = (previous_text or "").strip()
    if not text:
        return None
    if len(text) <= PROMPT_CHARS:
        return text
    tail = text[-PROMPT_CHARS:]
    cut = tail.find(" ")
    return (tail[cut + 1:] if cut != -1 else tail).strip() or None


class LiveChunkProcessor:
    provider_id = "faster-whisper-live"

    def __init__(self, transcriber: FasterWhisperProcessor, *, default_language: str | None = None) -> None:
        self._transcriber = transcriber
        self._default_language = default_language

    def process(self, chunk: ClaimedLiveChunk) -> LiveChunkResult:
        if not chunk.audio_object_path:
            raise ProcessingError("AUDIO_OBJECT_NOT_CONFIGURED")
        suffix = Path(urlsplit(chunk.audio_object_path).path).suffix.lower()
        if not is_supported_extension(suffix):
            raise ProcessingError("UNSUPPORTED_AUDIO_FILE")

        engine = self._transcriber.engine_for(chunk.requested_model)  # shared cache; honor the session model
        with TemporaryDirectory(prefix="live-chunk-") as tmp:
            audio_path = Path(tmp) / f"chunk{suffix}"
            self._transcriber.fetch_audio(chunk.audio_object_path, audio_path)
            try:
                stream, info = engine.transcribe_stream(
                    audio_path,
                    language=chunk.language or self._default_language,
                    beam_size=LIVE_BEAM_SIZE,
                    use_vad=True,  # silence yields no segments instead of invented text
                    initial_prompt=prompt_from(chunk.previous_text),
                )
                raw = [asdict(segment) for segment in stream]
            except Exception as exc:
                logger.exception("Live chunk inference failed")
                raise ProcessingError("WHISPER_INFERENCE_FAILED", retryable=True) from exc

        segments = [
            {
                "start": round(seg["start"] + chunk.start_seconds, 3),
                "end": round(seg["end"] + chunk.start_seconds, 3),
                "text": seg["text"].strip(),
            }
            for seg in raw
            if seg["text"].strip()
        ]
        text = " ".join(seg["text"] for seg in segments).strip()
        # Whisper occasionally parrots its own prompt; a verbatim repeat of the previous chunk is noise.
        if text and text == (chunk.previous_text or "").strip():
            text, segments = "", []
        return LiveChunkResult(
            text=text,
            segments=segments,
            language=info.detected_language,
            language_probability=info.language_confidence,
        )
