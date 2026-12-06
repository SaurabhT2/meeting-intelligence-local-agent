"""Faster-Whisper (CTranslate2) model loading and lazy segment streaming."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from transcription.device_utils import DeviceInfo
from transcription.environment_check import INSTALL_HINT

logger = logging.getLogger("transcribe")

WHISPER_MODELS = frozenset({
    "tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en",
    "large-v1", "large-v2", "large-v3", "large-v3-turbo", "distil-large-v3",
})

LANGUAGE_NAMES = {
    "en": "English", "hi": "Hindi", "ur": "Urdu", "bn": "Bengali", "ta": "Tamil",
    "te": "Telugu", "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi",
}


@dataclass(frozen=True, slots=True)
class Segment:
    start: float
    end: float
    text: str
    words: list[dict[str, float | str | None]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TranscriptionInfo:
    detected_language: str
    language_confidence: float


class TranscriptionEngine:
    """A loaded faster-whisper model bound to one device configuration."""

    def __init__(self, model_size: str, device_info: DeviceInfo) -> None:
        self.model_size = model_size
        self.device_info = device_info
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(f"faster-whisper is not installed. Run: {INSTALL_HINT}") from exc

        logger.info(
            "Loading model '%s' on device=%s compute_type=%s ...",
            model_size, device_info.device, device_info.compute_type,
        )
        try:
            self._model = WhisperModel(
                model_size, device=device_info.device, compute_type=device_info.compute_type
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model '{model_size}' on {device_info.device} "
                f"with compute_type={device_info.compute_type}: {exc}"
            ) from exc
        logger.info("Model loaded successfully.")

    def transcribe_stream(
        self,
        audio_path: Path,
        language: str | None,
        beam_size: int,
        use_vad: bool,
        initial_prompt: str | None = None,
    ) -> tuple[Iterator[Segment], TranscriptionInfo]:
        """Start transcription and return (lazy segments, language info).

        Segments are decoded only as the caller iterates, so callers can report progress and
        keep partial output if interrupted. Language info is available immediately.
        """
        try:
            raw_segments, raw_info = self._model.transcribe(
                str(audio_path),
                language=language,
                beam_size=beam_size,
                vad_filter=use_vad,
                vad_parameters={"min_silence_duration_ms": 500} if use_vad else None,
                condition_on_previous_text=True,
                initial_prompt=initial_prompt,
                word_timestamps=True,
            )
        except Exception as exc:
            raise RuntimeError(f"Transcription failed for {audio_path}: {exc}") from exc

        info = TranscriptionInfo(
            detected_language=getattr(raw_info, "language", "unknown"),
            language_confidence=float(getattr(raw_info, "language_probability", 0.0)),
        )
        def convert_segment(segment: object) -> Segment:
            words: list[dict[str, float | str | None]] = []
            for raw_word in getattr(segment, "words", None) or []:
                word_text = str(getattr(raw_word, "word", "")).strip()
                try:
                    start = float(getattr(raw_word, "start"))
                    end = float(getattr(raw_word, "end"))
                except (TypeError, ValueError):
                    continue
                if not word_text or not math.isfinite(start) or not math.isfinite(end):
                    continue
                if start < 0 or end < start:
                    continue

                raw_probability = getattr(raw_word, "probability", None)
                try:
                    probability = float(raw_probability) if raw_probability is not None else None
                except (TypeError, ValueError):
                    probability = None
                if probability is not None:
                    probability = (
                        max(0.0, min(1.0, probability))
                        if math.isfinite(probability)
                        else None
                    )
                words.append({
                    "word": word_text,
                    "start": start,
                    "end": end,
                    "probability": probability,
                })
            return Segment(
                start=float(getattr(segment, "start")),
                end=float(getattr(segment, "end")),
                text=str(getattr(segment, "text")).strip(),
                words=words,
            )

        return (convert_segment(segment) for segment in raw_segments), info
