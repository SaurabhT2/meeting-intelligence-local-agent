"""Turns a claimed transcription job into a transcript: download, transcribe, optionally diarize."""

from __future__ import annotations

import gc
import logging
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from models.errors import ProcessingError
from models.jobs import ClaimedTranscriptionJob, TranscriptionResult
from transcription.audio_utils import (
    UnsupportedFileError,
    is_supported_extension,
    probe_duration_seconds,
    validate_input_file,
)
from transcription.device_utils import DeviceInfo, resolve_device
from transcription.environment_check import get_backend_versions, run_environment_check
from transcription.transcription_engine import WHISPER_MODELS, TranscriptionEngine
from worker.ports import AudioStore, Diarizer

logger = logging.getLogger(__name__)

PROVIDER_ID = "faster-whisper-local"
BEAM_SIZE = 5


class FasterWhisperProcessor:
    provider_id = PROVIDER_ID

    def __init__(
        self,
        audio_store: AudioStore,
        *,
        model_size: str,
        device: str,
        compute_type: str,
        default_language: str | None = None,
        diarizer: Diarizer | None = None,
    ) -> None:
        self._audio_store = audio_store
        self._default_model = model_size
        self._device = device
        self._compute_type = compute_type
        self._default_language = default_language
        self._diarizer = diarizer
        self._engine: TranscriptionEngine | None = None
        self._device_info: DeviceInfo | None = None

    def process(self, job: ClaimedTranscriptionJob) -> TranscriptionResult:
        # Cheap checks first so a bad job never costs a download or a model load.
        model = job.requested_model or self._default_model
        if model not in WHISPER_MODELS:
            raise ProcessingError("UNSUPPORTED_WHISPER_MODEL")
        if not job.audio_object_path:
            raise ProcessingError("AUDIO_OBJECT_NOT_CONFIGURED")
        suffix = Path(urlsplit(job.audio_object_path).path).suffix.lower()
        if not suffix:
            raise ProcessingError("AUDIO_FILE_EXTENSION_MISSING")
        if not is_supported_extension(suffix):
            raise ProcessingError("UNSUPPORTED_AUDIO_FILE")

        engine = self._engine_for(model)
        with TemporaryDirectory(prefix="meeting-transcription-") as tmp:
            audio_path = Path(tmp) / f"input-audio{suffix}"
            self._download(job.audio_object_path, audio_path)
            segments, info = self._transcribe(engine, audio_path, job.language, job.initial_prompt)
            diarization = self._diarize(audio_path, segments)
            media_seconds = probe_duration_seconds(audio_path)

        speakers = [s.model_dump() for s in diarization.speakers] if diarization else []
        if diarization:
            segments = [s.model_dump() for s in diarization.segments]
        device_info = engine.device_info
        fw_version, ct2_version = get_backend_versions()
        return TranscriptionResult(
            provider_id=PROVIDER_ID,
            text=" ".join(s["text"] for s in segments).strip(),
            language=info.detected_language,
            language_probability=info.language_confidence,
            duration_seconds=media_seconds or max((s["end"] for s in segments), default=0.0),
            segments=segments,
            model=model,
            faster_whisper_version=fw_version,
            ctranslate2_version=ct2_version,
            device=device_info.device,
            compute_type=device_info.compute_type,
            gpu_name=device_info.gpu_name,
            speakers=speakers,
            diarization_provider=diarization.provider if diarization else None,
            diarization_model=diarization.model if diarization else None,
        )

    @property
    def default_model(self) -> str:
        return self._default_model

    def engine_for(self, model: str | None = None) -> TranscriptionEngine:
        """The shared loaded model (batch jobs and live chunks use one copy, not two)."""
        return self._engine_for(model or self._default_model)

    def fetch_audio(self, object_path: str, destination: Path) -> None:
        self._download(object_path, destination)

    def _engine_for(self, model: str) -> TranscriptionEngine:
        """Return a loaded engine for `model`, reloading only when the model changes."""
        if self._engine is not None and self._engine.model_size == model:
            return self._engine
        self._engine = None  # release the old model's memory before loading the next
        gc.collect()
        try:
            device_info = self._device_info or self._resolve_device()
            self._device_info = device_info
            self._engine = TranscriptionEngine(model, device_info)
        except RuntimeError as exc:
            logger.error("Whisper model initialization failed: %s", exc)
            raise ProcessingError("WHISPER_MODEL_INITIALIZATION_FAILED", retryable=True) from exc
        return self._engine

    def _resolve_device(self) -> DeviceInfo:
        report = run_environment_check(self._device)
        if report.is_fatal:
            logger.error("Environment validation failed: %s", "; ".join(report.fatal_errors))
            raise ProcessingError("WORKER_ENVIRONMENT_INVALID")
        return resolve_device(self._device, self._compute_type, report)

    def _download(self, object_path: str, destination: Path) -> None:
        try:
            self._audio_store.download(object_path, destination)
        except Exception as exc:
            raise ProcessingError("AUDIO_DOWNLOAD_FAILED", retryable=True) from exc
        try:
            validate_input_file(destination)
        except (FileNotFoundError, UnsupportedFileError) as exc:
            raise ProcessingError("AUDIO_FILE_VALIDATION_FAILED") from exc
        if destination.stat().st_size == 0:
            raise ProcessingError("AUDIO_FILE_EMPTY")

    def _transcribe(
        self, engine: TranscriptionEngine, audio_path: Path, language: str | None, initial_prompt: str | None = None
    ):
        try:
            stream, info = engine.transcribe_stream(
                audio_path,
                language=language or self._default_language,
                beam_size=BEAM_SIZE,
                use_vad=True,
                initial_prompt=initial_prompt,
            )
            return [asdict(segment) for segment in stream], info
        except Exception as exc:
            logger.exception("Whisper inference failed")
            raise ProcessingError("WHISPER_INFERENCE_FAILED", retryable=True) from exc

    def _diarize(self, audio_path: Path, segments: list[dict]):
        """Speaker labels are an enhancement: if they fail, still deliver the transcript."""
        if self._diarizer is None or not segments:
            return None
        try:
            return self._diarizer.diarize(audio_path, segments)
        except Exception:
            logger.exception("Speaker diarization failed; delivering the transcript without speaker labels")
            return None
