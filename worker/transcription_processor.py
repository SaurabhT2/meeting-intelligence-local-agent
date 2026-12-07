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



class WhisperCppProcessor:
    """Local whisper.cpp CLI adapter with the same API-brokered job/result contract."""

    provider_id = "whisper.cpp-local"

    def __init__(
        self,
        audio_store: AudioStore,
        *,
        binary: str,
        model_path: Path,
        threads: int = 4,
        timeout_seconds: int = 1800,
        default_language: str | None = None,
        diarizer: Diarizer | None = None,
    ) -> None:
        self._audio_store = audio_store
        self._binary = binary
        self._model_path = Path(model_path).expanduser()
        self._threads = max(1, threads)
        self._timeout_seconds = max(1, timeout_seconds)
        self._default_language = default_language
        self._diarizer = diarizer

    @staticmethod
    def _seconds(value) -> float:
        if isinstance(value, (int, float)):
            return max(0.0, float(value) / 1000.0)
        if not isinstance(value, str):
            return 0.0
        parts = value.replace(",", ".").split(":")
        try:
            seconds = float(parts[-1])
            minutes = float(parts[-2]) if len(parts) > 1 else 0.0
            hours = float(parts[-3]) if len(parts) > 2 else 0.0
            return max(0.0, hours * 3600 + minutes * 60 + seconds)
        except (TypeError, ValueError):
            return 0.0

    def process(self, job: ClaimedTranscriptionJob) -> TranscriptionResult:
        import json
        import shutil
        import subprocess

        if not job.audio_object_path:
            raise ProcessingError("AUDIO_OBJECT_NOT_CONFIGURED")
        if not self._model_path.is_file():
            raise ProcessingError("WHISPER_CPP_MODEL_NOT_FOUND")
        executable = shutil.which(self._binary)
        if executable is None and Path(self._binary).is_file():
            executable = str(Path(self._binary))
        if executable is None:
            raise ProcessingError("WHISPER_CPP_BINARY_NOT_FOUND")
        suffix = Path(urlsplit(job.audio_object_path).path).suffix.lower()
        if not suffix:
            raise ProcessingError("AUDIO_FILE_EXTENSION_MISSING")
        if not is_supported_extension(suffix):
            raise ProcessingError("UNSUPPORTED_AUDIO_FILE")
        configured_model = self._model_path.stem.removeprefix("ggml-")
        if job.requested_model and job.requested_model not in {configured_model, self._model_path.stem}:
            raise ProcessingError("UNSUPPORTED_WHISPER_MODEL")

        with TemporaryDirectory(prefix="meeting-whisper-cpp-") as tmp:
            audio_path = Path(tmp) / f"input-audio{suffix}"
            try:
                self._audio_store.download(job.audio_object_path, audio_path)
            except Exception as exc:
                raise ProcessingError("AUDIO_DOWNLOAD_FAILED", retryable=True) from exc
            try:
                validate_input_file(audio_path)
            except (FileNotFoundError, UnsupportedFileError) as exc:
                raise ProcessingError("AUDIO_FILE_VALIDATION_FAILED") from exc
            if audio_path.stat().st_size == 0:
                raise ProcessingError("AUDIO_FILE_EMPTY")

            output_prefix = Path(tmp) / "transcript"
            command = [
                executable, "-m", str(self._model_path), "-f", str(audio_path),
                "-oj", "-of", str(output_prefix), "-t", str(self._threads), "-np",
            ]
            language = job.language or self._default_language
            if language:
                command.extend(["-l", language])
            if job.initial_prompt:
                command.extend(["-p", job.initial_prompt])
            try:
                subprocess.run(
                    command, check=True, capture_output=True, text=True,
                    timeout=self._timeout_seconds,
                )
            except subprocess.TimeoutExpired as exc:
                raise ProcessingError("WHISPER_CPP_TIMEOUT", retryable=True) from exc
            except subprocess.CalledProcessError as exc:
                raise ProcessingError("WHISPER_CPP_INFERENCE_FAILED", retryable=True) from exc
            except OSError as exc:
                raise ProcessingError("WHISPER_CPP_EXECUTION_FAILED") from exc
            try:
                payload = json.loads(output_prefix.with_suffix(".json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ProcessingError("WHISPER_CPP_OUTPUT_INVALID") from exc

            raw_segments = payload.get("transcription") or payload.get("segments") or []
            segments = []
            for row in raw_segments:
                if not isinstance(row, dict):
                    continue
                offsets = row.get("offsets") if isinstance(row.get("offsets"), dict) else {}
                timestamps = row.get("timestamps") if isinstance(row.get("timestamps"), dict) else {}
                start = self._seconds(offsets.get("from", timestamps.get("from")))
                end = max(start, self._seconds(offsets.get("to", timestamps.get("to"))))
                text = str(row.get("text") or "").strip()
                if text:
                    segments.append({"start": start, "end": end, "text": text, "words": []})
            result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
            detected_language = result.get("language") or payload.get("language") or language or "unknown"
            duration = probe_duration_seconds(audio_path) or max(
                (segment["end"] for segment in segments), default=0.0
            )
            diarization = None
            if self._diarizer is not None and segments:
                try:
                    diarization = self._diarizer.diarize(audio_path, segments)
                except Exception:
                    logger.exception(
                        "Speaker diarization failed for whisper.cpp; delivering transcript without speaker labels"
                    )

        if diarization:
            segments = [segment.model_dump() for segment in diarization.segments]
            speakers = [speaker.model_dump() for speaker in diarization.speakers]
        else:
            speakers = []
        return TranscriptionResult(
            provider_id=self.provider_id,
            text=" ".join(segment["text"] for segment in segments).strip(),
            language=str(detected_language),
            language_probability=float(
                result.get("language_probability") or payload.get("language_probability") or 0.0
            ),
            duration_seconds=duration,
            segments=segments,
            model=self._model_path.name,
            faster_whisper_version="not-used",
            ctranslate2_version="not-used",
            device="cpu",
            compute_type="whisper.cpp",
            gpu_name=None,
            speakers=speakers,
            diarization_provider=diarization.provider if diarization else None,
            diarization_model=diarization.model if diarization else None,
        )
