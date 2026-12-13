"""Composition root: local model execution only; the API owns task lifecycle and persistence."""
from __future__ import annotations

from diarization.pyannote_diarizer import PyannoteDiarizer
from integrations.api.client import LocalAgentAPIClient
from integrations.api.queues import APILiveChunkQueue, APILocalInferenceQueue, APITranscriptionQueue
from integrations.api.storage import SignedURLStorage
from worker.config import Settings, secret_value
from worker.live_processor import LiveChunkProcessor
from worker.loop import AgentLoop
from worker.ollama_processor import OllamaInferenceProcessor
from worker.queue_worker import LeasePolicy, QueueWorker
from worker.resources import query_gpu_free_memory_mib
from worker.transcription_processor import FasterWhisperProcessor, WhisperCppProcessor


def build_agent(settings: Settings, api_client: LocalAgentAPIClient | None = None) -> AgentLoop:
    api_url, token = settings.require_api()
    api = api_client or LocalAgentAPIClient(api_url, token)
    policy = LeasePolicy(
        lease_seconds=settings.worker_lease_seconds,
        heartbeat_seconds=settings.worker_heartbeat_seconds,
        retry_delay_seconds=settings.worker_retry_delay_seconds,
    )

    storage = SignedURLStorage()
    transcriber = _transcription_processor(settings, storage)
    workers = []
    if settings.live_transcription_enabled:
        live = LiveChunkProcessor(transcriber, default_language=settings.whisper_default_language)
        workers.append(QueueWorker("live-transcription", APILiveChunkQueue(api), live, policy))
    workers.append(QueueWorker("transcription", APITranscriptionQueue(api), transcriber, policy))
    inference_processor = OllamaInferenceProcessor(
        settings.meeting_notes_base_url,
        api_key=secret_value(settings.meeting_notes_api_key),
        timeout_seconds=settings.meeting_notes_timeout_seconds,
    )
    inference_capabilities = {
        "operations": ["chat_completions", "embeddings"],
        "models": sorted({settings.meeting_notes_model, settings.meeting_embedding_model}),
    }
    workers.append(
        QueueWorker(
            "ollama-inference",
            APILocalInferenceQueue(api, capabilities=inference_capabilities),
            inference_processor,
            policy,
        )
    )
    gpu_probe = None
    if settings.gpu_min_free_mib > 0:
        if settings.whisper_device != "cuda":
            raise ValueError("GPU_MIN_FREE_MIB requires WHISPER_DEVICE=cuda.")
        def gpu_probe() -> int:
            return query_gpu_free_memory_mib(settings.gpu_index)
    return AgentLoop(
        workers,
        poll_interval_seconds=settings.worker_poll_interval_seconds,
        gpu_min_free_mib=settings.gpu_min_free_mib,
        gpu_memory_probe=gpu_probe,
    )


def _transcription_processor(
    settings: Settings, storage: SignedURLStorage
) -> FasterWhisperProcessor | WhisperCppProcessor:
    diarizer = None
    if settings.diarization_enabled:
        diarizer = PyannoteDiarizer(
            settings.diarization_model,
            secret_value(settings.diarization_hf_token) or "",
            device=settings.diarization_device,
            min_speakers=settings.diarization_min_speakers,
            max_speakers=settings.diarization_max_speakers,
        )
    if settings.whisper_provider == "whisper.cpp":
        if settings.whisper_cpp_model_path is None:
            raise ValueError("WHISPER_CPP_MODEL_PATH is required for whisper.cpp.")
        return WhisperCppProcessor(
            storage,
            binary=settings.whisper_cpp_binary,
            model_path=settings.whisper_cpp_model_path,
            threads=settings.whisper_cpp_threads,
            timeout_seconds=settings.whisper_cpp_timeout_seconds,
            default_language=settings.whisper_default_language,
            diarizer=diarizer,
        )
    return FasterWhisperProcessor(
        storage,
        model_size=settings.whisper_model_size,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        default_language=settings.whisper_default_language,
        diarizer=diarizer,
    )
