"""Composition root: the only place that wires concrete adapters to the worker layer."""

from __future__ import annotations

from diarization.pyannote_diarizer import PyannoteDiarizer
from integrations.llm.chat_client import ChatCompletionsClient
from integrations.supabase.client import SupabaseClient
from integrations.supabase.live_chunks import SupabaseLiveChunkQueue
from integrations.supabase.meeting_notes_jobs import SupabaseNotesQueue
from integrations.supabase.meetings import SupabaseMeetingRepository
from integrations.supabase.storage import SupabaseStorage
from integrations.supabase.transcription_jobs import SupabaseTranscriptionQueue
from notes.generator import MeetingNotesGenerator
from worker.config import Settings, secret_value
from worker.live_processor import LiveChunkProcessor
from worker.loop import AgentLoop
from worker.notes_processor import MeetingNotesProcessor
from worker.queue_worker import LeasePolicy, QueueWorker
from worker.transcription_processor import FasterWhisperProcessor


def build_agent(settings: Settings) -> AgentLoop:
    url, key = settings.require_supabase()
    db = SupabaseClient(url, key)
    policy = LeasePolicy(
        lease_seconds=settings.worker_lease_seconds,
        heartbeat_seconds=settings.worker_heartbeat_seconds,
        retry_delay_seconds=settings.worker_retry_delay_seconds,
    )

    workers = []
    transcriber = _transcription_processor(settings, db)
    if settings.live_transcription_enabled:  # first, so live chunks get the first turn
        live = LiveChunkProcessor(transcriber, default_language=settings.whisper_default_language)
        workers.append(QueueWorker("live-transcription", SupabaseLiveChunkQueue(db), live, policy))
    if settings.notes_enabled:
        workers.append(QueueWorker("meeting-notes", SupabaseNotesQueue(db), _notes_processor(settings, db), policy))
    workers.append(QueueWorker("transcription", SupabaseTranscriptionQueue(db), transcriber, policy))
    return AgentLoop(workers, poll_interval_seconds=settings.worker_poll_interval_seconds)


def _transcription_processor(settings: Settings, db: SupabaseClient) -> FasterWhisperProcessor:
    diarizer = None
    if settings.diarization_enabled:
        diarizer = PyannoteDiarizer(
            settings.diarization_model,
            secret_value(settings.diarization_hf_token) or "",
            device=settings.diarization_device,
            min_speakers=settings.diarization_min_speakers,
            max_speakers=settings.diarization_max_speakers,
        )
    return FasterWhisperProcessor(
        SupabaseStorage(db, settings.audio_storage_bucket),
        model_size=settings.whisper_model_size,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        default_language=settings.whisper_default_language,
        diarizer=diarizer,
    )


def _notes_processor(settings: Settings, db: SupabaseClient) -> MeetingNotesProcessor:
    llm = ChatCompletionsClient(
        settings.meeting_notes_base_url or "",
        api_key=secret_value(settings.meeting_notes_api_key),
        timeout_seconds=settings.meeting_notes_timeout_seconds,
    )
    generator = MeetingNotesGenerator(
        llm,
        settings.meeting_notes_model,
        chunk_chars=settings.meeting_notes_chunk_chars,
        max_chunks=settings.meeting_notes_max_chunks,
    )
    return MeetingNotesProcessor(SupabaseMeetingRepository(db), generator)
