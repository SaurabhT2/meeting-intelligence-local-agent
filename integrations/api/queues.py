"""Queue adapters that delegate all lifecycle operations to the API."""
from __future__ import annotations

from integrations.api.client import LocalAgentAPIClient
from models.jobs import ClaimedTranscriptionJob, TranscriptionResult
from models.inference import ClaimedLocalInferenceJob
from models.live import ClaimedLiveChunk, LiveChunkResult


class APITranscriptionQueue:
    def __init__(self, client: LocalAgentAPIClient) -> None:
        self._api = client

    def claim_next(self, worker_id: str, lease_seconds: int) -> ClaimedTranscriptionJob | None:
        job = self._api.claim("transcription", worker_id, lease_seconds)
        return ClaimedTranscriptionJob(**job) if job else None

    def renew_lease(self, job: ClaimedTranscriptionJob, worker_id: str, lease_seconds: int) -> None:
        self._api.heartbeat(
            job_type="transcription",
            worker_id=worker_id,
            lease_seconds=lease_seconds,
            job_id=job.job_id,
        )

    def complete(self, job: ClaimedTranscriptionJob, worker_id: str, result: TranscriptionResult) -> None:
        self._api.complete(
            job_type="transcription",
            worker_id=worker_id,
            job_id=job.job_id,
            provider_id=result.provider_id,
            result=result.as_payload(),
        )

    def fail(
        self,
        job: ClaimedTranscriptionJob,
        worker_id: str,
        error_code: str,
        retryable: bool,
        retry_delay_seconds: int,
    ) -> None:
        self._api.fail(
            job_type="transcription",
            worker_id=worker_id,
            job_id=job.job_id,
            error_code=error_code,
            retryable=retryable,
            retry_delay_seconds=retry_delay_seconds,
        )


class APILiveChunkQueue:
    def __init__(self, client: LocalAgentAPIClient) -> None:
        self._api = client

    def claim_next(self, worker_id: str, lease_seconds: int) -> ClaimedLiveChunk | None:
        job = self._api.claim("live_chunk", worker_id, lease_seconds)
        return ClaimedLiveChunk(**job) if job else None

    def renew_lease(self, job: ClaimedLiveChunk, worker_id: str, lease_seconds: int) -> None:
        self._api.heartbeat(
            job_type="live_chunk",
            worker_id=worker_id,
            lease_seconds=lease_seconds,
            session_id=job.session_id,
            chunk_index=job.chunk_index,
        )

    def complete(self, job: ClaimedLiveChunk, worker_id: str, result: LiveChunkResult) -> None:
        self._api.complete(
            job_type="live_chunk",
            worker_id=worker_id,
            session_id=job.session_id,
            chunk_index=job.chunk_index,
            result={
                "text": result.text,
                "segments": result.segments,
                "language": result.language,
                "language_probability": result.language_probability,
            },
        )

    def fail(
        self,
        job: ClaimedLiveChunk,
        worker_id: str,
        error_code: str,
        retryable: bool,
        retry_delay_seconds: int,
    ) -> None:
        self._api.fail(
            job_type="live_chunk",
            worker_id=worker_id,
            session_id=job.session_id,
            chunk_index=job.chunk_index,
            error_code=error_code,
            retryable=retryable,
            retry_delay_seconds=retry_delay_seconds,
        )



class APIMeetingNotesQueue:
    """Meeting intelligence jobs remain API-owned; this adapter only executes leased work."""

    def __init__(self, client: LocalAgentAPIClient) -> None:
        self._api = client

    def claim_next(self, worker_id: str, lease_seconds: int) -> ClaimedMeetingNotesJob | None:
        job = self._api.claim("meeting_notes", worker_id, lease_seconds)
        return ClaimedMeetingNotesJob(**job) if job else None

    def renew_lease(self, job: ClaimedMeetingNotesJob, worker_id: str, lease_seconds: int) -> None:
        self._api.heartbeat(job_type="meeting_notes", worker_id=worker_id,
                            lease_seconds=lease_seconds, job_id=job.job_id)

    def complete(self, job: ClaimedMeetingNotesJob, worker_id: str, result: MeetingNotesResult) -> None:
        self._api.complete(job_type="meeting_notes", worker_id=worker_id, job_id=job.job_id,
                           provider_id=result.generated_by, result=result.notes)

    def fail(self, job: ClaimedMeetingNotesJob, worker_id: str, error_code: str,
             retryable: bool, retry_delay_seconds: int) -> None:
        self._api.fail(job_type="meeting_notes", worker_id=worker_id, job_id=job.job_id,
                       error_code=error_code, retryable=retryable,
                       retry_delay_seconds=retry_delay_seconds)


class APILocalInferenceQueue:
    """Claims API-authored inference requests; never owns meeting/application workflow."""
    def __init__(self, client: LocalAgentAPIClient) -> None:
        self._api = client

    def claim_next(self, worker_id: str, lease_seconds: int) -> ClaimedLocalInferenceJob | None:
        job = self._api.claim("ollama_inference", worker_id, lease_seconds)
        return ClaimedLocalInferenceJob(**job) if job else None

    def renew_lease(self, job: ClaimedLocalInferenceJob, worker_id: str, lease_seconds: int) -> None:
        self._api.heartbeat(job_type="ollama_inference", worker_id=worker_id,
                            lease_seconds=lease_seconds, job_id=job.job_id)

    def complete(self, job: ClaimedLocalInferenceJob, worker_id: str, result: dict) -> None:
        self._api.complete(job_type="ollama_inference", worker_id=worker_id,
                           job_id=job.job_id, provider_id="ollama-local", result=result)

    def fail(self, job: ClaimedLocalInferenceJob, worker_id: str, error_code: str,
             retryable: bool, retry_delay_seconds: int) -> None:
        self._api.fail(job_type="ollama_inference", worker_id=worker_id, job_id=job.job_id,
                       error_code=error_code, retryable=retryable,
                       retry_delay_seconds=retry_delay_seconds)
