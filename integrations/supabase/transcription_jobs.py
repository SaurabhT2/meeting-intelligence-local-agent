"""Transcription job queue (claim / heartbeat / complete / fail) over PostgREST."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from integrations.supabase.client import SupabaseClient
from models.errors import JobLeaseLost
from models.jobs import ClaimedTranscriptionJob, TranscriptionResult

_TABLE = "transcription_jobs"


class SupabaseTranscriptionQueue:
    def __init__(self, client: SupabaseClient) -> None:
        self._db = client

    def claim_next(self, worker_id: str, lease_seconds: int) -> ClaimedTranscriptionJob | None:
        rows = self._db.rpc(
            "claim_transcription_job",
            {"p_worker_id": worker_id, "p_lease_seconds": lease_seconds},
        )
        if not rows:
            return None
        row = rows[0]
        return ClaimedTranscriptionJob(
            job_id=row["id"],
            owner_id=row["owner_id"],
            audio_object_path=row.get("audio_object_path"),
            requested_model=row.get("requested_model"),
            language=row.get("language"),
            attempt_count=row["attempt_count"],
            max_attempts=row["max_attempts"],
            initial_prompt=row.get("initial_prompt"),
        )

    def renew_lease(self, job: ClaimedTranscriptionJob, worker_id: str, lease_seconds: int) -> None:
        now = datetime.now(UTC)
        self._patch_owned(
            job,
            worker_id,
            now,
            {
                "locked_until": (now + timedelta(seconds=lease_seconds)).isoformat(),
                "updated_at": now.isoformat(),
            },
        )

    def complete(self, job: ClaimedTranscriptionJob, worker_id: str, result: TranscriptionResult) -> None:
        payload = result.as_payload()
        rows = self._db.rpc(
            "complete_transcription_job",
            {
                "p_job_id": job.job_id,
                "p_worker_id": worker_id,
                "p_provider_id": result.provider_id,
                "p_result": payload,
                "p_segments": payload["segments"],
                "p_speakers": payload["speakers"],
                "p_diarization_provider": payload["diarization_provider"],
                "p_diarization_model": payload["diarization_model"],
            },
        )
        if not rows:
            raise JobLeaseLost(f"Worker {worker_id} no longer owns job {job.job_id}.")

    def fail(
        self,
        job: ClaimedTranscriptionJob,
        worker_id: str,
        error_code: str,
        retryable: bool,
        retry_delay_seconds: int,
    ) -> None:
        now = datetime.now(UTC)
        should_retry = retryable and job.attempt_count < job.max_attempts
        update: dict[str, Any] = {
            "status": "queued" if should_retry else "failed",
            "error_code": error_code[:100],
            "updated_at": now.isoformat(),
            "locked_by": None,
            "locked_until": None,
        }
        if should_retry:
            update["available_at"] = (now + timedelta(seconds=retry_delay_seconds)).isoformat()
        else:
            update["completed_at"] = now.isoformat()
        self._patch_owned(job, worker_id, now, update)

    def _patch_owned(
        self,
        job: ClaimedTranscriptionJob,
        worker_id: str,
        now: datetime,
        update: dict[str, Any],
    ) -> None:
        """PATCH the job only while this worker still holds an unexpired lease."""
        rows = self._db.rest(
            "PATCH",
            _TABLE,
            params={
                "id": f"eq.{job.job_id}",
                "status": "eq.processing",
                "locked_by": f"eq.{worker_id}",
                "locked_until": f"gt.{now.isoformat()}",
            },
            json=update,
            headers={"Prefer": "return=representation"},
        )
        if not rows:
            raise JobLeaseLost(f"Worker {worker_id} no longer owns job {job.job_id}.")
