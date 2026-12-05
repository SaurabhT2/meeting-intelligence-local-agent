"""Meeting-notes job queue; every state change is a server-side RPC."""

from __future__ import annotations

from integrations.supabase.client import SupabaseClient
from models.errors import JobLeaseLost
from models.jobs import ClaimedNotesJob, NotesResult


class SupabaseNotesQueue:
    def __init__(self, client: SupabaseClient) -> None:
        self._db = client

    def claim_next(self, worker_id: str, lease_seconds: int) -> ClaimedNotesJob | None:
        rows = self._db.rpc(
            "claim_meeting_notes_job",
            {"p_worker_id": worker_id, "p_lease_seconds": lease_seconds},
        )
        if not rows:
            return None
        row = rows[0]
        return ClaimedNotesJob(
            job_id=row["id"],
            owner_id=row["owner_id"],
            meeting_id=row["meeting_id"],
            requested_model=row.get("requested_model"),
            attempt_count=row["attempt_count"],
            max_attempts=row["max_attempts"],
        )

    def renew_lease(self, job: ClaimedNotesJob, worker_id: str, lease_seconds: int) -> None:
        self._require_owned(
            "renew_meeting_notes_job_lease",
            {"p_job_id": job.job_id, "p_worker_id": worker_id, "p_lease_seconds": lease_seconds},
            job,
            worker_id,
        )

    def complete(self, job: ClaimedNotesJob, worker_id: str, result: NotesResult) -> None:
        self._require_owned(
            "complete_meeting_notes_job",
            {
                "p_job_id": job.job_id,
                "p_worker_id": worker_id,
                "p_notes": result.notes.model_dump(mode="json"),
                "p_generated_by": result.generated_by,
            },
            job,
            worker_id,
        )

    def fail(
        self,
        job: ClaimedNotesJob,
        worker_id: str,
        error_code: str,
        retryable: bool,
        retry_delay_seconds: int,
    ) -> None:
        self._require_owned(
            "fail_meeting_notes_job",
            {
                "p_job_id": job.job_id,
                "p_worker_id": worker_id,
                "p_error_code": error_code[:100],
                "p_retryable": retryable,
                "p_retry_delay_seconds": retry_delay_seconds,
            },
            job,
            worker_id,
        )

    def _require_owned(self, function: str, payload: dict, job: ClaimedNotesJob, worker_id: str) -> None:
        if not self._db.rpc(function, payload):
            raise JobLeaseLost(f"Worker {worker_id} no longer owns notes job {job.job_id}.")
