"""Live chunk queue (claim / heartbeat / complete / fail) over the SQL functions in sql/."""

from __future__ import annotations

from integrations.supabase.client import SupabaseClient
from models.errors import JobLeaseLost
from models.live import ClaimedLiveChunk, LiveChunkResult


class SupabaseLiveChunkQueue:
    def __init__(self, client: SupabaseClient) -> None:
        self._db = client

    def claim_next(self, worker_id: str, lease_seconds: int) -> ClaimedLiveChunk | None:
        rows = self._db.rpc("claim_live_chunk", {"p_worker_id": worker_id, "p_lease_seconds": lease_seconds})
        if not rows:
            return None
        row = rows[0]
        return ClaimedLiveChunk(
            session_id=row["session_id"],
            chunk_index=row["chunk_index"],
            owner_id=row["owner_id"],
            audio_object_path=row.get("audio_object_path"),
            start_seconds=float(row["start_seconds"]),
            duration_seconds=float(row["duration_seconds"]),
            language=row.get("language"),
            previous_text=row.get("previous_text"),
            attempt_count=row["attempt_count"],
            max_attempts=row["max_attempts"],
            requested_model=row.get("requested_model"),
        )

    def renew_lease(self, chunk: ClaimedLiveChunk, worker_id: str, lease_seconds: int) -> None:
        rows = self._db.rpc(
            "renew_live_chunk_lease",
            {
                "p_session_id": chunk.session_id,
                "p_chunk_index": chunk.chunk_index,
                "p_worker_id": worker_id,
                "p_lease_seconds": lease_seconds,
            },
        )
        self._require_lease(rows, chunk, worker_id)

    def complete(self, chunk: ClaimedLiveChunk, worker_id: str, result: LiveChunkResult) -> None:
        rows = self._db.rpc(
            "complete_live_chunk",
            {
                "p_session_id": chunk.session_id,
                "p_chunk_index": chunk.chunk_index,
                "p_worker_id": worker_id,
                "p_text": result.text,
                "p_segments": result.segments,
                "p_language": result.language,
                "p_language_probability": result.language_probability,
            },
        )
        self._require_lease(rows, chunk, worker_id)

    def fail(
        self, chunk: ClaimedLiveChunk, worker_id: str, error_code: str, retryable: bool, retry_delay_seconds: int
    ) -> None:
        rows = self._db.rpc(
            "fail_live_chunk",
            {
                "p_session_id": chunk.session_id,
                "p_chunk_index": chunk.chunk_index,
                "p_worker_id": worker_id,
                "p_error_code": error_code,
                "p_retryable": retryable,
                "p_retry_delay_seconds": retry_delay_seconds,
            },
        )
        self._require_lease(rows, chunk, worker_id)

    @staticmethod
    def _require_lease(rows: list, chunk: ClaimedLiveChunk, worker_id: str) -> None:
        if not rows:
            raise JobLeaseLost(f"Worker {worker_id} no longer owns live chunk {chunk.job_id}.")
