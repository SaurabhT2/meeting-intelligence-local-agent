"""Authenticated transport to the API-owned Local Agent task broker."""
from __future__ import annotations

from typing import Any, Literal

import httpx

from models.errors import JobLeaseLost


class LocalAgentAPIClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url or not token:
            raise ValueError("API_BASE_URL and LOCAL_AGENT_TOKEN are required.")
        self._http = client or httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"X-Local-Agent-Token": token},
            timeout=timeout_seconds,
        )
        if client is not None:
            self._http.headers.update({"X-Local-Agent-Token": token})

    def health(self) -> dict[str, Any]:
        response = self._http.get("/api/v1/local-worker/health")
        response.raise_for_status()
        return response.json()

    def claim(
        self,
        queue: Literal["transcription", "live_chunk", "ollama_inference"],
        worker_id: str,
        lease_seconds: int,
        capabilities: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        response = self._http.post(
            "/api/v1/local-worker/claim",
            params={"queue": queue},
            json={
                "worker_id": worker_id,
                "lease_seconds": lease_seconds,
                "capabilities": capabilities or {},
            },
        )
        response.raise_for_status()
        job = response.json().get("job")
        return job if isinstance(job, dict) else None

    def heartbeat(
        self,
        *,
        job_type: Literal["transcription", "live_chunk", "ollama_inference"],
        worker_id: str,
        lease_seconds: int,
        job_id: str | None = None,
        session_id: str | None = None,
        chunk_index: int | None = None,
    ) -> None:
        response = self._http.post(
            "/api/v1/local-worker/heartbeat",
            json={
                "job_type": job_type,
                "worker_id": worker_id,
                "lease_seconds": lease_seconds,
                "job_id": job_id,
                "session_id": session_id,
                "chunk_index": chunk_index,
            },
        )
        self._raise_worker_error(response)

    def complete(
        self,
        *,
        job_type: Literal["transcription", "live_chunk", "ollama_inference"],
        worker_id: str,
        result: dict[str, Any],
        provider_id: str = "faster-whisper-local",
        job_id: str | None = None,
        session_id: str | None = None,
        chunk_index: int | None = None,
    ) -> None:
        response = self._http.post(
            "/api/v1/local-worker/complete",
            json={
                "job_type": job_type,
                "worker_id": worker_id,
                "job_id": job_id,
                "session_id": session_id,
                "chunk_index": chunk_index,
                "provider_id": provider_id,
                "result": result,
            },
        )
        self._raise_worker_error(response)

    def fail(
        self,
        *,
        job_type: Literal["transcription", "live_chunk", "ollama_inference"],
        worker_id: str,
        error_code: str,
        retryable: bool,
        retry_delay_seconds: int,
        job_id: str | None = None,
        session_id: str | None = None,
        chunk_index: int | None = None,
    ) -> None:
        response = self._http.post(
            "/api/v1/local-worker/fail",
            json={
                "job_type": job_type,
                "worker_id": worker_id,
                "job_id": job_id,
                "session_id": session_id,
                "chunk_index": chunk_index,
                "error_code": error_code,
                "retryable": retryable,
                "retry_delay_seconds": retry_delay_seconds,
            },
        )
        self._raise_worker_error(response)

    def set_status(self, worker_id: str, state: Literal["online", "offline"]) -> None:
        response = self._http.post(
            "/api/v1/local-worker/status",
            json={"worker_id": worker_id, "state": state},
        )
        response.raise_for_status()

    @staticmethod
    def _raise_worker_error(response: httpx.Response) -> None:
        if response.status_code == 409:
            raise JobLeaseLost("The API reports that this worker no longer owns the job lease.")
        response.raise_for_status()

    def close(self) -> None:
        self._http.close()
