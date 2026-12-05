"""Pre-start checks: configuration, CUDA runtime, Supabase reachability, private audio bucket."""

from __future__ import annotations  # noqa: I001

import importlib.util

import httpx
from pydantic import ValidationError

from integrations.supabase.client import SupabaseClient
from integrations.supabase.storage import SupabaseStorage
from transcription.environment_check import check_cuda_runtime
from worker.config import ConfigurationError, Settings, load_private_environment, secret_value


# The 3.1 pipeline downloads this gated model too, so the account must accept its conditions.
_COMPANION_MODELS = {"pyannote/speaker-diarization-3.1": ("pyannote/segmentation-3.0",)}


def _probe(http: httpx.Client, repo: str, token: str) -> int:
    url = f"https://huggingface.co/{repo}/resolve/main/config.yaml"
    try:
        return http.head(url, headers={"Authorization": f"Bearer {token}"}).status_code
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Could not reach Hugging Face to verify diarization access: {exc}") from exc


def check_diarization(settings: Settings, *, client: httpx.Client | None = None) -> list[str]:
    """Fail at startup, with an actionable message, instead of on every job later.

    Checks that pyannote.audio is installed and that the Hugging Face token can read the
    gated model(s) (the account must have accepted their conditions).
    """
    try:
        installed = importlib.util.find_spec("pyannote.audio") is not None
    except ModuleNotFoundError:
        installed = False
    if not installed:
        raise RuntimeError(
            "Diarization is enabled but pyannote.audio is not installed. "
            "Run Start-MeetingWorkspace.ps1 -EnableDiarization to install it."
        )

    model = settings.diarization_model
    token = secret_value(settings.diarization_hf_token) or ""
    owns_client = client is None
    http = client or httpx.Client(timeout=20.0, follow_redirects=False)
    try:
        status = _probe(http, model, token)
        if status in (200, 302, 307):
            pass
        elif status == 401:
            raise RuntimeError("DIARIZATION_HF_TOKEN was rejected by Hugging Face (invalid, expired or mistyped).")
        elif status == 403:
            raise RuntimeError(
                f"Hugging Face denied access to '{model}'. Sign in as the token's owner and accept the "
                f"model conditions at https://huggingface.co/{model}, then start the agent again."
            )
        elif status == 404:
            raise RuntimeError(f"Diarization model '{model}' was not found on Hugging Face.")
        else:
            raise RuntimeError(f"Unexpected HTTP {status} while verifying diarization access.")

        for companion in _COMPANION_MODELS.get(model, ()):
            # Only a refusal is conclusive here; anything else is not worth blocking startup for.
            if _probe(http, companion, token) in (401, 403):
                raise RuntimeError(
                    f"'{model}' also needs '{companion}'. Accept its conditions at "
                    f"https://huggingface.co/{companion} with the same Hugging Face account."
                )
    finally:
        if owns_client:
            http.close()
    return [f"Diarization model '{model}': OK (Hugging Face access verified)"]


def check_live_transcription(db: SupabaseClient) -> str:
    """Verify the hardened live-transcription schema is present before polling the queue."""
    missing = (
        "Live transcription is enabled but its database objects are missing. "
        "Apply the canonical migration 20261127143152_hardened_live_transcription.sql from "
        "meeting-intelligence-api to this target environment after reviewing it. "
        "sql/001_live_transcription.sql in this repository is a reference copy, not a production migration."
    )
    try:
        db.rest("GET", "live_chunks", params={"select": "session_id", "limit": "1"})
        # Harmless probe: matches nothing, but proves the worker functions exist.
        db.rpc(
            "renew_live_chunk_lease",
            {"p_session_id": "00000000-0000-0000-0000-000000000000", "p_chunk_index": 0,
             "p_worker_id": "preflight", "p_lease_seconds": 1},
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (400, 404):
            raise RuntimeError(missing) from exc
        raise
    return "Live transcription: OK (tables and functions present)"


def run_preflight(settings: Settings) -> list[str]:
    """Run all checks; returns human-readable result lines, raises on the first failure."""
    url, key = settings.require_supabase()
    lines = [
        f"Configuration: OK ({settings.whisper_device}/{settings.whisper_compute_type}, "
        f"model {settings.whisper_model_size})"
    ]

    if settings.whisper_device == "cuda":
        runtime = check_cuda_runtime(settings.whisper_compute_type)
        types = ", ".join(runtime.supported_compute_types)
        lines.append(f"CUDA: OK ({runtime.device_count} device(s); types: {types})")
    else:
        lines.append("CUDA: skipped (device is cpu)")

    if settings.diarization_enabled:
        lines.extend(check_diarization(settings))
    else:
        lines.append("Diarization: disabled")

    db = SupabaseClient(url, key, timeout=20.0)
    try:
        db.rest("GET", "transcription_jobs", params={"select": "id", "limit": "1"})
        lines.append("Supabase queue table: OK")
        if settings.live_transcription_enabled:
            lines.append(check_live_transcription(db))
        else:
            lines.append("Live transcription: disabled")
        if not SupabaseStorage(db, settings.audio_storage_bucket).is_private():
            raise RuntimeError(f"Storage bucket '{settings.audio_storage_bucket}' must be private.")
        lines.append(f"Storage bucket '{settings.audio_storage_bucket}': OK (private)")
    finally:
        db.close()
    return lines


def main() -> None:
    try:
        load_private_environment()
        settings = Settings()
        for line in run_preflight(settings):
            print(line)
    except (ConfigurationError, ValidationError, RuntimeError) as exc:
        raise SystemExit(f"Preflight FAILED: {exc}") from exc
    print("Preflight passed.")


if __name__ == "__main__":
    main()
