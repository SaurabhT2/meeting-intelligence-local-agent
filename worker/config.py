"""Worker configuration, read from the private env file written by Start-MeetingWorkspace.ps1."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Self

from dotenv import load_dotenv
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE_VARIABLE = "MEETING_WORKSPACE_ENV_FILE"


class ConfigurationError(RuntimeError):
    """The worker is missing required configuration."""


def default_log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) / "MeetingWorkspace" if base else Path.home() / ".meeting-workspace"
    return root / "logs"


def secret_value(secret: SecretStr | None) -> str | None:
    return secret.get_secret_value() if secret else None


class Settings(BaseSettings):
    # Empty values (e.g. `KEY=`) count as unset, so optional settings can be left blank.
    model_config = SettingsConfigDict(case_sensitive=False, extra="ignore", env_ignore_empty=True)

    log_level: str = "INFO"
    log_dir: Path = Field(default_factory=default_log_dir, validation_alias="MEETING_WORKSPACE_LOG_DIR")

    supabase_url: str | None = None
    supabase_service_role_key: SecretStr | None = None
    audio_storage_bucket: str = "meeting-audio"

    worker_poll_interval_seconds: int = Field(default=2, ge=1)
    worker_lease_seconds: int = Field(default=300, ge=1)
    worker_heartbeat_seconds: int = Field(default=60, ge=1)
    worker_retry_delay_seconds: int = Field(default=30, ge=0)

    whisper_model_size: str = "medium"
    whisper_device: Literal["cuda", "cpu"] = "cuda"
    whisper_compute_type: str = "int8_float16"
    whisper_default_language: str | None = None

    live_transcription_enabled: bool = False
    diarization_enabled: bool = False
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    diarization_hf_token: SecretStr | None = None
    diarization_device: Literal["auto", "cuda", "cpu"] = "auto"
    diarization_min_speakers: int | None = Field(default=None, ge=1)
    diarization_max_speakers: int | None = Field(default=None, ge=1)

    # Meeting notes are disabled unless an OpenAI-compatible base URL is configured.
    meeting_notes_base_url: str | None = None
    meeting_notes_model: str = "qwen2.5:7b"
    meeting_notes_api_key: SecretStr | None = None
    meeting_notes_timeout_seconds: int = Field(default=240, ge=1)
    meeting_notes_chunk_chars: int = Field(default=16000, ge=1000)
    meeting_notes_max_chunks: int = Field(default=40, ge=1)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.worker_heartbeat_seconds >= self.worker_lease_seconds:
            raise ValueError("WORKER_HEARTBEAT_SECONDS must be smaller than WORKER_LEASE_SECONDS.")
        if self.diarization_enabled and not secret_value(self.diarization_hf_token):
            raise ValueError("DIARIZATION_HF_TOKEN is required when DIARIZATION_ENABLED is true.")
        return self

    @property
    def notes_enabled(self) -> bool:
        return bool(self.meeting_notes_base_url)

    def require_supabase(self) -> tuple[str, str]:
        """(url, service_role_key), or ConfigurationError if either is missing."""
        url, key = self.supabase_url, secret_value(self.supabase_service_role_key)
        if not url or not key:
            raise ConfigurationError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required.")
        return url, key


def load_private_environment() -> Path:
    """Load the env file named by MEETING_WORKSPACE_ENV_FILE; its values win over the OS environment."""
    raw = os.environ.get(ENV_FILE_VARIABLE)
    if not raw:
        raise ConfigurationError(f"{ENV_FILE_VARIABLE} is not set; start via Start-MeetingWorkspace.ps1.")
    path = Path(raw)
    if not path.is_file():
        raise ConfigurationError(f"Environment file does not exist: {path}")
    load_dotenv(path, override=True)
    return path
