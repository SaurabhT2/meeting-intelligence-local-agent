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
    model_config = SettingsConfigDict(case_sensitive=False, extra="ignore", env_ignore_empty=True)

    log_level: str = "INFO"
    log_dir: Path = Field(default_factory=default_log_dir, validation_alias="MEETING_WORKSPACE_LOG_DIR")

    # The Local Agent has no Supabase credentials. The API brokers all queue and storage access.
    api_base_url: str | None = None
    local_agent_token: SecretStr | None = None

    worker_poll_interval_seconds: int = Field(default=2, ge=1)
    worker_lease_seconds: int = Field(default=300, ge=30, le=900)
    worker_heartbeat_seconds: int = Field(default=60, ge=1, le=899)
    worker_retry_delay_seconds: int = Field(default=30, ge=0)
    worker_status_heartbeat_seconds: int = Field(default=15, ge=5, le=60)
    # Disabled by default until the target workstation has a measured safe headroom value.
    gpu_min_free_mib: int = Field(default=0, ge=0)
    gpu_index: int = Field(default=0, ge=0)

    whisper_provider: Literal["faster-whisper", "whisper.cpp"] = "faster-whisper"
    whisper_model_size: str = "medium"
    whisper_cpp_binary: str = "whisper-cli"
    whisper_cpp_model_path: Path | None = None
    whisper_cpp_threads: int = Field(default=4, ge=1, le=64)
    whisper_cpp_timeout_seconds: int = Field(default=1800, ge=1, le=7200)
    whisper_device: Literal["cuda", "cpu"] = "cuda"
    whisper_compute_type: str = "int8_float16"
    whisper_default_language: str | None = None

    meeting_notes_base_url: str = "http://127.0.0.1:11434/v1"
    meeting_notes_model: str = "qwen2.5:7b"
    meeting_embedding_model: str = "nomic-embed-text"
    meeting_notes_api_key: SecretStr | None = None
    meeting_notes_timeout_seconds: int = Field(default=600, ge=30, le=3600)

    live_transcription_enabled: bool = False
    diarization_enabled: bool = False
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    diarization_hf_token: SecretStr | None = None
    diarization_device: Literal["auto", "cuda", "cpu"] = "auto"
    diarization_min_speakers: int | None = Field(default=None, ge=1)
    diarization_max_speakers: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.worker_heartbeat_seconds >= self.worker_lease_seconds:
            raise ValueError("WORKER_HEARTBEAT_SECONDS must be smaller than WORKER_LEASE_SECONDS.")
        if self.diarization_enabled and not secret_value(self.diarization_hf_token):
            raise ValueError("DIARIZATION_HF_TOKEN is required when DIARIZATION_ENABLED is true.")
        if self.whisper_provider == "whisper.cpp" and self.whisper_cpp_model_path is None:
            raise ValueError("WHISPER_CPP_MODEL_PATH is required when WHISPER_PROVIDER=whisper.cpp.")
        if self.whisper_provider == "whisper.cpp" and self.live_transcription_enabled:
            raise ValueError("Live transcription currently requires WHISPER_PROVIDER=faster-whisper.")
        if self.whisper_provider == "whisper.cpp" and self.gpu_min_free_mib > 0:
            raise ValueError("GPU_MIN_FREE_MIB is not applicable to the whisper.cpp provider.")
        return self

    def require_api(self) -> tuple[str, str]:
        url, token = self.api_base_url, secret_value(self.local_agent_token)
        if not url or not token:
            raise ConfigurationError("API_BASE_URL and LOCAL_AGENT_TOKEN are required.")
        if not url.startswith("https://"):
            raise ConfigurationError("API_BASE_URL must use HTTPS.")
        return url.rstrip("/"), token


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
