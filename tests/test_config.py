import pytest
from pydantic import ValidationError

from worker.config import ConfigurationError, Settings, load_private_environment


def make(monkeypatch, **env):
    for key in list(__import__("os").environ):
        if key.startswith(("SUPABASE", "WORKER_", "WHISPER_", "DIARIZATION_", "MEETING_")):
            monkeypatch.delenv(key)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return Settings()


def test_defaults_and_secret_not_in_repr(monkeypatch):
    s = make(monkeypatch, SUPABASE_URL="https://x.supabase.co", SUPABASE_SERVICE_ROLE_KEY="topsecret")
    assert s.require_supabase() == ("https://x.supabase.co", "topsecret")
    assert "topsecret" not in repr(s)
    assert not s.notes_enabled


def test_empty_values_count_as_unset(monkeypatch):
    s = make(monkeypatch, MEETING_NOTES_BASE_URL="", DIARIZATION_MIN_SPEAKERS="", MEETING_NOTES_API_KEY="")
    assert s.meeting_notes_base_url is None and s.diarization_min_speakers is None


def test_missing_supabase_raises(monkeypatch):
    with pytest.raises(ConfigurationError):
        make(monkeypatch).require_supabase()


def test_heartbeat_must_be_below_lease(monkeypatch):
    with pytest.raises(ValidationError):
        make(monkeypatch, WORKER_LEASE_SECONDS="60", WORKER_HEARTBEAT_SECONDS="60")


def test_diarization_requires_token(monkeypatch):
    with pytest.raises(ValidationError):
        make(monkeypatch, DIARIZATION_ENABLED="true")


def test_env_file_overrides_os_env(monkeypatch, tmp_path):
    f = tmp_path / "worker.env"
    f.write_text("WHISPER_MODEL_SIZE=small\n")
    monkeypatch.setenv("MEETING_WORKSPACE_ENV_FILE", str(f))
    monkeypatch.setenv("WHISPER_MODEL_SIZE", "tiny")
    load_private_environment()
    assert Settings().whisper_model_size == "small"


def test_env_file_errors(monkeypatch, tmp_path):
    monkeypatch.delenv("MEETING_WORKSPACE_ENV_FILE", raising=False)
    with pytest.raises(ConfigurationError):
        load_private_environment()
    monkeypatch.setenv("MEETING_WORKSPACE_ENV_FILE", str(tmp_path / "missing.env"))
    with pytest.raises(ConfigurationError):
        load_private_environment()


def test_every_key_written_by_launcher_is_a_known_setting():
    import re
    from pathlib import Path

    script = (Path(__file__).resolve().parents[1] / "Start-MeetingWorkspace.ps1").read_text(encoding="utf-8")
    keys = set(re.findall(r'^\s*"([A-Z][A-Z0-9_]+)=', script, flags=re.MULTILINE))
    assert "WHISPER_MODEL_SIZE" in keys
    fields = {name.upper() for name in Settings.model_fields}
    assert keys <= fields, f"launcher writes unknown settings: {sorted(keys - fields)}"
