"""API-backed worker composition: the Local Agent performs inference, not persistence."""
from __future__ import annotations

from worker.bootstrap import build_agent
from worker.config import Settings


def test_build_agent_only_wires_local_compute_queues(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("LOCAL_AGENT_TOKEN", "t" * 48)
    monkeypatch.setenv("LIVE_TRANSCRIPTION_ENABLED", "true")
    agent = build_agent(Settings())
    assert [worker.name for worker in agent._workers] == ["live-transcription", "transcription", "meeting-intelligence"]
    assert all(worker._queue.__class__.__module__.startswith("integrations.api") for worker in agent._workers)


def test_build_agent_disables_live_queue_by_default(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("LOCAL_AGENT_TOKEN", "t" * 48)
    monkeypatch.delenv("LIVE_TRANSCRIPTION_ENABLED", raising=False)
    agent = build_agent(Settings())
    assert [worker.name for worker in agent._workers] == ["transcription", "meeting-intelligence"]



def test_transcription_processor_selects_whisper_cpp_from_settings(tmp_path):
    from worker.bootstrap import _transcription_processor
    from worker.transcription_processor import WhisperCppProcessor

    model = tmp_path / "ggml-medium.bin"
    processor = _transcription_processor(
        Settings(
            whisper_provider="whisper.cpp",
            whisper_cpp_model_path=model,
            whisper_device="cpu",
        ),
        storage=object(),
    )

    assert isinstance(processor, WhisperCppProcessor)
