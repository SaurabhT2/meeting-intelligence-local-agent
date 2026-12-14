import httpx
import pytest

import worker.preflight as preflight
from worker.config import Settings


class FakeAPI:
    def __init__(self, *args, **kwargs):
        self.closed = False

    def health(self):
        return {"status": "ready", "transcription_enabled": True}

    def close(self):
        self.closed = True


def test_whisper_cpp_preflight_skips_cuda_and_checks_local_runtime(monkeypatch, tmp_path):
    model = tmp_path / "ggml-medium.bin"
    model.write_bytes(b"model")
    binary = tmp_path / "whisper-cli.exe"
    binary.write_bytes(b"binary")
    monkeypatch.setattr(preflight, "LocalAgentAPIClient", FakeAPI)
    monkeypatch.setattr(preflight, "check_ollama", lambda _: ["Ollama: OK"])
    monkeypatch.setattr(
        preflight,
        "check_cuda_runtime",
        lambda *_: (_ for _ in ()).throw(AssertionError("CUDA must not be checked for whisper.cpp")),
    )
    monkeypatch.setattr(preflight.shutil, "which", lambda _: None)

    settings = Settings(
        api_base_url="https://api.example.com",
        local_agent_token="t" * 48,
        whisper_provider="whisper.cpp",
        whisper_cpp_model_path=model,
        whisper_cpp_binary=str(binary),
        # A stale CUDA setting must not force GPU checks for the CPU-only provider.
        whisper_device="cuda",
    )

    lines = preflight.run_preflight(settings)

    assert "whisper.cpp runtime: OK (local binary and GGML model found)" in lines
    assert "CUDA: skipped (whisper.cpp uses its configured local binary)" in lines
    assert "Ollama: OK" in lines
    assert any("API task broker: OK" in line for line in lines)


@pytest.mark.parametrize("missing", ["model", "binary"])
def test_whisper_cpp_preflight_fails_before_worker_start_for_missing_local_assets(
    monkeypatch, tmp_path, missing
):
    model = tmp_path / "ggml-medium.bin"
    binary = tmp_path / "whisper-cli.exe"
    model.write_bytes(b"model")
    binary.write_bytes(b"binary")
    monkeypatch.setattr(preflight, "LocalAgentAPIClient", FakeAPI)
    monkeypatch.setattr(preflight.shutil, "which", lambda _: None)

    settings = Settings(
        api_base_url="https://api.example.com",
        local_agent_token="t" * 48,
        whisper_provider="whisper.cpp",
        whisper_cpp_model_path=(tmp_path / "missing.bin") if missing == "model" else model,
        whisper_cpp_binary=(str(tmp_path / "missing.exe")) if missing == "binary" else str(binary),
    )

    with pytest.raises(RuntimeError, match="WHISPER_CPP_MODEL_PATH|WHISPER_CPP_BINARY"):
        preflight.run_preflight(settings)


def test_ollama_preflight_checks_chat_and_embedding_models():
    settings = Settings(
        meeting_notes_base_url="http://ollama.local:11434/v1",
        meeting_notes_model="qwen2.5:7b",
        meeting_embedding_model="nomic-embed-text",
    )
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5:7b"}, {"name": "nomic-embed-text:latest"}]},
            )
        )
    )

    lines = preflight.check_ollama(settings, client=client)

    assert lines == ["Ollama: OK (chat model=qwen2.5:7b; embedding model=nomic-embed-text)"]


def test_ollama_preflight_fails_when_required_model_is_missing():
    settings = Settings(
        meeting_notes_base_url="http://ollama.local:11434/v1",
        meeting_notes_model="qwen2.5:7b",
        meeting_embedding_model="nomic-embed-text",
    )
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"models": [{"name": "qwen2.5:7b"}]})
        )
    )

    with pytest.raises(RuntimeError, match="nomic-embed-text"):
        preflight.check_ollama(settings, client=client)


def test_ollama_preflight_reports_unreachable_service():
    settings = Settings(meeting_notes_base_url="http://ollama.local:11434/v1")
    def raise_connection_error(_request):
        raise httpx.ConnectError("connection refused")

    client = httpx.Client(transport=httpx.MockTransport(raise_connection_error))

    with pytest.raises(RuntimeError, match="Ollama is not reachable"):
        preflight.check_ollama(settings, client=client)
