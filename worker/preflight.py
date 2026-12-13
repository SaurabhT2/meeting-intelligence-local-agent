"""Pre-start checks: API broker reachability, local Ollama, CUDA and optional diarization access."""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import httpx
from pydantic import ValidationError

from integrations.api.client import LocalAgentAPIClient
from transcription.environment_check import check_cuda_runtime
from worker.config import ConfigurationError, Settings, load_private_environment, secret_value

_COMPANION_MODELS = {"pyannote/speaker-diarization-3.1": ("pyannote/segmentation-3.0",)}


def _probe(http: httpx.Client, repo: str, token: str) -> int:
    url = f"https://huggingface.co/{repo}/resolve/main/config.yaml"
    try:
        return http.head(url, headers={"Authorization": f"Bearer {token}"}).status_code
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Could not reach Hugging Face to verify diarization access: {exc}") from exc


def check_diarization(settings: Settings, *, client: httpx.Client | None = None) -> list[str]:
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
            if _probe(http, companion, token) in (401, 403):
                raise RuntimeError(
                    f"'{model}' also needs '{companion}'. Accept its conditions at "
                    f"https://huggingface.co/{companion} with the same Hugging Face account."
                )
    finally:
        if owns_client:
            http.close()
    return [f"Diarization model '{model}': OK (Hugging Face access verified)"]


def _model_installed(installed: set[str], required: str) -> bool:
    return any(name == required or name.startswith(required + ":") for name in installed)


def check_ollama(settings: Settings, *, client: httpx.Client | None = None) -> list[str]:
    """Verify the local Ollama service and both models used by the API-authored workflow."""
    base_url = settings.meeting_notes_base_url.removesuffix("/v1").rstrip("/")
    owns_client = client is None
    http = client or httpx.Client(timeout=8.0)
    try:
        try:
            response = http.get(f"{base_url}/api/tags")
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"Local Ollama returned HTTP {exc.response.status_code} at {base_url}.") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Local Ollama is not reachable at {base_url}. Start the Ollama Windows app and retry."
            ) from exc
        except ValueError as exc:
            raise RuntimeError("Local Ollama returned an invalid model-list response.") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            raise RuntimeError("Local Ollama returned an invalid model-list response.")
        installed = {
            str(item.get("name", ""))
            for item in payload["models"]
            if isinstance(item, dict) and item.get("name")
        }
        required = (settings.meeting_notes_model, settings.meeting_embedding_model)
        missing = [model for model in required if not _model_installed(installed, model)]
        if missing:
            raise RuntimeError(
                "Local Ollama is reachable but required model(s) are missing: "
                + ", ".join(missing)
                + ". Install them with 'ollama pull <model>' and retry."
            )
    finally:
        if owns_client:
            http.close()
    return [
        f"Ollama: OK (chat model={settings.meeting_notes_model}; embedding model={settings.meeting_embedding_model})"
    ]


def run_preflight(settings: Settings) -> list[str]:
    """Run all checks; returns human-readable result lines, raises on the first failure."""
    api_url, token = settings.require_api()
    if settings.whisper_provider == "whisper.cpp":
        config_line = (
            f"Configuration: OK (provider=whisper.cpp, model={settings.whisper_cpp_model_path}, "
            f"threads={settings.whisper_cpp_threads})"
        )
    else:
        config_line = (
            f"Configuration: OK ({settings.whisper_device}/{settings.whisper_compute_type}, "
            f"model {settings.whisper_model_size})"
        )
    lines = [config_line]

    if settings.whisper_provider == "whisper.cpp":
        model_path = settings.whisper_cpp_model_path
        if model_path is None or not model_path.expanduser().is_file():
            raise RuntimeError("WHISPER_CPP_MODEL_PATH must point to an installed local GGML model file.")
        binary = settings.whisper_cpp_binary
        if shutil.which(binary) is None and not Path(binary).expanduser().is_file():
            raise RuntimeError("WHISPER_CPP_BINARY was not found on PATH or as a local executable.")
        lines.append("whisper.cpp runtime: OK (local binary and GGML model found)")
        lines.append("CUDA: skipped (whisper.cpp uses its configured local binary)")
    elif settings.whisper_device == "cuda":
        runtime = check_cuda_runtime(settings.whisper_compute_type)
        types = ", ".join(runtime.supported_compute_types)
        lines.append(f"CUDA: OK ({runtime.device_count} device(s); types: {types})")
    else:
        lines.append("CUDA: skipped (device is cpu)")

    if settings.diarization_enabled:
        lines.extend(check_diarization(settings))
    else:
        lines.append("Diarization: disabled")

    lines.extend(check_ollama(settings))

    api = LocalAgentAPIClient(api_url, token, timeout_seconds=20.0)
    try:
        response = api.health()
        if response.get("status") != "ready":
            raise RuntimeError("The API Local Agent broker did not report ready.")
        if not response.get("transcription_enabled"):
            raise RuntimeError(
                "FEATURE_SHARED_GPU_TRANSCRIPTION_ENABLED must be true on the API before starting the agent."
            )
        lines.append("API task broker: OK (authenticated; batch transcription enabled)")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 503:
            raise RuntimeError(
                "The API Local Agent broker is not configured. Configure LOCAL_AGENT_TOKEN "
                "on the API before starting this Local Agent."
            ) from exc
        if exc.response.status_code == 401:
            raise RuntimeError("LOCAL_AGENT_TOKEN was rejected by the API.") from exc
        raise
    finally:
        api.close()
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
