"""Generic Ollama inference executor. It receives API-authored requests and returns raw results."""
from __future__ import annotations

from typing import Any

import httpx

from models.errors import ProcessingError
from models.inference import ClaimedLocalInferenceJob


class OllamaInferenceProcessor:
    def __init__(self, base_url: str, *, api_key: str | None = None,
                 timeout_seconds: int = 600, client: httpx.Client | None = None) -> None:
        if not base_url:
            raise ValueError("Ollama base URL is required.")
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout_seconds, headers=headers)

    def process(self, job: ClaimedLocalInferenceJob) -> dict[str, Any]:
        if job.provider != "ollama":
            raise ProcessingError("UNSUPPORTED_INFERENCE_PROVIDER", retryable=False)
        request = dict(job.request)
        endpoint = request.pop("api_endpoint", None)
        paths = {"chat_completions": "/chat/completions", "embeddings": endpoint or "/embeddings"}
        path = paths.get(job.operation)
        if path is None:
            raise ProcessingError("UNSUPPORTED_INFERENCE_OPERATION", retryable=False)
        if endpoint not in (None, "/api/embed"):
            raise ProcessingError("UNSUPPORTED_INFERENCE_ENDPOINT", retryable=False)
        if not isinstance(request.get("model"), str) or not request["model"].strip():
            raise ProcessingError("INFERENCE_MODEL_REQUIRED", retryable=False)
        try:
            base_url = self.base_url
            if path == "/api/embed" and base_url.endswith("/v1"):
                base_url = base_url[:-3]
            response = self._client.post(f"{base_url}{path}", json=request)
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Ollama returned a non-object response.")
            return {"provider": "ollama", "operation": job.operation,
                    "model": body.get("model") or request["model"], "response": body}
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise ProcessingError("OLLAMA_UNAVAILABLE", retryable=True) from exc
        except httpx.HTTPStatusError as exc:
            retryable = exc.response.status_code in (408, 425, 429) or exc.response.status_code >= 500
            raise ProcessingError("OLLAMA_REQUEST_FAILED", retryable=retryable) from exc
        except (ValueError, TypeError) as exc:
            raise ProcessingError("OLLAMA_INVALID_RESPONSE", retryable=True) from exc
