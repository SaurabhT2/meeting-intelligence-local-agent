"""OpenAI-compatible /chat/completions client (Ollama, LM Studio, llama.cpp server)."""

from __future__ import annotations

import logging

import httpx

from notes.errors import LLMUnavailable

logger = logging.getLogger(__name__)


class ChatCompletionsClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 240.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._client = client or httpx.Client(timeout=timeout_seconds)
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"

    def complete_json(
        self, *, model: str, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> str:
        payload = {
            "model": model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            response = self._client.post(self._url, headers=self._headers, json=payload)
            if response.is_error:
                logger.warning("LLM %s -> %s: %s", self._url, response.status_code, response.text[:500])
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMUnavailable(f"LLM request failed: {exc.__class__.__name__}") from exc
