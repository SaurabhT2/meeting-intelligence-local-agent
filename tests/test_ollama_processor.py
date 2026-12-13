import json

import httpx
import pytest

from models.errors import ProcessingError
from models.inference import ClaimedLocalInferenceJob
from worker.ollama_processor import OllamaInferenceProcessor


def job(operation="chat_completions", request=None):
    return ClaimedLocalInferenceJob("j1", "ollama", operation,
        request or {"model": "qwen2.5:7b", "messages": [{"role": "user", "content": "hello"}]},
        1, 3)


def test_processor_executes_api_authored_chat_request_without_rewriting_it():
    calls = []
    response_body = {"model": "qwen2.5:7b", "choices": [{"message": {"content": "{\"ok\":true}"}}]}
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=response_body)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = OllamaInferenceProcessor("http://ollama/v1", client=client).process(job())
    assert calls[0].url.path == "/v1/chat/completions"
    assert json.loads(calls[0].content) == job().request
    assert result == {"provider": "ollama", "operation": "chat_completions",
                      "model": "qwen2.5:7b", "response": response_body}


def test_processor_supports_embeddings_operation():
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"model": "nomic-embed-text", "embeddings": [[0.1, 0.2]]})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = OllamaInferenceProcessor("http://ollama/v1", client=client).process(
        job("embeddings", {"model": "nomic-embed-text", "input": ["hello"], "api_endpoint": "/api/embed"}))
    assert calls[0].url.path == "/api/embed"
    assert result["response"]["embeddings"] == [[0.1, 0.2]]


def test_processor_rejects_unknown_operation_before_network_call():
    client = httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("network call")))
    with pytest.raises(ProcessingError, match="UNSUPPORTED_INFERENCE_OPERATION"):
        OllamaInferenceProcessor("http://ollama/v1", client=client).process(
            job("generate", {"model": "qwen2.5:7b"}))


def test_processor_marks_server_errors_retryable():
    client = httpx.Client(transport=httpx.MockTransport(
        lambda _: httpx.Response(503, json={"error": "busy"})))
    with pytest.raises(ProcessingError) as error:
        OllamaInferenceProcessor("http://ollama/v1", client=client).process(job())
    assert error.value.code == "OLLAMA_REQUEST_FAILED" and error.value.retryable
