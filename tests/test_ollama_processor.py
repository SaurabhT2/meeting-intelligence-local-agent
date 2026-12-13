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


def test_local_inference_queue_advertises_capabilities_and_uses_api_job_type():
    from integrations.api.client import LocalAgentAPIClient
    from integrations.api.queues import APILocalInferenceQueue

    calls = []

    def handler(request):
        body = json.loads(request.content) if request.content else {}
        calls.append((request.url.path, body))
        if request.url.path.endswith("/claim"):
            return httpx.Response(
                200,
                json={
                    "job": {
                        "job_id": "j1",
                        "provider": "ollama",
                        "operation": "chat_completions",
                        "request": {"model": "qwen2.5:7b", "messages": []},
                        "attempt_count": 1,
                        "max_attempts": 3,
                    }
                },
            )
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(
        base_url="https://api.example.com", transport=httpx.MockTransport(handler)
    )
    api = LocalAgentAPIClient("https://api.example.com", "t" * 48, client=client)
    capabilities = {
        "operations": ["chat_completions", "embeddings"],
        "models": ["nomic-embed-text", "qwen2.5:7b"],
    }
    queue = APILocalInferenceQueue(api, capabilities=capabilities)
    claimed = queue.claim_next("agent-1", 300)
    assert claimed is not None and claimed.job_id == "j1"
    assert calls[0][1]["capabilities"] == capabilities

    queue.renew_lease(claimed, "agent-1", 300)
    queue.complete(claimed, "agent-1", {"response": {"ok": True}})
    queue.fail(claimed, "agent-1", "OLLAMA_UNAVAILABLE", True, 30)
    assert [call[1]["job_type"] for call in calls[1:]] == [
        "ollama_inference", "ollama_inference", "ollama_inference"
    ]
