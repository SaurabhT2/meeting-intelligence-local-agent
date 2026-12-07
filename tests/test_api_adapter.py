import json

import httpx
import pytest

from integrations.api.client import LocalAgentAPIClient
from integrations.api.queues import APILiveChunkQueue, APITranscriptionQueue
from integrations.api.storage import SignedURLStorage
from models.errors import JobLeaseLost
from models.jobs import TranscriptionResult
from models.live import LiveChunkResult


def make_client(handler):
    http = httpx.Client(
        base_url="https://api.example.com",
        transport=httpx.MockTransport(handler),
    )
    return LocalAgentAPIClient("https://api.example.com", "t" * 48, client=http)


def test_transcription_queue_claim_heartbeat_and_complete():
    calls = []

    def handler(request):
        body = json.loads(request.content) if request.content else None
        calls.append((request.url.path, dict(request.url.params), body))
        if request.url.path.endswith("/claim"):
            return httpx.Response(200, json={"job_type": "transcription", "job": {
                "job_id": "j1", "owner_id": "o1", "audio_object_path": "https://storage/signed",
                "requested_model": "medium", "language": "en", "attempt_count": 1, "max_attempts": 3,
                "initial_prompt": "Keep names",
            }})
        return httpx.Response(200, json={"ok": True})

    api = make_client(handler)
    queue = APITranscriptionQueue(api)
    job = queue.claim_next("worker-1", 300)
    assert job and job.job_id == "j1" and job.audio_object_path == "https://storage/signed"
    queue.renew_lease(job, "worker-1", 300)
    result = TranscriptionResult(
        "faster-whisper-local", "hello", "en", 0.9, 1.0,
        [{
            "start": 0, "end": 1, "text": "hello",
            "words": [{"word": "hello", "start": 0.1, "end": 0.8, "probability": 0.97}],
        }],
        "medium", "1", "4", "cuda", "int8_float16", "GPU", [], None, None,
    )
    queue.complete(job, "worker-1", result)
    assert calls[0][1]["queue"] == "transcription"
    assert calls[1][2]["job_type"] == "transcription"
    assert calls[2][2]["provider_id"] == "faster-whisper-local"
    assert calls[2][2]["result"]["text"] == "hello"
    assert calls[2][2]["result"]["segments"][0]["words"][0]["probability"] == 0.97


def test_live_queue_maps_claim_and_completion():
    calls = []

    def handler(request):
        calls.append((request.url.path, json.loads(request.content) if request.content else None))
        if request.url.path.endswith("/claim"):
            return httpx.Response(200, json={"job_type": "live_chunk", "job": {
                "session_id": "s1", "chunk_index": 2, "owner_id": "o1",
                "audio_object_path": "https://storage/live-signed", "start_seconds": 60,
                "duration_seconds": 30, "language": "en", "previous_text": "previous",
                "attempt_count": 1, "max_attempts": 3, "requested_model": "small",
            }})
        return httpx.Response(200, json={"ok": True})

    queue = APILiveChunkQueue(make_client(handler))
    job = queue.claim_next("worker-1", 300)
    assert job and job.job_id == "s1:2" and job.audio_object_path.endswith("live-signed")
    queue.complete(job, "worker-1", LiveChunkResult("next", [{"start": 60, "end": 61, "text": "next"}], "en", 0.9))
    assert calls[1][1]["session_id"] == "s1"
    assert calls[1][1]["chunk_index"] == 2
    assert calls[1][1]["result"]["segments"][0]["text"] == "next"


def test_lease_conflict_becomes_job_lease_lost():
    def handler(request):
        return httpx.Response(409, json={"detail": {"code": "WORKER_LEASE_LOST"}})

    api = make_client(handler)
    with pytest.raises(JobLeaseLost):
        api.heartbeat(job_type="transcription", worker_id="w", lease_seconds=300, job_id="j1")


def test_signed_url_storage_downloads_without_supabase_credentials(monkeypatch, tmp_path):
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def raise_for_status(self):
            return None

        def iter_bytes(self):
            yield b"audio"

    def stream(method, url, **kwargs):
        seen.update(method=method, url=url)
        return Response()

    monkeypatch.setattr(httpx, "stream", stream)
    destination = tmp_path / "clip.wav"
    SignedURLStorage().download("https://storage.example/signed?token=secret", destination)
    assert destination.read_bytes() == b"audio"
    assert seen["url"].startswith("https://storage.example/")
