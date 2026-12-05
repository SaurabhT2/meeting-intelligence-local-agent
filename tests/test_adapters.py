import json

import httpx
import pytest

from integrations.llm.chat_client import ChatCompletionsClient
from integrations.supabase.client import SupabaseClient
from integrations.supabase.meeting_notes_jobs import SupabaseNotesQueue
from integrations.supabase.meetings import SupabaseMeetingRepository
from integrations.supabase.storage import SupabaseStorage
from integrations.supabase.transcription_jobs import SupabaseTranscriptionQueue
from models.errors import JobLeaseLost
from models.jobs import ClaimedNotesJob, ClaimedTranscriptionJob, TranscriptionResult
from notes.errors import LLMUnavailable


def client(handler):
    http = httpx.Client(base_url="https://p.supabase.co", transport=httpx.MockTransport(handler))
    return SupabaseClient("https://p.supabase.co", "key", client=http), http


JOB = ClaimedTranscriptionJob("j1", "o1", "o/a.mp3", None, None, attempt_count=1, max_attempts=3)


def test_auth_headers_and_rpc_list_normalisation():
    seen = {}

    def handler(req):
        seen.update(req.headers)
        return httpx.Response(200, json={"id": "x"})  # single object, not list

    db, _ = client(handler)
    assert db.rpc("f", {}) == [{"id": "x"}]
    assert seen["apikey"] == "key" and seen["authorization"] == "Bearer key"


def test_claim_returns_none_when_queue_empty_and_ignores_unknown_columns():
    rows = [[], [{"id": "j1", "owner_id": "o", "attempt_count": 1, "max_attempts": 3,
                  "source": "some-new-enum", "audio_object_path": "p.mp3", "initial_prompt": "Keep product names."}]]
    db, _ = client(lambda req: httpx.Response(200, json=rows.pop(0)))
    queue = SupabaseTranscriptionQueue(db)
    assert queue.claim_next("w", 300) is None
    job = queue.claim_next("w", 300)
    assert job and job.job_id == "j1" and job.audio_object_path == "p.mp3"
    assert job.initial_prompt == "Keep product names."


def test_fail_retry_vs_terminal_and_lease_guard():
    bodies = []

    def handler(req):
        bodies.append((dict(req.url.params), json.loads(req.content)))
        return httpx.Response(200, json=[{"id": "j1"}])

    db, _ = client(handler)
    queue = SupabaseTranscriptionQueue(db)
    queue.fail(JOB, "w", "E", retryable=True, retry_delay_seconds=60)
    params, body = bodies[-1]
    assert body["status"] == "queued" and "available_at" in body and "completed_at" not in body
    assert params["locked_by"] == "eq.w" and params["status"] == "eq.processing"
    queue.fail(JOB, "w", "E", retryable=False, retry_delay_seconds=60)
    assert bodies[-1][1]["status"] == "failed" and "completed_at" in bodies[-1][1]
    exhausted = ClaimedTranscriptionJob("j1", "o1", None, None, None, attempt_count=3, max_attempts=3)
    queue.fail(exhausted, "w", "E", retryable=True, retry_delay_seconds=60)
    assert bodies[-1][1]["status"] == "failed"


def test_lease_loss_when_no_rows_updated():
    db, _ = client(lambda req: httpx.Response(200, json=[]))
    with pytest.raises(JobLeaseLost):
        SupabaseTranscriptionQueue(db).renew_lease(JOB, "w", 300)
    with pytest.raises(JobLeaseLost):
        SupabaseNotesQueue(db).renew_lease(ClaimedNotesJob("n", "o", "m", None, 1, 3), "w", 300)


def test_complete_payload_shape():
    sent = {}

    def handler(req):
        sent.update(json.loads(req.content))
        return httpx.Response(200, json=[{"id": "j1"}])

    db, _ = client(handler)
    result = TranscriptionResult("prov", "hi", "en", 0.9, 1.0, [{"start": 0, "end": 1, "text": "hi"}],
                                 "medium", "1", "4", "cuda", "int8", None, [], None, None)
    SupabaseTranscriptionQueue(db).complete(JOB, "w", result)
    assert sent["p_provider_id"] == "prov" and "provider_id" not in sent["p_result"]
    assert sent["p_segments"] == result.segments and sent["p_speakers"] == []


def test_meeting_repository_one_request_in_happy_path_and_not_found_distinction():
    calls = []
    state = {"transcripts": [{"content": "hello", "segments": None, "speakers": []}], "meetings": [{"id": "m"}]}

    def handler(req):
        calls.append(req.url.path)
        table = req.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, json=state[table])

    db, _ = client(handler)
    repo = SupabaseMeetingRepository(db)
    got = repo.get_transcript("o", "m")
    assert got.transcript == "hello" and got.segments == [] and len(calls) == 1

    state["transcripts"] = []
    calls.clear()
    assert repo.get_transcript("o", "m").transcript == ""  # meeting exists, no transcript
    assert len(calls) == 2

    state["meetings"] = []
    assert repo.get_transcript("o", "m") is None


def test_storage_download_and_error(tmp_path):
    def handler(req):
        if "missing" in req.url.path:
            return httpx.Response(404, json={"error": "nf"})
        return httpx.Response(200, content=b"audio-bytes")

    db, _ = client(handler)
    storage = SupabaseStorage(db, "bucket")
    dest = tmp_path / "a.mp3"
    storage.download("owner/file name.mp3", dest)
    assert dest.read_bytes() == b"audio-bytes"
    with pytest.raises(httpx.HTTPStatusError):
        storage.download("missing.mp3", tmp_path / "b.mp3")


def test_bucket_privacy():
    for public, expected in ((True, False), (False, True)):
        db, _ = client(lambda req, p=public: httpx.Response(200, json={"public": p}))
        assert SupabaseStorage(db, "b").is_private() is expected


def test_llm_client_success_and_failures():
    def ok(req):
        assert req.headers["authorization"] == "Bearer k"
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    c = ChatCompletionsClient("http://x/v1/", "k", client=httpx.Client(transport=httpx.MockTransport(ok)))
    assert c.complete_json(model="m", system_prompt="s", user_prompt="u") == "{}"
    for resp in (httpx.Response(500, text="no"), httpx.Response(200, json={"oops": 1})):
        bad = ChatCompletionsClient("http://x", client=httpx.Client(transport=httpx.MockTransport(lambda r, x=resp: x)))
        with pytest.raises(LLMUnavailable):
            bad.complete_json(model="m", system_prompt="s", user_prompt="u")
