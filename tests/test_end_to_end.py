"""Real adapters + real worker cycle; only the network transport and the LLM are faked."""

import json

import httpx

from integrations.supabase.client import SupabaseClient
from integrations.supabase.meeting_notes_jobs import SupabaseNotesQueue
from integrations.supabase.meetings import SupabaseMeetingRepository
from notes.generator import MeetingNotesGenerator
from worker.bootstrap import build_agent
from worker.config import Settings
from worker.notes_processor import MeetingNotesProcessor
from worker.queue_worker import LeasePolicy, QueueWorker


class FakeLLM:
    def complete_json(self, *, model, system_prompt, user_prompt, temperature=0.1):
        assert "Ship it" in user_prompt
        return json.dumps({"title": "Sync", "executive_summary": "Decided to ship.",
                           "decisions": [{"text": "Ship it", "start_seconds": 2.0}]})


def test_notes_job_full_cycle_over_supabase_adapters():
    rpc_calls = []

    def handler(req):
        path = req.url.path
        if path.endswith("/rpc/claim_meeting_notes_job"):
            rpc_calls.append("claim")
            return httpx.Response(200, json=[{"id": "n1", "owner_id": "o", "meeting_id": "m",
                                              "attempt_count": 1, "max_attempts": 3}])
        if path.endswith("/transcripts"):
            return httpx.Response(200, json=[{"content": "Ship it", "speakers": [],
                                              "segments": [{"start": 2, "end": 3, "text": "Ship it"}]}])
        if path.endswith("/rpc/complete_meeting_notes_job"):
            rpc_calls.append(json.loads(req.content))
            return httpx.Response(200, json=[{"id": "n1"}])
        raise AssertionError(path)

    http = httpx.Client(base_url="https://p.supabase.co", transport=httpx.MockTransport(handler))
    db = SupabaseClient("https://p.supabase.co", "key", client=http)
    worker = QueueWorker(
        "meeting-notes", SupabaseNotesQueue(db),
        MeetingNotesProcessor(SupabaseMeetingRepository(db), MeetingNotesGenerator(FakeLLM(), "qwen")),
        LeasePolicy(300, 60, 30),
    )
    assert worker.run_once() is True
    completed = rpc_calls[-1]
    assert completed["p_generated_by"] == "qwen"
    assert completed["p_notes"]["decisions"][0]["text"] == "Ship it"


def test_build_agent_wires_notes_first_when_enabled(monkeypatch):
    env = {"SUPABASE_URL": "https://p.supabase.co", "SUPABASE_SERVICE_ROLE_KEY": "k" * 40,
           "MEETING_NOTES_BASE_URL": "http://127.0.0.1:11434/v1"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    agent = build_agent(Settings())
    assert [w.name for w in agent._workers] == ["meeting-notes", "transcription"]

    monkeypatch.delenv("MEETING_NOTES_BASE_URL")
    assert [w.name for w in build_agent(Settings())._workers] == ["transcription"]
