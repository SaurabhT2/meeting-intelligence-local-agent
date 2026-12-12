import json

import httpx

from integrations.api.client import LocalAgentAPIClient
from integrations.api.queues import APIMeetingNotesQueue
from models.jobs import ClaimedMeetingNotesJob
from worker.meeting_notes_processor import MeetingNotesProcessor


def test_meeting_notes_processor_calls_ollama_and_returns_structured_notes():
    calls = []
    notes = {"title": "Planning", "executive_summary": "Team agreed to proceed."}

    def handler(request):
        calls.append((request.url, json.loads(request.content)))
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(notes)}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    processor = MeetingNotesProcessor("http://ollama/v1", "qwen2.5:7b", client=client)
    job = ClaimedMeetingNotesJob(
        job_id="j1", owner_id="o1", meeting_id="m1", transcript="We will proceed.",
        segments=[{"start": 1, "text": "We will proceed."}], speakers=[], human_notes=[],
        template=None, requested_model=None, tone="executive", output_language="en",
        attempt_count=1, max_attempts=3,
    )

    result = processor.process(job)

    assert calls[0][0].path == "/v1/chat/completions"
    assert calls[0][1]["model"] == "qwen2.5:7b"
    assert result.notes["title"] == "Planning"
    assert result.notes["generation_tone"] == "executive"
    assert result.generated_by == "qwen2.5:7b"


def test_meeting_notes_queue_uses_authenticated_broker_lifecycle():
    calls = []

    def handler(request):
        body = json.loads(request.content) if request.content else None
        calls.append((request.url.path, dict(request.url.params), body))
        if request.url.path.endswith("/claim"):
            return httpx.Response(200, json={"job": {
                "job_id": "j2", "owner_id": "o1", "meeting_id": "m2",
                "transcript": "Discussion", "segments": [], "speakers": [],
                "human_notes": [], "template": None, "requested_model": "qwen2.5:7b",
                "tone": "professional", "output_language": "auto",
                "attempt_count": 1, "max_attempts": 3,
            }})
        return httpx.Response(200, json={"ok": True})

    http = httpx.Client(base_url="https://api.example.com", transport=httpx.MockTransport(handler))
    queue = APIMeetingNotesQueue(LocalAgentAPIClient("https://api.example.com", "token", client=http))
    job = queue.claim_next("agent-1", 300)
    assert job and job.meeting_id == "m2"
    queue.renew_lease(job, "agent-1", 300)
    from models.jobs import MeetingNotesResult
    queue.complete(job, "agent-1", MeetingNotesResult("qwen2.5:7b", {"title": "T", "executive_summary": "S"}))
    assert calls[0][1]["queue"] == "meeting_notes"
    assert calls[1][2]["job_type"] == "meeting_notes"
    assert calls[2][2]["result"]["title"] == "T"
