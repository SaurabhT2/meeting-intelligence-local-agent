from pathlib import Path

import pytest

from models.errors import ProcessingError
from models.live import ClaimedLiveChunk
from transcription.transcription_engine import Segment, TranscriptionInfo
from worker import preflight
from worker.bootstrap import build_agent
from worker.config import Settings
from worker.live_processor import PROMPT_CHARS, LiveChunkProcessor, prompt_from
from worker.queue_worker import LeasePolicy, QueueWorker


def chunk(**over):
    base = dict(
        session_id="s1", chunk_index=2, owner_id="u1", audio_object_path="live/u1/s1/2.aac",
        start_seconds=60.0, duration_seconds=30.0, language=None, previous_text=None,
        attempt_count=1, max_attempts=3, requested_model=None,
    )
    base.update(over)
    return ClaimedLiveChunk(**base)


class FakeEngine:
    def __init__(self, segments, language="en", probability=0.97, error=None):
        self.segments, self.info, self.error = segments, TranscriptionInfo(language, probability), error
        self.calls = []

    def transcribe_stream(self, audio_path, language, beam_size, use_vad, initial_prompt=None):
        self.calls.append(dict(language=language, beam=beam_size, vad=use_vad, prompt=initial_prompt,
                               existed=Path(audio_path).exists(), suffix=Path(audio_path).suffix))
        if self.error:
            raise self.error
        return iter(self.segments), self.info


class FakeTranscriber:
    def __init__(self, engine):
        self.engine = engine
        self.models_requested = []

    def engine_for(self, model=None):
        self.models_requested.append(model)
        return self.engine

    def fetch_audio(self, object_path, destination):
        destination.write_bytes(b"audio")


def processor(segments=(), **engine_kwargs):
    engine = FakeEngine(list(segments), **engine_kwargs)
    return LiveChunkProcessor(FakeTranscriber(engine), default_language=None), engine


def test_segments_are_shifted_to_session_time():
    proc, engine = processor([Segment(0.0, 2.5, "Hello"), Segment(3.0, 4.0, " world ")])
    result = proc.process(chunk(start_seconds=60.0))
    assert result.text == "Hello world"
    assert result.segments[0] == {"start": 60.0, "end": 62.5, "text": "Hello"}
    assert result.segments[1]["start"] == 63.0
    assert (result.language, result.language_probability) == ("en", 0.97)
    assert engine.calls[0]["existed"] and engine.calls[0]["suffix"] == ".aac"
    assert engine.calls[0]["vad"] is True


def test_previous_text_becomes_the_prompt_and_language_precedence():
    proc, engine = processor([Segment(0, 1, "ok")])
    proc.process(chunk(previous_text="We agreed to ship on Friday.", language="hi"))
    assert engine.calls[0]["prompt"] == "We agreed to ship on Friday."
    assert engine.calls[0]["language"] == "hi"

    proc2, engine2 = processor([Segment(0, 1, "ok")])
    proc2._default_language = "mr"
    proc2.process(chunk())
    assert engine2.calls[0]["language"] == "mr" and engine2.calls[0]["prompt"] is None


def test_session_requested_model_is_used():
    proc, engine = processor([Segment(0, 1, "ok")])
    transcriber = proc._transcriber
    proc.process(chunk(requested_model="small"))
    assert transcriber.models_requested == ["small"]


def test_prompt_is_the_tail_cut_at_a_word_boundary():
    text = " ".join(f"word{i}" for i in range(200))
    prompt = prompt_from(text)
    assert len(prompt) <= PROMPT_CHARS and text.endswith(prompt)
    assert prompt.startswith("word")  # never starts mid-word
    assert prompt_from("  ") is None and prompt_from(None) is None
    assert prompt_from("short") == "short"


def test_silence_produces_an_empty_chunk_not_an_error():
    proc, _ = processor([])
    result = proc.process(chunk())
    assert result.text == "" and result.segments == []


def test_blank_segments_are_dropped():
    proc, _ = processor([Segment(0, 1, "  "), Segment(1, 2, "real")])
    assert proc.process(chunk()).text == "real"


def test_parroted_previous_chunk_is_suppressed():
    proc, _ = processor([Segment(0, 3, "Thanks for joining.")])
    assert proc.process(chunk(previous_text="Thanks for joining.")).text == ""


@pytest.mark.parametrize(
    "path,code",
    [(None, "AUDIO_OBJECT_NOT_CONFIGURED"), ("live/u/s/0.xyz", "UNSUPPORTED_AUDIO_FILE")],
)
def test_bad_chunks_fail_permanently_before_any_work(path, code):
    proc, engine = processor([Segment(0, 1, "x")])
    with pytest.raises(ProcessingError) as err:
        proc.process(chunk(audio_object_path=path))
    assert err.value.code == code and err.value.retryable is False
    assert engine.calls == []


def test_inference_errors_are_retryable():
    proc, _ = processor(error=RuntimeError("cuda oom"))
    with pytest.raises(ProcessingError) as err:
        proc.process(chunk())
    assert err.value.code == "WHISPER_INFERENCE_FAILED" and err.value.retryable is True


# ---- whole cycle through the generic worker ---------------------------------------------------

class MemoryQueue:
    def __init__(self, chunks):
        self.pending, self.done, self.failed, self.renewed = list(chunks), [], [], 0

    def claim_next(self, worker_id, lease_seconds):
        return self.pending.pop(0) if self.pending else None

    def renew_lease(self, job, worker_id, lease_seconds):
        self.renewed += 1

    def complete(self, job, worker_id, result):
        self.done.append((job.chunk_index, result.text))

    def fail(self, job, worker_id, code, retryable, delay):
        self.failed.append((job.chunk_index, code, retryable))


def test_queue_worker_drives_chunks_in_order_with_context():
    proc, engine = processor([Segment(0, 1, "text")])
    queue = MemoryQueue([chunk(chunk_index=0, previous_text=None), chunk(chunk_index=1, previous_text="text")])
    engine.segments = [Segment(0, 1, "next words")]
    worker = QueueWorker("live-transcription", queue, proc, LeasePolicy(60, 20, 5))
    assert worker.run_once() and worker.run_once() and not worker.run_once()
    assert [i for i, _ in queue.done] == [0, 1] and queue.done[1][1] == "next words"
    assert [c["prompt"] for c in engine.calls] == [None, "text"]


def test_queue_worker_records_permanent_failures():
    proc, _ = processor([Segment(0, 1, "x")])
    queue = MemoryQueue([chunk(audio_object_path="live/u/s/0.zip")])
    QueueWorker("live", queue, proc, LeasePolicy(60, 20, 5)).run_once()
    assert queue.failed == [(2, "UNSUPPORTED_AUDIO_FILE", False)] and queue.done == []


# ---- configuration, API wiring and preflight -----------------------------------------------------


def settings(**kw):
    return Settings(
        _env_file=None,
        api_base_url="https://api.example.com",
        local_agent_token="t" * 48,
        **kw,
    )


def test_live_transcription_is_off_by_default():
    assert settings().live_transcription_enabled is False
    assert [w.name for w in build_agent(settings())._workers] == ["transcription", "ollama-inference"]


def test_live_queue_is_added_first_and_shares_one_model():
    agent = build_agent(settings(live_transcription_enabled=True))
    names = [w.name for w in agent._workers]
    assert names == ["live-transcription", "transcription", "ollama-inference"]
    live, batch = agent._workers[0]._processor, agent._workers[1]._processor
    assert live._transcriber is batch


def test_preflight_accepts_authenticated_api_broker(monkeypatch):
    class FakeAPI:
        def __init__(self, *_args, **_kwargs):
            pass

        def health(self):
            return {"status": "ready", "transcription_enabled": True, "live_transcription_enabled": False}

        def close(self):
            pass

    monkeypatch.setattr(preflight, "LocalAgentAPIClient", FakeAPI)
    monkeypatch.setattr(preflight, "check_ollama", lambda _: ["Ollama: OK"])
    result = preflight.run_preflight(settings(whisper_device="cpu"))
    assert "API task broker: OK (authenticated; batch transcription enabled)" in result


def test_preflight_rejects_unready_api_broker(monkeypatch):
    class FakeAPI:
        def __init__(self, *_args, **_kwargs):
            pass

        def health(self):
            return {"status": "starting"}

        def close(self):
            pass

    monkeypatch.setattr(preflight, "LocalAgentAPIClient", FakeAPI)
    monkeypatch.setattr(preflight, "check_ollama", lambda _: ["Ollama: OK"])
    with pytest.raises(RuntimeError, match="did not report ready"):
        preflight.run_preflight(settings(whisper_device="cpu"))
