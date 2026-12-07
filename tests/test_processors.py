from pathlib import Path
from types import SimpleNamespace

import pytest

from models.errors import ProcessingError
from models.jobs import ClaimedTranscriptionJob
from transcription.transcription_engine import TranscriptionEngine
from worker.transcription_processor import FasterWhisperProcessor


def tjob(path="o/a.mp3", model=None):
    return ClaimedTranscriptionJob("j", "o", path, model, None, 1, 3)


class Store:
    def __init__(self):
        self.calls = 0

    def download(self, object_path, destination):
        self.calls += 1
        destination.write_bytes(b"x")


@pytest.mark.parametrize("job,code", [
    (tjob(model="gpt-9"), "UNSUPPORTED_WHISPER_MODEL"),
    (tjob(path=None), "AUDIO_OBJECT_NOT_CONFIGURED"),
    (tjob(path="o/noext"), "AUDIO_FILE_EXTENSION_MISSING"),
    (tjob(path="o/a.exe"), "UNSUPPORTED_AUDIO_FILE"),
])
def test_bad_jobs_fail_fast_before_download_or_model_load(job, code):
    store = Store()
    proc = FasterWhisperProcessor(store, model_size="medium", device="cpu", compute_type="int8")
    with pytest.raises(ProcessingError) as err:
        proc.process(job)
    assert err.value.code == code and not err.value.retryable
    assert store.calls == 0 and proc._engine is None


class PromptEngine:
    def __init__(self):
        self.initial_prompt = None

    def transcribe_stream(self, audio_path, *, language, beam_size, use_vad, initial_prompt=None):
        self.initial_prompt = initial_prompt
        return iter([]), SimpleNamespace(detected_language=language or "en", language_confidence=0.9)


def test_transcription_passes_the_job_initial_prompt_to_whisper():
    processor = FasterWhisperProcessor(Store(), model_size="medium", device="cpu", compute_type="int8")
    engine = PromptEngine()
    processor._transcribe(engine, Path("unused.wav"), "en", "Preserve project codenames")
    assert engine.initial_prompt == "Preserve project codenames"



def test_transcription_requests_and_preserves_word_timestamps():
    captured = {}

    class FakeModel:
        def transcribe(self, audio_path, **kwargs):
            captured.update(kwargs)
            words = [
                SimpleNamespace(word=" hello", start=0.125, end=0.45, probability=0.97),
                SimpleNamespace(word=" world", start=0.46, end=0.9, probability=None),
                SimpleNamespace(word=" invalid", start=None, end=1.0, probability=0.5),
            ]
            segments = [SimpleNamespace(start=0.0, end=1.0, text=" hello world ", words=words)]
            return iter(segments), SimpleNamespace(language="en", language_probability=0.99)

    engine = object.__new__(TranscriptionEngine)
    engine._model = FakeModel()
    stream, info = engine.transcribe_stream(
        Path("unused.wav"), language="en", beam_size=5, use_vad=True
    )

    segment = next(stream)
    assert captured["word_timestamps"] is True
    assert info.detected_language == "en"
    assert segment.text == "hello world"
    assert segment.words == [
        {"word": "hello", "start": 0.125, "end": 0.45, "probability": 0.97},
        {"word": "world", "start": 0.46, "end": 0.9, "probability": None},
    ]
