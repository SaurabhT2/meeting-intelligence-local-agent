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



def test_whisper_cpp_processor_parses_local_cli_json_and_preserves_job_context(monkeypatch, tmp_path):
    import json
    import subprocess

    import worker.transcription_processor as module
    from worker.transcription_processor import WhisperCppProcessor

    model = tmp_path / "ggml-medium.bin"
    model.write_bytes(b"model")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["timeout"] = kwargs["timeout"]
        output_prefix = Path(command[command.index("-of") + 1])
        output_prefix.with_suffix(".json").write_text(
            json.dumps(
                {
                    "result": {"language": "en", "language_probability": 0.91},
                    "transcription": [
                        {
                            "offsets": {"from": 250, "to": 1250},
                            "text": " Ship the pilot Friday. ",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(module.shutil, "which", lambda _: "/usr/bin/whisper-cli", raising=False)
    monkeypatch.setattr(module.subprocess, "run", fake_run, raising=False)
    monkeypatch.setattr(module, "validate_input_file", lambda _: None)
    monkeypatch.setattr(module, "probe_duration_seconds", lambda _: 2.0)

    processor = WhisperCppProcessor(
        Store(),
        binary="whisper-cli",
        model_path=model,
        threads=6,
        timeout_seconds=45,
        default_language="en",
    )
    result = processor.process(
        ClaimedTranscriptionJob("j", "o", "o/audio.wav", "medium", None, 1, 3, "Project codename")
    )

    assert result.provider_id == "whisper.cpp-local"
    assert result.text == "Ship the pilot Friday."
    assert result.language == "en"
    assert result.language_probability == 0.91
    assert result.segments == [
        {"start": 0.25, "end": 1.25, "text": "Ship the pilot Friday.", "words": []}
    ]
    assert captured["timeout"] == 45
    assert captured["command"][captured["command"].index("-p") + 1] == "Project codename"
    assert captured["command"][captured["command"].index("-t") + 1] == "6"


def test_whisper_cpp_processor_rejects_unconfigured_model_before_download(tmp_path):
    from worker.transcription_processor import WhisperCppProcessor

    store = Store()
    processor = WhisperCppProcessor(
        store,
        binary="whisper-cli",
        model_path=tmp_path / "missing.bin",
    )
    with pytest.raises(ProcessingError) as err:
        processor.process(tjob())
    assert err.value.code == "WHISPER_CPP_MODEL_NOT_FOUND"
    assert store.calls == 0
