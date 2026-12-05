from pathlib import Path
from types import SimpleNamespace

import pytest

from models.errors import ProcessingError
from models.jobs import ClaimedNotesJob, ClaimedTranscriptionJob
from models.meeting import MeetingTranscript
from notes.errors import InvalidModelOutput, LLMUnavailable, TranscriptTooLong
from worker.notes_processor import MeetingNotesProcessor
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


class Meetings:
    def __init__(self, value):
        self.value = value

    def get_transcript(self, owner_id, meeting_id):
        return self.value


class Gen:
    def __init__(self, error=None):
        self.error = error

    def generate(self, source, model_override=None):
        if self.error:
            raise self.error
        return "RESULT"


NJOB = ClaimedNotesJob("n", "o", "m", None, 1, 3)


@pytest.mark.parametrize("meeting,gen_error,code,retryable", [
    (None, None, "MEETING_NOT_FOUND", False),
    (MeetingTranscript("  "), None, "MEETING_TRANSCRIPT_EMPTY", False),
    (MeetingTranscript("t"), TranscriptTooLong(), "MEETING_NOTES_TRANSCRIPT_TOO_LONG", False),
    (MeetingTranscript("t"), InvalidModelOutput(), "MEETING_NOTES_INVALID_OUTPUT", True),
    (MeetingTranscript("t"), LLMUnavailable(), "MEETING_NOTES_LLM_UNAVAILABLE", True),
])
def test_notes_error_mapping(meeting, gen_error, code, retryable):
    with pytest.raises(ProcessingError) as err:
        MeetingNotesProcessor(Meetings(meeting), Gen(gen_error)).process(NJOB)
    assert (err.value.code, err.value.retryable) == (code, retryable)


def test_notes_success_passthrough():
    assert MeetingNotesProcessor(Meetings(MeetingTranscript("t")), Gen()).process(NJOB) == "RESULT"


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
