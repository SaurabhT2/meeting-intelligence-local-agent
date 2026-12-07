import logging
import wave
from pathlib import Path

import httpx
import pytest

from diarization.audio_loader import SAMPLE_RATE, load_mono_16k
from diarization.pyannote_diarizer import PyannoteDiarizer, SpeakerTurn, label_segments, resolve_diarization_device
from models.errors import ProcessingError
from models.jobs import ClaimedTranscriptionJob
from worker.transcription_processor import FasterWhisperProcessor


@pytest.mark.parametrize(
    "requested,cuda,expected",
    [("auto", True, "cuda"), ("auto", False, "cpu"), ("cpu", True, "cpu"),
     ("cuda", True, "cuda"), ("cuda", False, "cpu")],
)
def test_device_resolution(requested, cuda, expected):
    assert resolve_diarization_device(requested, cuda) == expected


def test_explicit_cuda_without_gpu_warns(caplog):
    with caplog.at_level(logging.WARNING):
        resolve_diarization_device("cuda", False)
    assert "CUDA build of PyTorch" in caplog.text


def _write_tone(path: Path, rate: int, seconds: float, freq: float = 440.0) -> None:
    import math
    import struct

    frames = b"".join(
        struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / rate)))
        for i in range(int(rate * seconds))
    )
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)


@pytest.mark.parametrize("rate", [16_000, 44_100, 48_000])
def test_loader_resamples_wav_to_16k_mono(tmp_path, rate):
    f = tmp_path / "a.wav"
    _write_tone(f, rate, 2.0)
    samples = load_mono_16k(f)
    assert samples.dtype.name == "float32" and samples.ndim == 1
    assert abs(len(samples) - 2 * SAMPLE_RATE) < 400
    assert 0.2 < float(abs(samples).max()) < 0.6  # amplitude preserved (~12000/32768)


def test_loader_reads_aac_m4a_like_the_mobile_apps_upload(tmp_path):
    """The Android app records AAC in an .m4a; decoding must not depend on torchaudio."""
    import av
    import numpy as np

    out = tmp_path / "meeting.m4a"
    container = av.open(str(out), "w", format="mp4")
    stream = container.add_stream("aac", rate=16_000)
    stream.layout = "mono"
    t = np.arange(int(16_000 * 2.0)) / 16_000
    pcm = (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32")
    frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="flt", layout="mono")
    frame.sample_rate = 16_000
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()

    samples = load_mono_16k(out)
    assert abs(len(samples) - 2 * SAMPLE_RATE) < 2_500  # AAC priming/padding
    assert 0.15 < float(abs(samples).max()) < 0.6


def test_loader_rejects_file_without_audio(tmp_path):
    f = tmp_path / "bad.wav"
    f.write_bytes(b"not audio")
    import av

    with pytest.raises(av.error.InvalidDataError):
        load_mono_16k(f)


class _Pipeline3x:
    """Mimics pyannote.audio 3.x: no `token` argument."""
    seen = None

    @classmethod
    def from_pretrained(cls, name, use_auth_token=None):
        cls.seen = ("use_auth_token", use_auth_token)
        return object()


class _Pipeline4x:
    seen = None

    @classmethod
    def from_pretrained(cls, name, token=None):
        cls.seen = ("token", token)
        return object()


@pytest.mark.parametrize("cls,expected", [(_Pipeline4x, "token"), (_Pipeline3x, "use_auth_token")])
def test_pipeline_loads_with_either_token_argument(cls, expected):
    d = PyannoteDiarizer("pyannote/speaker-diarization-3.1", "hf_x")
    d._load_pipeline(cls)
    assert cls.seen == (expected, "hf_x")


def test_requires_token():
    with pytest.raises(ValueError):
        PyannoteDiarizer("m", "")


class _Store:
    def download(self, object_path, destination):
        destination.write_bytes(b"x")


class _BrokenDiarizer:
    def diarize(self, audio_path, segments):
        raise ProcessingError("DIARIZATION_MODEL_INITIALIZATION_FAILED")


def test_diarization_failure_still_delivers_the_transcript(monkeypatch, tmp_path):
    """A speaker-label problem must never throw away a finished transcript."""
    from types import SimpleNamespace

    proc = FasterWhisperProcessor(
        _Store(), model_size="medium", device="cpu", compute_type="int8", diarizer=_BrokenDiarizer()
    )
    seg = {
        "start": 0.0, "end": 1.0, "text": "hello world",
        "words": [{"word": "hello", "start": 0.1, "end": 0.5, "probability": 0.9}],
    }
    monkeypatch.setattr(proc, "_engine_for", lambda model: SimpleNamespace(
        device_info=SimpleNamespace(device="cpu", compute_type="int8", gpu_name=None)))
    monkeypatch.setattr(proc, "_transcribe", lambda *a, **k: (
        [seg], SimpleNamespace(detected_language="en", language_confidence=0.9)))
    monkeypatch.setattr("worker.transcription_processor.probe_duration_seconds", lambda p: 1.0)
    monkeypatch.setattr("worker.transcription_processor.get_backend_versions", lambda: ("fw", "ct2"))

    result = proc.process(ClaimedTranscriptionJob("j", "o", "o/a.mp3", None, None, 1, 3))
    assert result.text == "hello world"
    assert result.speakers == [] and result.diarization_provider is None
    assert result.segments[0]["words"][0]["probability"] == 0.9


def test_diarization_preserves_word_timing_and_confidence():
    segments = [{
        "start": 0.0, "end": 1.0, "text": "hello",
        "words": [{"word": "hello", "start": 0.125, "end": 0.8, "probability": 0.97}],
    }]
    result = label_segments([SpeakerTurn(0.0, 1.0, "speaker-a")], segments, "pyannote", "test")
    dumped = result.segments[0].model_dump()
    assert dumped["speaker_id"] == "speaker_1"
    assert dumped["words"] == [
        {"word": "hello", "start": 0.125, "end": 0.8, "probability": 0.97}
    ]


# ---- preflight --------------------------------------------------------------------------

from pydantic import SecretStr  # noqa: E402

from worker import preflight  # noqa: E402
from worker.config import Settings  # noqa: E402


def _settings():
    return Settings(
        _env_file=None, supabase_url="https://x.supabase.co", supabase_service_role_key=SecretStr("k" * 40),
        diarization_enabled=True, diarization_hf_token=SecretStr("hf_secret"),
    )


def _client(status):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen.setdefault("url", str(request.url))  # the primary model is probed first
        return httpx.Response(status)

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


@pytest.fixture
def pyannote_installed(monkeypatch):
    monkeypatch.setattr(preflight.importlib.util, "find_spec", lambda name: object())


def test_preflight_accepts_a_token_with_access(pyannote_installed):
    client, seen = _client(200)
    (line,) = preflight.check_diarization(_settings(), client=client)
    assert "OK" in line
    assert seen["auth"] == "Bearer hf_secret"
    assert seen["url"].endswith("/pyannote/speaker-diarization-3.1/resolve/main/config.yaml")


@pytest.mark.parametrize("status,fragment", [
    (401, "rejected"), (403, "accept the model conditions"), (404, "not found"), (500, "Unexpected HTTP 500"),
])
def test_preflight_gives_actionable_errors(pyannote_installed, status, fragment):
    client, _ = _client(status)
    with pytest.raises(RuntimeError, match=fragment):
        preflight.check_diarization(_settings(), client=client)


def test_preflight_requires_the_companion_model_too(pyannote_installed):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403 if "segmentation-3.0" in str(request.url) else 200)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="segmentation-3.0"):
        preflight.check_diarization(_settings(), client=client)


def test_preflight_ignores_inconclusive_companion_responses(pyannote_installed):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404 if "segmentation-3.0" in str(request.url) else 200)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert preflight.check_diarization(_settings(), client=client)


def test_preflight_reports_missing_package(monkeypatch):
    monkeypatch.setattr(preflight.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="-EnableDiarization"):
        preflight.check_diarization(_settings())


def test_preflight_survives_missing_parent_package(monkeypatch):
    def boom(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(preflight.importlib.util, "find_spec", boom)
    with pytest.raises(RuntimeError, match="not installed"):
        preflight.check_diarization(_settings())


def test_default_device_is_auto():
    assert _settings().diarization_device == "auto"
