import wave

import pytest

from diarization.pyannote_diarizer import SpeakerTurn, label_segments
from transcription.audio_utils import UnsupportedFileError, probe_duration_seconds, validate_input_file
from transcription.formatting import format_bytes, format_duration, format_timestamp


def test_timestamp_carries_rounding_into_next_second():
    assert format_timestamp(0.9996) == "00:00:01.000"
    assert format_timestamp(3661.5) == "01:01:01.500"
    assert format_timestamp(-1) == "00:00:00.000"


def test_duration_and_bytes():
    assert format_duration(3725) == "01:02:05"
    assert format_bytes(1536) == "1.5 KB"


def test_validate_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_input_file(tmp_path / "nope.mp3")
    bad = tmp_path / "x.txt"
    bad.write_text("x")
    with pytest.raises(UnsupportedFileError):
        validate_input_file(bad)


def test_probe_duration_with_pyav(tmp_path):
    pytest.importorskip("av")
    path = tmp_path / "t.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000 * 3)
    assert probe_duration_seconds(path) == pytest.approx(3.0, abs=0.05)
    assert probe_duration_seconds(tmp_path / "missing.wav") == 0.0


def seg(s, e, t="x"):
    return {"start": s, "end": e, "text": t}


def test_diarization_labels_by_max_overlap_and_first_appearance():
    turns = [SpeakerTurn(0, 5, "B"), SpeakerTurn(5, 10, "A"), SpeakerTurn(4, 6, "A")]
    result = label_segments(turns, [seg(0, 4.5), seg(4.5, 5.2), seg(6, 9), seg(50, 51)], "p", "m")
    assert [s.speaker_id for s in result.segments] == ["speaker_1", "speaker_2", "speaker_2", None]
    labels = [(s.speaker_id, s.label) for s in result.speakers]
    assert labels == [("speaker_1", "Speaker 1"), ("speaker_2", "Speaker 2")]
    assert result.speakers[0].speaking_seconds == 5.0


def test_diarization_matches_bruteforce_on_overlapping_turns():
    import random
    rnd = random.Random(1)
    turns = []
    for _ in range(200):
        start = rnd.uniform(0, 300)
        turns.append(SpeakerTurn(start, start + rnd.uniform(0.5, 20), f"S{rnd.randint(0, 3)}"))
    segs, t = [], 0.0
    for _ in range(300):
        segs.append(seg(t, t + 1.0))
        t += 1.0
    fast = [s.speaker_id for s in label_segments(turns, segs, "p", "m").segments]
    ordered = sorted(turns, key=lambda x: x.start)
    first = {}
    for x in ordered:
        first.setdefault(x.speaker, x.start)
    ids = {r: f"speaker_{i}" for i, r in enumerate(sorted(first, key=first.get), 1)}
    slow = []
    for s in segs:
        ov = {}
        for x in ordered:
            o = min(s["end"], x.end) - max(s["start"], x.start)
            if o > 0:
                ov[x.speaker] = ov.get(x.speaker, 0) + o
        slow.append(ids[max(ov, key=ov.get)] if ov else None)
    assert fast == slow
