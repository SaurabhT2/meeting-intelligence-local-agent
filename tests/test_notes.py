import json

import pytest

from models.meeting import MeetingTranscript
from models.meeting_notes import MeetingNotes
from notes.chunking import build_chunks
from notes.errors import InvalidModelOutput, TranscriptTooLong
from notes.generator import MeetingNotesGenerator
from notes.merging import merge_notes


def notes_json(title="T", summary="S", points=("a",)):
    return json.dumps({
        "title": title, "executive_summary": summary,
        "key_points": [{"text": p, "start_seconds": 1.0} for p in points],
    })


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete_json(self, *, model, system_prompt, user_prompt, temperature=0.1):
        self.prompts.append(user_prompt)
        return self.replies.pop(0)


def test_segments_become_timestamped_speaker_lines_and_split_between_segments():
    segs = [{"start": i, "end": i + 1, "text": f"word{i}" * 3, "speaker_id": "speaker_1"} for i in range(10)]
    chunks = build_chunks("ignored", segs, chunk_chars=60)
    assert len(chunks) > 1
    assert chunks[0].startswith("[0s] [speaker_1] word0")
    assert all(line.startswith("[") for c in chunks for line in c.splitlines())


def test_plain_text_split_prefers_spaces_and_loses_nothing():
    text = " ".join(f"w{i}" for i in range(2000))
    chunks = build_chunks(text, [], chunk_chars=1000)
    assert all(len(c) <= 1000 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_plain_text_without_spaces_hard_splits():
    chunks = build_chunks("x" * 2500, [], chunk_chars=1000)
    assert [len(c) for c in chunks] == [1000, 1000, 500]


def test_empty_segments_fall_back_to_plain_text():
    assert build_chunks("hello world", [{"text": "  "}], 1000) == ["hello world"]


def test_prompt_contains_transcript_once():
    llm = FakeLLM(notes_json())
    segs = [{"start": 1, "end": 2, "text": "UNIQUE-PHRASE", "speaker_id": "speaker_1"}]
    MeetingNotesGenerator(llm, "m").generate(MeetingTranscript("UNIQUE-PHRASE", segs))
    assert llm.prompts[0].count("UNIQUE-PHRASE") == 1


def test_multi_chunk_merge_dedupes_and_uses_model_override():
    llm = FakeLLM(notes_json("A", "one", ("x", "y")), notes_json("B", "two", ("X", "z")))
    segs = [{"start": 0, "end": 1, "text": "a" * 600}, {"start": 1, "end": 2, "text": "b" * 600}]
    result = MeetingNotesGenerator(llm, "default", chunk_chars=1000).generate(
        MeetingTranscript("t", segs), model_override="custom")
    assert result.generated_by == "custom"
    assert result.notes.title == "A"
    assert result.notes.executive_summary == "one two"
    assert [p.text for p in result.notes.key_points] == ["x", "y", "z"]


def test_too_many_chunks():
    gen = MeetingNotesGenerator(FakeLLM(), "m", chunk_chars=1000, max_chunks=2)
    with pytest.raises(TranscriptTooLong):
        gen.generate(MeetingTranscript("word " * 1000))


def test_invalid_output_is_typed_error():
    with pytest.raises(InvalidModelOutput):
        MeetingNotesGenerator(FakeLLM("not json"), "m").generate(MeetingTranscript("hi"))
    with pytest.raises(InvalidModelOutput):  # valid JSON, but not an object
        MeetingNotesGenerator(FakeLLM('["a"]'), "m").generate(MeetingTranscript("hi"))


def test_stray_keys_from_the_model_are_ignored_not_fatal():
    """Only the known fields are persisted, so the stored contract stays strict."""
    notes = MeetingNotesGenerator(FakeLLM('{"title":"t","executive_summary":"s","x":1}'), "m").generate(
        MeetingTranscript("hi")).notes
    assert notes.title == "t" and not hasattr(notes, "x")


def test_merge_single_dedupe_participants():
    a = MeetingNotes(title="t", executive_summary="s", participants=["Ann"])
    b = MeetingNotes(title="u", executive_summary="s", participants=["Ann", "Bo"])
    merged = merge_notes([a, b])
    assert merged.participants == ["Ann", "Bo"] and merged.executive_summary == "s"
