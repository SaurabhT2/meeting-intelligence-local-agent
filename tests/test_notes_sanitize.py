import json

import pytest

from models.meeting import MeetingTranscript
from notes.errors import InvalidModelOutput
from notes.generator import MeetingNotesGenerator
from notes.prompts import SYSTEM_PROMPT, build_user_prompt
from notes.sanitize import parse_notes_json


def notes(**fields):
    base = {"title": "T", "executive_summary": "S"}
    base.update(fields)
    return parse_notes_json(json.dumps(base))


def test_the_exact_output_that_failed_in_production_now_parses():
    """Seen in the agent log: status=null and participants as {'label', 'name'} objects."""
    result = notes(
        action_items=[{
            "text": "Send the report", "owner": None, "due_date": None,
            "status": None, "start_seconds": 12.5,
        }],
        participants=[{"label": "speaker_1", "name": None}],
    )
    assert result.action_items[0].status == "open"
    assert result.action_items[0].text == "Send the report" and result.action_items[0].start_seconds == 12.5
    assert result.participants == ["speaker_1"]


def test_participants_prefer_a_name_and_are_deduplicated():
    result = notes(participants=[
        {"label": "speaker_1", "name": "Asha"}, "Asha", " Ravi ", "", None,
        {"label": "speaker_2", "name": None},
    ])
    assert result.participants == ["Asha", "Ravi", "speaker_2"]


def test_comma_separated_participants_are_split():
    assert notes(participants="Asha, Ravi").participants == ["Asha", "Ravi"]


def test_markdown_fences_and_chatter_around_the_json_are_tolerated():
    raw = 'Sure! Here are the notes:\n```json\n{"title": "T", "executive_summary": "S"}\n```\nHope that helps.'
    assert parse_notes_json(raw).title == "T"


def test_plain_string_items_become_points():
    result = notes(
        key_points=["Budget approved", {"text": "Launch in May", "start_seconds": "[72.5s]"}],
        open_questions=["Who owns QA?"],
    )
    assert [p.text for p in result.key_points] == ["Budget approved", "Launch in May"]
    assert result.key_points[1].start_seconds == 72.5
    assert result.open_questions[0].text == "Who owns QA?"


@pytest.mark.parametrize("value,expected", [
    (12, 12.0), ("12.5s", 12.5), ("1:05", 65.0), ("01:02:03", 3723.0), (-4, None), ("-4s", None),
    (None, None), ("soon", None), (True, None),
])
def test_timestamps_are_coerced_or_dropped(value, expected):
    assert notes(key_points=[{"text": "x", "start_seconds": value}]).key_points[0].start_seconds == expected


def test_owner_and_due_date_never_invent_values():
    item = notes(action_items=[
        {"text": "a", "owner": "unknown", "due_date": "next Friday"},
        {"text": "b", "owner": {"name": "Asha"}, "due_date": "2026-12-01T09:00:00"},
        {"text": "c", "owner": "N/A", "due_date": 20261201, "status": "Done "},
    ]).action_items
    assert (item[0].owner, item[0].due_date) == (None, None)
    assert item[1].owner == "Asha" and item[1].due_date.isoformat() == "2026-12-01"
    assert item[2].owner is None and item[2].due_date is None and item[2].status == "done"


def test_empty_or_textless_items_are_dropped():
    result = notes(key_points=[{"text": "  "}, {}, 5, None, {"text": "kept"}], decisions=[{"rationale": "why"}])
    assert [p.text for p in result.key_points] == ["kept"] and result.decisions == []


def test_decisions_keep_their_rationale():
    d = notes(decisions=[{"text": "Use Postgres", "rationale": "Team knows it", "start_seconds": 3}]).decisions[0]
    assert d.rationale == "Team knows it" and d.start_seconds == 3.0


def test_missing_title_and_summary_get_neutral_defaults():
    result = parse_notes_json("{}")
    assert result.title == "Meeting notes" and result.executive_summary == ""


@pytest.mark.parametrize("raw", ["", "not json", "[1, 2]", '"just a string"', "{broken"])
def test_unusable_output_is_still_reported(raw):
    with pytest.raises(InvalidModelOutput):
        parse_notes_json(raw)


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete_json(self, *, model, system_prompt, user_prompt, temperature=0.1):
        self.prompts.append(user_prompt)
        return self.reply


def test_generator_survives_the_failing_production_reply_end_to_end():
    reply = json.dumps({
        "title": "Weekly sync", "executive_summary": "We met.",
        "key_points": [{"text": "Ship Friday", "start_seconds": 4.0}],
        "action_items": [{
            "text": "Email Ravi", "owner": None, "due_date": None,
            "status": None, "start_seconds": None,
        }],
        "participants": [{"label": "speaker_1", "name": None}, {"label": "speaker_2", "name": None}],
    })
    result = MeetingNotesGenerator(FakeLLM(reply), "m").generate(MeetingTranscript("hi")).notes
    assert result.participants == ["speaker_1", "speaker_2"] and result.action_items[0].status == "open"


def test_speakers_reach_the_model_as_plain_names_not_objects():
    prompt = build_user_prompt(
        "[0s] [speaker_1] hello",
        [{"label": "speaker_1", "name": None}, {"label": "speaker_2", "name": "Asha"}],
    )
    assert "Speakers: speaker_1, Asha" in prompt
    assert '"label"' not in prompt  # nothing for the model to copy structurally


def test_prompt_states_the_types_the_model_got_wrong():
    assert 'status is always\nthe string "open"' in SYSTEM_PROMPT
    assert "participants is an array of plain strings" in SYSTEM_PROMPT
