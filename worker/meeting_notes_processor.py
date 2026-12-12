"""Local Ollama execution for API-leased meeting intelligence jobs."""
from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from models.errors import ProcessingError
from models.jobs import ClaimedMeetingNotesJob, MeetingNotesResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You create accurate, useful meeting intelligence from a transcript.
Return only one JSON object matching the requested schema. Every collection field must
always be a JSON array, including empty arrays; never use null for a collection.
Do not invent facts, attendees, owners, dates, decisions, or commitments. Use null when
an owner, due date, or timestamp is not explicit. Distinguish a proposal from an agreed
decision. Only put actions explicitly agreed or assigned in action_items; put useful but
unagreed next steps in suggested_actions. Extract recurring themes, material risks,
opportunities, stakeholder positions and evidence-grounded recommendations separately.
Capture sentiment only when a participant explicitly expresses it in words; do not infer
sentiment from voice tone or speaking volume. Preserve technical names and numbers.
When transcript segments with timestamps are supplied, attach the closest supporting
start timestamp to each evidence item. Each collection entry must contain exactly one
atomic point, decision, question, theme, risk, opportunity, recommendation or action.
Never combine multiple points into a numbered or bulleted list inside one text field.
Split separate commitments into separate action_items. Do not duplicate the same
statement across categories. If no explicit decision or commitment exists, return an
empty array. If output language is auto, identify the dominant transcript language and
write all natural-language output fields consistently in that language. Preserve proper
nouns, product names, acronyms and short quoted terms in their original form.
If speakers are labelled, use those labels; never infer a person's real name from a label."""


class MeetingNotesProcessor:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout_seconds: int = 600,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url or not model:
            raise ValueError("Meeting-notes Ollama base URL and model are required.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout_seconds, headers=headers)

    def process(self, job: ClaimedMeetingNotesJob) -> MeetingNotesResult:
        if not job.transcript.strip():
            raise ProcessingError("MEETING_TRANSCRIPT_EMPTY", retryable=False)
        template = job.template or {}
        template_instructions = ""
        if template:
            template_instructions = (
                "\nFollow the user's template instructions: "
                + str(template.get("prompt") or "")
                + "\nTemplate structure: "
                + json.dumps(template.get("sections") or [], ensure_ascii=False)
            )
        contract = {
            "title": "string",
            "executive_summary": "string",
            "key_points": [{"text": "string", "start_seconds": "number|null"}],
            "decisions": [{"text": "string", "start_seconds": "number|null", "rationale": "string|null"}],
            "action_items": [
                {"text": "string", "owner": "string|null", "due_date": "YYYY-MM-DD|null",
                 "status": "open", "start_seconds": "number|null"}
            ],
            "open_questions": [], "themes": [], "risks": [], "opportunities": [],
            "stakeholder_positions": [], "sentiment_observations": [],
            "recommendations": [], "suggested_actions": [], "participants": [],
            "sections": [], "generation_tone": job.tone, "generation_language": job.output_language,
        }
        source = {
            "transcript": job.transcript,
            "segments": job.segments,
            "speakers": job.speakers,
            "human_notes_context_only": job.human_notes,
        }
        user_prompt = (
            "Return one JSON object matching this shape (empty arrays where unsupported):\n"
            + json.dumps(contract, ensure_ascii=False)
            + "\nSource data:\n" + json.dumps(source, ensure_ascii=False)
            + template_instructions
            + "\nTone: " + job.tone + ". Output language: " + job.output_language
        )
        try:
            response = self._client.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": job.requested_model or self.model,
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            notes: Any = json.loads(content)
            if not isinstance(notes, dict) or not notes.get("title") or not notes.get("executive_summary"):
                raise ValueError("Model returned an incomplete meeting intelligence object.")
            notes["generation_tone"] = job.tone
            notes["generation_language"] = job.output_language
            return MeetingNotesResult(
                generated_by=job.requested_model or self.model,
                notes=notes,
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise ProcessingError("OLLAMA_UNAVAILABLE", retryable=True) from exc
        except httpx.HTTPStatusError as exc:
            retryable = exc.response.status_code in (408, 425, 429) or exc.response.status_code >= 500
            raise ProcessingError("OLLAMA_REQUEST_FAILED", retryable=retryable) from exc
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ProcessingError("MEETING_INTELLIGENCE_INVALID_RESPONSE", retryable=True) from exc
