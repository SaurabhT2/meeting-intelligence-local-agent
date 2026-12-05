"""Read access to the transcript a meeting-notes job summarizes."""

from __future__ import annotations

from integrations.supabase.client import SupabaseClient
from models.meeting import MeetingTranscript


class SupabaseMeetingRepository:
    def __init__(self, client: SupabaseClient) -> None:
        self._db = client

    def get_transcript(self, owner_id: str, meeting_id: str) -> MeetingTranscript | None:
        """Latest transcript of an owner's meeting; None if the meeting does not exist.

        A meeting that exists but has no transcript yields an empty MeetingTranscript, so
        callers can tell "not found" from "nothing to summarize". The common case costs one request.
        """
        transcripts = self._db.rest(
            "GET",
            "transcripts",
            params={
                "select": "content,segments,speakers",
                "meeting_id": f"eq.{meeting_id}",
                "owner_id": f"eq.{owner_id}",
                "order": "created_at.desc",
                "limit": "1",
            },
        )
        if transcripts:
            row = transcripts[0]
            return MeetingTranscript(
                transcript=row.get("content") or "",
                segments=row.get("segments") or [],
                speakers=row.get("speakers") or [],
            )
        meetings = self._db.rest(
            "GET",
            "meetings",
            params={
                "select": "id",
                "id": f"eq.{meeting_id}",
                "owner_id": f"eq.{owner_id}",
                "limit": "1",
            },
        )
        return MeetingTranscript(transcript="") if meetings else None
