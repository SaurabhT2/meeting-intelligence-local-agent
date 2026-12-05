"""Errors of the meeting-notes domain (adapters raise these; they never leak transport types)."""


class TranscriptTooLong(ValueError):
    """The transcript needs more chunks than the configured limit."""


class LLMUnavailable(RuntimeError):
    """The language-model service failed or returned an unusable response envelope."""


class InvalidModelOutput(RuntimeError):
    """The model answered, but not with notes matching the schema."""
