"""Local inference queue contracts."""
from dataclasses import dataclass

from typing import Any

@dataclass(frozen=True, slots=True)
class ClaimedLocalInferenceJob:
    job_id: str
    provider: str
    operation: str
    request: dict[str, Any]
    attempt_count: int
    max_attempts: int
