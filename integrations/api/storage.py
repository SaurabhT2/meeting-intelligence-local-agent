"""Downloads short-lived audio URLs issued by the API; contains no storage credentials."""
from __future__ import annotations

from pathlib import Path

import httpx


class SignedURLStorage:
    def __init__(self, *, timeout_seconds: float = 120.0) -> None:
        self._timeout = timeout_seconds

    def download(self, signed_url: str, destination: Path) -> None:
        if not signed_url.startswith("https://"):
            raise ValueError("The API must provide an HTTPS signed audio URL.")
        with httpx.stream("GET", signed_url, timeout=self._timeout, follow_redirects=True) as response:
            response.raise_for_status()
            with destination.open("wb") as output:
                for chunk in response.iter_bytes():
                    output.write(chunk)
