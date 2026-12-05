"""Private audio bucket access."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from integrations.supabase.client import SupabaseClient


class SupabaseStorage:
    def __init__(self, client: SupabaseClient, bucket: str) -> None:
        if not bucket:
            raise ValueError("A storage bucket name is required.")
        self._db = client
        self.bucket = bucket

    def download(self, object_path: str, destination: Path) -> None:
        path = f"object/{quote(self.bucket, safe='')}/{quote(object_path, safe='/')}"
        with self._db.stream_storage("GET", path) as response, destination.open("wb") as output:
            for chunk in response.iter_bytes():
                output.write(chunk)

    def is_private(self) -> bool:
        info = self._db.storage("GET", f"bucket/{quote(self.bucket, safe='')}")
        return info.get("public") is not True
