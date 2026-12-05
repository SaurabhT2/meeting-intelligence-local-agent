"""One authenticated HTTP connection pool for a Supabase project (PostgREST + Storage)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_REST_PREFIX = "/rest/v1"
_STORAGE_PREFIX = "/storage/v1"


class SupabaseClient:
    """Thin transport; repositories own all table/RPC knowledge."""

    def __init__(
        self,
        url: str,
        service_role_key: str,
        *,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not url or not service_role_key:
            raise ValueError("Supabase URL and service-role key are required.")
        headers = {"apikey": service_role_key, "Authorization": f"Bearer {service_role_key}"}
        self._http = client or httpx.Client(
            base_url=url.rstrip("/"), headers=headers, timeout=timeout
        )
        if client is not None:
            self._http.headers.update(headers)

    def rest(self, method: str, path: str, **kwargs: Any) -> Any:
        return self._json(_REST_PREFIX, method, path, **kwargs)

    def rpc(self, function: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Call a PostgREST function; always returns a (possibly empty) list of rows."""
        rows = self.rest("POST", f"rpc/{function}", json=payload)
        if not rows:
            return []
        return [rows] if isinstance(rows, dict) else rows

    def storage(self, method: str, path: str, **kwargs: Any) -> Any:
        return self._json(_STORAGE_PREFIX, method, path, **kwargs)

    @contextmanager
    def stream_storage(self, method: str, path: str, **kwargs: Any) -> Iterator[httpx.Response]:
        with self._http.stream(method, f"{_STORAGE_PREFIX}/{path.lstrip('/')}", **kwargs) as resp:
            if resp.is_error:
                resp.read()
            self._raise_for_status(resp)
            yield resp

    def close(self) -> None:
        self._http.close()

    def _json(self, prefix: str, method: str, path: str, **kwargs: Any) -> Any:
        response = self._http.request(method, f"{prefix}/{path.lstrip('/')}", **kwargs)
        self._raise_for_status(response)
        return response.json() if response.content else None

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        if response.is_error:
            logger.warning(
                "Supabase %s %s -> %s: %s",
                response.request.method,
                response.request.url.path,
                response.status_code,
                response.text[:500],
            )
        response.raise_for_status()
