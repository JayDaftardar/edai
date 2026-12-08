"""Thin client for the LearnPulse API. The dashboard never touches the database directly."""

from __future__ import annotations

import os
from collections.abc import Callable

import httpx

API_URL = os.getenv("LEARNPULSE_API", "http://localhost:8010")


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


def _default_client() -> httpx.Client:
    # Loopback traffic must reach the local API directly, even with a corporate proxy configured.
    loopback = httpx.URL(API_URL).host in {"localhost", "localhost.", "127.0.0.1", "::1"}
    return httpx.Client(base_url=API_URL, timeout=15, trust_env=not loopback)


# Tests swap this for FastAPI's TestClient (an httpx.Client), so pages run against a seeded test DB.
client_factory: Callable[[], httpx.Client] = _default_client
_client: httpx.Client | None = None


def _http() -> httpx.Client:
    global _client
    if _client is None:
        _client = client_factory()
    return _client


def reset() -> None:
    global _client
    _client = None


def _send(method: str, path: str, token: str | None, params: dict | None = None, body: dict | None = None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        r = _http().request(method, path, params={k: v for k, v in (params or {}).items() if v is not None},
                            json=body, headers=headers)
    except httpx.HTTPError as e:
        raise ApiError(503, f"API unreachable at {API_URL} ({e.__class__.__name__}). "
                            "Start it: python tasks.py api") from e
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(r.status_code, str(detail))
    return r.json()


def get(path: str, token: str | None, **params) -> dict | list:
    return _send("GET", path, token, params=params)


def post(path: str, token: str | None, body: dict) -> dict:
    return _send("POST", path, token, body={k: v for k, v in body.items() if v is not None})
