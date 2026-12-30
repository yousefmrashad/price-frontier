"""Shared fakes/helpers for the split test modules."""

from __future__ import annotations

import json
from typing import Any

from price_frontier.jsonc import _strip_jsonc


class FakeResponse:
    def __init__(self, payload: Any) -> None:
        self._payload: Any = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self._payload


class FakeSession:
    def __init__(self, payload: Any = None, exc: Exception | None = None) -> None:
        self._payload: Any = payload
        self._exc: Exception | None = exc
        self.urls: list[str] = []

    def get(self, url: str, **_kwargs: Any) -> FakeResponse:
        self.urls.append(url)
        if self._exc is not None:
            raise self._exc
        return FakeResponse(self._payload)


def _parsed(text: str) -> Any:
    return json.loads(_strip_jsonc(text))


def _pin(tags: list[str]) -> dict[str, Any]:
    return {"body": {"provider": {"order": tags, "allow_fallbacks": False}}}


def _zed_entry(name: str, tags: list[str], **extra: Any) -> dict[str, Any]:
    return {
        "name": name,
        **extra,
        "provider": {"order": tags, "allow_fallbacks": False},
    }
