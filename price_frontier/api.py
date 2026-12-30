from __future__ import annotations

import re
import threading
import urllib.parse
from typing import Any, Protocol

import requests

from .models import API_BASE, MODELS_URL, USER_AGENT
from .output import fail


class JsonResponse(Protocol):
    """Anything with raise_for_status/json, e.g. requests.Response or a fake."""

    def raise_for_status(self) -> None: ...
    def json(self) -> Any: ...


class SessionLike(Protocol):
    """Anything with requests.Session.get's shape, so tests can pass a fake."""

    def get(self, url: str, **kwargs: Any) -> JsonResponse: ...


class SessionFactory:
    """Hands out one requests.Session per thread.

    Session keeps mutable connection-pool state and is not documented as
    thread-safe, so the provider fan-out cannot share a single instance.
    """

    def __init__(self, api_key: str | None) -> None:
        self._api_key = api_key
        self._local = threading.local()

    def get(self) -> requests.Session:
        session: requests.Session | None = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(
                {"Accept": "application/json", "User-Agent": USER_AGENT}
            )
            if self._api_key:
                session.headers["Authorization"] = f"Bearer {self._api_key}"
            self._local.session = session
        return session


def _get_json(session: SessionLike, url: str, timeout: float) -> dict[str, Any]:
    resp = session.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_models(
    session: SessionLike, url: str = MODELS_URL, timeout: float = 30.0
) -> list[dict[str, Any]]:
    try:
        payload = _get_json(session, url, timeout)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        fail(f"HTTP {status} from {url}")
    except requests.RequestException as exc:
        fail(f"request to {url} failed: {exc}")
    data = payload.get("data")
    if not isinstance(data, list):
        fail(f"unexpected response from {url}: missing 'data' array")
    return data


def base_model_id(model_id: str) -> str:
    return model_id.split(":", 1)[0]


def provider_slug(provider_name: Any, tag: Any) -> str:
    """Routing slug for the provider, e.g. "openai" or "baseten".

    OpenRouter's provider preferences are configured with these slugs, and the
    endpoint tag is always "<slug>[/<qualifier>...]", so the tag is the exact
    source when present. Fall back to slugifying the display name.
    """
    raw = str(tag or "").strip()
    if raw:
        return raw.split("/", 1)[0]
    return re.sub(r"[^a-z0-9]+", "-", str(provider_name or "unknown").lower()).strip(
        "-"
    )


def endpoint_label(provider_name: Any, tag: Any) -> str:
    """Display label for one serving endpoint, exactly as configured.

    The tag is the routing tag OpenRouter accepts in provider preferences
    ("openai/flex", "baseten/fp4", "google-vertex/global/priority"), so it is
    shown verbatim rather than rebuilt from the display name. Only when a tag
    is missing does this fall back to the provider slug.
    """
    raw = str(tag or "").strip()
    return raw if raw else provider_slug(provider_name, tag)


def fetch_endpoints(
    session: SessionLike,
    model_id: str,
    base: str = API_BASE,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Endpoints for this exact id, variants included.

    ":batch", ":free", and ":tee" ids are separate offerings with their own
    endpoint listings and their own prices (a :batch endpoint costs half, a
    :tee endpoint is a different provider entirely). Querying the base id here
    reported base pricing under the variant's name and duplicated every base
    endpoint once per variant.
    """
    quoted = urllib.parse.quote(model_id, safe="/:")
    try:
        payload = _get_json(session, f"{base}/models/{quoted}/endpoints", timeout)
    except (requests.RequestException, ValueError, OSError):
        return []
    data = payload.get("data")
    if not isinstance(data, dict):
        return []
    endpoints = data.get("endpoints")
    return endpoints if isinstance(endpoints, list) else []


def zdr_key(model_id: str, provider_name: Any, tag: Any) -> tuple[str, str, str]:
    """Join key between per-model endpoints and the global ZDR endpoint list.

    Both payloads carry the same (model_id, provider_name, tag) triple. The id
    is kept verbatim because the list has separate entries for :tee endpoints;
    folding variants onto the base id would leak one variant's policy onto
    another. Tag may be absent; normalize it to "" so a missing tag still joins.
    """
    return (
        str(model_id),
        str(provider_name or "unknown"),
        str(tag or ""),
    )


def endpoint_is_zdr(
    zdr_keys: set[tuple[str, str, str]] | None,
    model_id: str,
    provider_name: Any,
    tag: Any,
) -> bool | None:
    """ZDR status for one endpoint, or None when the list is unavailable.

    An exact triple wins. Otherwise fall back to the base model id: shared
    endpoints are listed under the base id, so batch/free variants that reuse a
    provider+tag would otherwise look non-ZDR.
    """
    if zdr_keys is None:
        return None
    if zdr_key(model_id, provider_name, tag) in zdr_keys:
        return True
    base = base_model_id(str(model_id))
    if base != str(model_id):
        return zdr_key(base, provider_name, tag) in zdr_keys
    return False


def fetch_zdr_keys(
    session: SessionLike,
    base: str = API_BASE,
    timeout: float = 30.0,
) -> set[tuple[str, str, str]] | None:
    """ZDR endpoint triples, or None when the list cannot be fetched.

    None (unknown) is distinct from an empty set (no endpoint is ZDR): callers
    need the difference so a requested --retention filter can fail loudly
    instead of silently dropping every row.
    """
    try:
        payload = _get_json(session, f"{base}/endpoints/zdr", timeout)
    except (requests.RequestException, ValueError, OSError):
        return None
    data = payload.get("data")
    if not isinstance(data, list):
        return None
    keys: set[tuple[str, str, str]] = set()
    for ep in data:
        if not isinstance(ep, dict):
            continue
        keys.add(
            zdr_key(ep.get("model_id", ""), ep.get("provider_name"), ep.get("tag"))
        )
    return keys
