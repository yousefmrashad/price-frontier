from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config_common import _write_updated_config
from .jsonc import (
    _child_object_start,
    _find_entry,
    _set_entry,
    _skip_ws_comments,
    _validate_opencode_config,
)

OPENCODE_SCHEMA = "https://opencode.ai/config.json"


OPENCODE_SCHEMA = "https://opencode.ai/config.json"


def resolve_opencode_config(
    explicit: str | None, xdg_config_home: str | None, home: Path
) -> Path:
    """The opencode.jsonc to update: --opencode-config, else the global config.

    Global means $XDG_CONFIG_HOME/opencode when XDG is set, else
    ~/.config/opencode. An existing opencode.json wins over inventing a
    sibling opencode.jsonc, so a JSON (not C) install is edited in place.
    """
    if explicit:
        return Path(explicit).expanduser()
    if xdg_config_home:
        base = Path(xdg_config_home).expanduser() / "opencode"
    else:
        base = home / ".config" / "opencode"
    jsonc = base / "opencode.jsonc"
    if jsonc.exists():
        return jsonc
    plain = base / "opencode.json"
    return plain if plain.exists() else jsonc


def _pin_entry(tags: list[str]) -> dict[str, Any]:
    return {"body": {"provider": {"order": list(tags), "allow_fallbacks": False}}}


def _set_provider_pin(text: str, model_id: str, tags: list[str]) -> str:
    """Pin providers.openrouter.models[model_id] to the given endpoint tags.

    Creates whichever of providers/openrouter/models/model the config is
    missing and preserves any other keys already on those objects. The
    legacy top-level "provider" shape is refused rather than guessed at:
    writing a second, parallel providers block next to it could silently
    change which one OpenCode honours.
    """
    root_start = _skip_ws_comments(text, 0)
    providers = _find_entry(text, root_start, "providers")
    if providers is None:
        if _find_entry(text, root_start, "provider") is not None:
            raise ValueError(
                'config uses the legacy top-level "provider" shape; migrate it '
                'to "providers" (OpenCode V2) before updating it here'
            )
        return _set_entry(
            text,
            root_start,
            "providers",
            {"openrouter": {"models": {model_id: _pin_entry(tags)}}},
        )
    providers_start = _child_object_start(text, providers, '"providers"')
    openrouter = _find_entry(text, providers_start, "openrouter")
    if openrouter is None:
        return _set_entry(
            text,
            providers_start,
            "openrouter",
            {"models": {model_id: _pin_entry(tags)}},
        )
    openrouter_start = _child_object_start(text, openrouter, '"providers.openrouter"')
    models = _find_entry(text, openrouter_start, "models")
    if models is None:
        return _set_entry(
            text, openrouter_start, "models", {model_id: _pin_entry(tags)}
        )
    models_start = _child_object_start(text, models, '"providers.openrouter.models"')
    model_entry = _find_entry(text, models_start, model_id)
    if model_entry is None:
        return _set_entry(text, models_start, model_id, _pin_entry(tags))
    model_start = _child_object_start(text, model_entry, f'models["{model_id}"]')
    body = _find_entry(text, model_start, "body")
    if body is None:
        return _set_entry(text, model_start, "body", _pin_entry(tags)["body"])
    body_start = _child_object_start(text, body, f'models["{model_id}"].body')
    provider = _find_entry(text, body_start, "provider")
    if provider is None:
        return _set_entry(
            text, body_start, "provider", _pin_entry(tags)["body"]["provider"]
        )
    provider_start = _child_object_start(
        text, provider, f'models["{model_id}"].body.provider'
    )
    text = _set_entry(text, provider_start, "order", list(tags))
    return _set_entry(text, provider_start, "allow_fallbacks", False)


def apply_opencode_update(text: str | None, pins: dict[str, list[str]]) -> str:
    """New config text with each model pinned, or `text` unchanged when it
    already matches. None/blank starts a fresh config.

    Only providers.openrouter.models pins are written; the top-level
    "model" key is left exactly as found. Edits are surgical (see
    _set_entry), so comments and unrelated keys survive; the result is
    validated as JSONC before it is returned, so a malformed edit can
    never reach disk.
    """
    if text is None or not text.strip():
        fresh: dict[str, Any] = {
            "$schema": OPENCODE_SCHEMA,
            "providers": {
                "openrouter": {
                    "models": {mid: _pin_entry(tags) for mid, tags in pins.items()}
                }
            },
        }
        return json.dumps(fresh, indent=2, ensure_ascii=False) + "\n"
    _validate_opencode_config(text)
    for model_id, tags in pins.items():
        text = _set_provider_pin(text, model_id, tags)
    _validate_opencode_config(text)
    return text


def update_opencode_config(path: Path, pins: dict[str, list[str]]) -> bool:
    return _write_updated_config(path, lambda text: apply_opencode_update(text, pins))
