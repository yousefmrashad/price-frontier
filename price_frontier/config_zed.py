from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config_common import _row_tag, _write_updated_config
from .jsonc import (
    _append_array_item,
    _array_items,
    _child_object_start,
    _find_entry,
    _set_entry,
    _skip_ws_comments,
    _strip_jsonc,
    _validate_opencode_config,
)


def resolve_zed_config(
    explicit: str | None,
    system: str,
    appdata: str | None,
    xdg_config_home: str | None,
    home: Path,
) -> Path:
    """The Zed settings.json to update: --zed-config, else Zed's global one.

    Windows uses %APPDATA%/Zed, macOS ~/Library/Application Support/Zed,
    everything else $XDG_CONFIG_HOME/zed or ~/.config/zed. Parameters are
    passed in (rather than read from the environment here) so each branch
    is testable on any host.
    """
    if explicit:
        return Path(explicit).expanduser()
    if system == "win32":
        base = Path(appdata).expanduser() if appdata else home / "AppData" / "Roaming"
        return base / "Zed" / "settings.json"
    if system == "darwin":
        return home / "Library" / "Application Support" / "Zed" / "settings.json"
    if xdg_config_home:
        return Path(xdg_config_home).expanduser() / "zed" / "settings.json"
    return home / ".config" / "zed" / "settings.json"


def zed_pins_for(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Zed available_models entries for the chosen rows, in entry order.

    Grouped like provider_pins_for (one entry per model, tags in typed
    order). A custom available_models entry replaces the model Zed
    fetched from OpenRouter wholesale, so the entry must carry the
    fields that entry would have had or Zed reads the gaps as defaults
    (omitted supports_tools is "Tools Unsupported", omitted mode loses
    reasoning): name, a proper display_name (the model's name as
    OpenRouter lists it, falling back to the id), max_tokens (the row's
    context length, or Zed's own 2,000,000 catalog default when unknown,
    so the field Zed's settings schema requires is always present), and
    — when the row's metadata says — supports_tools, supports_images,
    and mode {"type": "adaptive"} for reasoning-capable models, mirroring
    Zed's own derivation from OpenRouter's supported_parameters and
    architecture. Fields the metadata does not say are omitted rather
    than guessed. The model's default effort is exported as
    reasoning_effort: Zed's field holds a single value, so the efforts
    list collapses to OpenRouter's default in the picker, but without
    it the entry has no effort levels at all.
    """
    entries: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for row in selected:
        model_id = str(row["id"])
        entry = by_id.get(model_id)
        if entry is None:
            context = row.get("context_length")
            max_tokens = (
                int(context)
                if isinstance(context, (int, float)) and context > 0
                else 2000000
            )
            proper_name = str(row.get("model_name") or row.get("name") or "")
            entry = {
                "name": model_id,
                "display_name": proper_name or model_id,
                "max_tokens": max_tokens,
            }
            if row.get("supports_tools") is not None:
                entry["supports_tools"] = bool(row["supports_tools"])
            if row.get("supports_images") is not None:
                entry["supports_images"] = bool(row["supports_images"])
            if row.get("supports_reasoning"):
                entry["mode"] = {"type": "adaptive"}
                effort = row.get("default_effort")
                if isinstance(effort, str) and effort.lower() in (
                    "none",
                    "minimal",
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                    "max",
                ):
                    entry["reasoning_effort"] = effort.lower()
            entry["provider"] = {"order": [], "allow_fallbacks": False}
            by_id[model_id] = entry
            entries.append(entry)
        tag = _row_tag(row)
        order = entry["provider"]["order"]
        if tag not in order:
            order.append(tag)
    return entries


def _set_zed_provider_pin(text: str, entry_def: dict[str, Any]) -> str:
    """Pin one model in language_models.open_router.available_models.

    Zed's available_models is an array matched on each entry's "name", and
    the routing preferences sit directly on the entry as "provider" (no
    "body" wrapper like OpenCode's). An existing entry keeps every other
    key; provider.order, provider.allow_fallbacks, and — when the caller
    supplies them — display_name, max_tokens, supports_tools,
    supports_images, mode, and reasoning_effort are set. Missing levels
    are created without an api_url (Zed's OpenRouter default is already
    the OpenRouter endpoint); agent.default_model is never touched.
    """
    model_id = str(entry_def["name"])
    tags = list(entry_def["provider"]["order"])
    root_start = _skip_ws_comments(text, 0)
    language_models = _find_entry(text, root_start, "language_models")
    if language_models is None:
        return _set_entry(
            text,
            root_start,
            "language_models",
            {"open_router": {"available_models": [entry_def]}},
        )
    lm_start = _child_object_start(text, language_models, '"language_models"')
    open_router = _find_entry(text, lm_start, "open_router")
    if open_router is None:
        return _set_entry(
            text, lm_start, "open_router", {"available_models": [entry_def]}
        )
    or_start = _child_object_start(text, open_router, '"language_models.open_router"')
    available = _find_entry(text, or_start, "available_models")
    if available is None:
        return _set_entry(text, or_start, "available_models", [entry_def])
    if text[available.value_start] != "[":
        raise ValueError(
            'config "language_models.open_router.available_models" must be an array'
        )
    arr_start = available.value_start
    for item_start, _item_end in _array_items(text, arr_start):
        if text[item_start] != "{":
            continue
        name_entry = _find_entry(text, item_start, "name")
        if name_entry is None:
            continue
        try:
            name_value = json.loads(
                _strip_jsonc(text[name_entry.value_start : name_entry.value_end])
            )
        except ValueError:
            continue
        if name_value != model_id:
            continue
        provider = _find_entry(text, item_start, "provider")
        if provider is None:
            text = _set_entry(text, item_start, "provider", entry_def["provider"])
        else:
            provider_start = _child_object_start(
                text, provider, f'available_models["{model_id}"].provider'
            )
            text = _set_entry(text, provider_start, "order", tags)
            # Respect the caller's allow_fallbacks (tool pins always pass
            # False; a ported entry may carry True from its source config).
            text = _set_entry(
                text,
                provider_start,
                "allow_fallbacks",
                bool(entry_def["provider"].get("allow_fallbacks", False)),
            )
        # Keep the required/label fields current when the caller supplies
        # them; item_start still points at this entry's "{" because every
        # edit above landed inside it.
        if entry_def.get("display_name"):
            text = _set_entry(
                text, item_start, "display_name", entry_def["display_name"]
            )
        if entry_def.get("max_tokens"):
            text = _set_entry(text, item_start, "max_tokens", entry_def["max_tokens"])
        # Capability fields replace the API-fetched model's wholesale, so
        # a supplied one must land even when it is False (key presence,
        # not truthiness); unsupplied ones keep the entry's existing value.
        for key in ("supports_tools", "supports_images", "mode", "reasoning_effort"):
            if key in entry_def:
                text = _set_entry(text, item_start, key, entry_def[key])
        return text
    return _append_array_item(text, arr_start, entry_def)


def apply_zed_update(text: str | None, entries: list[dict[str, Any]]) -> str:
    """New Zed settings text with each entry pinned, or `text` unchanged
    when it already matches. None/blank starts a fresh settings file.

    Only language_models.open_router.available_models provider pins are
    written; everything else (agent.default_model included) is left
    exactly as found. Edits are surgical and the result is validated as
    JSONC before it is returned, as in apply_opencode_update.
    """
    if text is None or not text.strip():
        fresh: dict[str, Any] = {
            "language_models": {"open_router": {"available_models": entries}}
        }
        return json.dumps(fresh, indent=2, ensure_ascii=False) + "\n"
    _validate_opencode_config(text)
    for entry_def in entries:
        text = _set_zed_provider_pin(text, entry_def)
    _validate_opencode_config(text)
    return text


def update_zed_config(path: Path, entries: list[dict[str, Any]]) -> bool:
    return _write_updated_config(path, lambda text: apply_zed_update(text, entries))
