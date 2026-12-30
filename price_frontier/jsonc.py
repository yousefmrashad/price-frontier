from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class _JsoncEntry:
    key: str
    value_start: int
    value_end: int


def _skip_ws_comments(text: str, i: int) -> int:
    while i < len(text):
        if text[i] in " \t\r\n":
            i += 1
        elif text.startswith("//", i):
            end = text.find("\n", i)
            i = len(text) if end == -1 else end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end == -1:
                raise ValueError("unterminated block comment in config")
            i = end + 2
        else:
            break
    return i


def _scan_string(text: str, i: int) -> int:
    """Index just past the closing quote of the string starting at i."""
    if i >= len(text) or text[i] != '"':
        raise ValueError("expected a string in config")
    i += 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
        elif text[i] == '"':
            return i + 1
        else:
            i += 1
    raise ValueError("unterminated string in config")


def _scan_compound_end(text: str, i: int) -> int:
    """Index just past the bracket matching the one at i."""
    stack: list[str] = []
    while i < len(text):
        char = text[i]
        if char == '"':
            i = _scan_string(text, i)
        elif text.startswith("//", i) or text.startswith("/*", i):
            i = _skip_ws_comments(text, i)
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
            i += 1
        elif char in "}]":
            if not stack or stack.pop() != char:
                raise ValueError("unbalanced brackets in config")
            i += 1
            if not stack:
                return i
        else:
            i += 1
    raise ValueError("unterminated object or array in config")


def _scan_value_end(text: str, i: int) -> int:
    if text[i] == '"':
        return _scan_string(text, i)
    if text[i] in "{[":
        return _scan_compound_end(text, i)
    end = i
    while end < len(text) and text[end] not in ",}]":
        end += 1
    while end > i and text[end - 1] in " \t\r\n":
        end -= 1
    return end


def _object_entries(text: str, obj_start: int) -> tuple[list[_JsoncEntry], int]:
    """Entries of the object at obj_start, plus its closing-brace index.

    Only the spans are recorded; nothing is reformatted, which is what lets
    the update below preserve comments and hand formatting elsewhere.
    """
    if obj_start >= len(text) or text[obj_start] != "{":
        raise ValueError("expected an object in config")
    entries: list[_JsoncEntry] = []
    i = obj_start + 1
    while True:
        i = _skip_ws_comments(text, i)
        if i >= len(text):
            raise ValueError("unterminated object in config")
        if text[i] == "}":
            return entries, i
        key_end = _scan_string(text, i)
        key = json.loads(text[i:key_end])
        i = _skip_ws_comments(text, key_end)
        if i >= len(text) or text[i] != ":":
            raise ValueError(f"expected ':' after {key!r} in config")
        i = _skip_ws_comments(text, i + 1)
        if i >= len(text):
            raise ValueError("unterminated object in config")
        value_end = _scan_value_end(text, i)
        entries.append(_JsoncEntry(key, i, value_end))
        i = _skip_ws_comments(text, value_end)
        if i < len(text) and text[i] == ",":
            i += 1
        elif i < len(text) and text[i] == "}":
            return entries, i
        else:
            raise ValueError("expected ',' or '}' in config object")


def _strip_jsonc(text: str) -> str:
    """JSONC -> JSON text: drop comments and trailing commas, string-aware.

    Used only to validate (and to read back a span being replaced); the file
    on disk is edited surgically so comments elsewhere survive untouched.
    """
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == '"':
            end = _scan_string(text, i)
            out.append(text[i:end])
            i = end
        elif text.startswith("//", i):
            end = text.find("\n", i)
            out.append(" ")
            i = len(text) if end == -1 else end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end == -1:
                raise ValueError("unterminated block comment in config")
            out.append(" ")
            i = end + 2
        else:
            out.append(text[i])
            i += 1
    stripped = "".join(out)
    out = []
    i = 0
    while i < len(stripped):
        if stripped[i] == '"':
            end = _scan_string(stripped, i)
            out.append(stripped[i:end])
            i = end
        elif stripped[i] == ",":
            ahead = _skip_ws_comments(stripped, i + 1)
            if ahead < len(stripped) and stripped[ahead] in "}]":
                i += 1  # trailing comma: drop it
            else:
                out.append(",")
                i += 1
        else:
            out.append(stripped[i])
            i += 1
    return "".join(out)


def _validate_opencode_config(text: str) -> None:
    try:
        parsed = json.loads(_strip_jsonc(text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"config is not valid JSONC: {exc}") from exc
    if not isinstance(parsed, dict):
        raise TypeError("config top level must be a JSON object")


def _find_entry(text: str, obj_start: int, key: str) -> _JsoncEntry | None:
    entries, _ = _object_entries(text, obj_start)
    return next((e for e in entries if e.key == key), None)


def _child_object_start(text: str, entry: _JsoncEntry, what: str) -> int:
    if text[entry.value_start] != "{":
        raise ValueError(f"config {what} must be an object")
    return entry.value_start


def _set_entry(text: str, obj_start: int, key: str, desired: Any) -> str:
    """Set one key in the object at obj_start, touching nothing else.

    A key already holding the desired value is left byte-for-byte alone:
    that is what makes a repeat update a no-op (idempotent) instead of
    churning the file's formatting on every run.
    """
    entry = _find_entry(text, obj_start, key)
    dumped = json.dumps(desired, ensure_ascii=False)
    if entry is None:
        entries, close = _object_entries(text, obj_start)
        snippet = f"{json.dumps(key, ensure_ascii=False)}: {dumped}"
        if entries:
            pos = entries[-1].value_end
            return text[:pos] + ", " + snippet + text[pos:]
        return text[: obj_start + 1] + snippet + text[close:]
    try:
        current = json.loads(_strip_jsonc(text[entry.value_start : entry.value_end]))
    except ValueError:
        current = None
    if current == desired:
        return text
    return text[: entry.value_start] + dumped + text[entry.value_end :]


def _array_items(text: str, arr_start: int) -> list[tuple[int, int]]:
    """(start, end) spans of the items in the array at arr_start."""
    if arr_start >= len(text) or text[arr_start] != "[":
        raise ValueError("expected an array in config")
    items: list[tuple[int, int]] = []
    i = arr_start + 1
    while True:
        i = _skip_ws_comments(text, i)
        if i >= len(text):
            raise ValueError("unterminated array in config")
        if text[i] == "]":
            return items
        value_end = _scan_value_end(text, i)
        items.append((i, value_end))
        i = _skip_ws_comments(text, value_end)
        if i < len(text) and text[i] == ",":
            i += 1
        elif i < len(text) and text[i] == "]":
            return items
        else:
            raise ValueError("expected ',' or ']' in config array")


def _append_array_item(text: str, arr_start: int, value: Any) -> str:
    items = _array_items(text, arr_start)
    dumped = json.dumps(value, ensure_ascii=False)
    if items:
        pos = items[-1][1]
        return text[:pos] + ", " + dumped + text[pos:]
    return text[: arr_start + 1] + dumped + text[arr_start + 1 :]
