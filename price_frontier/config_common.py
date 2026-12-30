from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any


def _row_tag(row: dict[str, Any]) -> str:
    return str(
        row.get("provider_tag")
        or row.get("endpoint")
        or row.get("provider_slug")
        or row.get("provider_name")
        or "unknown"
    )


def provider_pins_for(
    selected: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """{model_id: [endpoint tags]} for the chosen rows, in entry order.

    Two rows for the same model at different endpoints are one pin whose
    order lists both tags, in the order entered, because a model entry can
    only carry one provider order. The top-level "model" key is never part
    of the update: the entered numbers only write these pins.
    """
    pins: dict[str, list[str]] = {}
    for row in selected:
        tag = _row_tag(row)
        tags = pins.setdefault(str(row["id"]), [])
        if tag not in tags:
            tags.append(tag)
    return pins


def _write_updated_config(path: Path, transform: Callable[[str | None], str]) -> bool:
    """Write transform(old text) to path; return False when nothing changed.

    A changed existing file is first copied to "<name>.bak". An unchanged
    one is not rewritten at all (and its .bak is not touched), so applying
    the same selection twice leaves the second run with nothing to do.
    """
    original = path.read_bytes() if path.exists() else None
    text = original.decode("utf-8") if original is not None else None
    new_text = transform(text)
    if original is not None and new_text == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    if original is not None:
        path.with_name(path.name + ".bak").write_bytes(original)
    # newline="" keeps the file's existing line endings byte-for-byte:
    # the default translation would turn CRLF into CR-CRLF on Windows.
    path.write_text(new_text, encoding="utf-8", newline="")
    return True
