"""Tests for the pure functions. No network, no CLI."""

import json
from pathlib import Path
from typing import Any

import pytest
from helpers import _parsed, _zed_entry

from price_frontier import (
    apply_zed_update,
    resolve_zed_config,
    update_zed_config,
    zed_pins_for,
)


class TestZedPinsFor:
    def test_groups_by_model_in_typed_order_with_context_and_tools(self):
        rows = [
            {
                "id": "a/b",
                "provider_tag": "x/fp8",
                "context_length": 128000,
                "model_name": "Model B",
                "supports_tools": True,
                "supports_images": True,
                "supports_reasoning": True,
                "supported_efforts": ["high", "low"],
                "default_effort": "high",
            },
            {"id": "c/d", "provider_tag": "y", "context_length": 0},
            {
                "id": "a/b",
                "provider_tag": "z/fp4",
                "context_length": 128000,
                "model_name": "Model B",
                "supports_tools": True,
                "supports_images": True,
                "supports_reasoning": True,
                "supported_efforts": ["high", "low"],
                "default_effort": "high",
            },
        ]
        # A custom entry replaces Zed's API-fetched model wholesale, so
        # the capability fields the row carries must be emitted or Zed
        # reads the gaps as defaults (no tools, no thinking). Unknown
        # metadata is omitted, not guessed; unknown context falls back
        # to Zed's 2,000,000 catalog default so the required max_tokens
        # is always present.
        assert zed_pins_for(rows) == [
            {
                "name": "a/b",
                "display_name": "Model B",
                "max_tokens": 128000,
                "supports_tools": True,
                "supports_images": True,
                "mode": {"type": "adaptive"},
                "reasoning_effort": "high",
                "provider": {
                    "order": ["x/fp8", "z/fp4"],
                    "allow_fallbacks": False,
                },
            },
            {
                "name": "c/d",
                "display_name": "c/d",
                "max_tokens": 2000000,
                "provider": {"order": ["y"], "allow_fallbacks": False},
            },
        ]

    def test_emits_false_capabilities_when_metadata_says_so(self):
        rows = [
            {
                "id": "a/b",
                "provider_tag": "x",
                "context_length": 1000,
                "supports_tools": False,
                "supports_images": False,
                "supports_reasoning": False,
            }
        ]
        (entry,) = zed_pins_for(rows)
        assert entry["supports_tools"] is False
        assert entry["supports_images"] is False
        assert "mode" not in entry

    def test_unknown_default_effort_is_not_exported(self):
        rows = [
            {
                "id": "a/b",
                "provider_tag": "x",
                "context_length": 1000,
                "supports_reasoning": True,
                "default_effort": "bogus",
            }
        ]
        (entry,) = zed_pins_for(rows)
        assert entry["mode"] == {"type": "adaptive"}
        assert "reasoning_effort" not in entry


class TestResolveZedConfig:
    def test_explicit_wins(self):
        assert resolve_zed_config(
            "somewhere.json", "win32", "A", "X", Path("home")
        ) == Path("somewhere.json")

    def test_windows_appdata(self, tmp_path: Path):
        got = resolve_zed_config(
            None, "win32", str(tmp_path / "Roaming"), None, tmp_path
        )
        assert got == tmp_path / "Roaming" / "Zed" / "settings.json"

    def test_windows_without_appdata_falls_back_to_home(self, tmp_path: Path):
        got = resolve_zed_config(None, "win32", None, None, tmp_path / "home")
        assert (
            got == tmp_path / "home" / "AppData" / "Roaming" / "Zed" / "settings.json"
        )

    def test_macos(self, tmp_path: Path):
        got = resolve_zed_config(None, "darwin", None, None, tmp_path / "home")
        assert got == (
            tmp_path
            / "home"
            / "Library"
            / "Application Support"
            / "Zed"
            / "settings.json"
        )

    def test_linux_xdg_and_home_fallback(self, tmp_path: Path):
        assert resolve_zed_config(
            None, "linux", None, str(tmp_path / "xdg"), tmp_path / "home"
        ) == (tmp_path / "xdg" / "zed" / "settings.json")
        assert resolve_zed_config(None, "linux", None, None, tmp_path / "home") == (
            tmp_path / "home" / ".config" / "zed" / "settings.json"
        )


class TestApplyZedUpdate:
    sample = """{
      // Zed settings
      "agent": {"default_model": {"provider": "openrouter", "model": "keep-me"}},
      "language_models": {
        "open_router": {
          "api_url": "https://openrouter.ai/api/v1",
          "available_models": [
            {"name": "a/b", "display_name": "B", "max_tokens": 1000, "supports_tools": true, "provider": {"order": ["old"], "allow_fallbacks": true, "sort": "price"}},
          ],
        },
      },
    }
    """

    def _available(self, text: str) -> list[dict[str, Any]]:
        return _parsed(text)["language_models"]["open_router"]["available_models"]

    def test_updates_existing_entry_preserving_other_keys(self):
        out = apply_zed_update(self.sample, [_zed_entry("a/b", ["x/fp8"])])
        (entry,) = self._available(out)
        assert entry["provider"] == {
            "order": ["x/fp8"],
            "allow_fallbacks": False,
            "sort": "price",
        }
        assert entry["max_tokens"] == 1000
        assert entry["supports_tools"] is True
        parsed = _parsed(out)
        assert parsed["agent"]["default_model"]["model"] == "keep-me"
        assert "// Zed settings" in out

    def test_updates_display_name_and_max_tokens_on_existing_entry(self):
        entry_def = _zed_entry(
            "a/b", ["x/fp8"], display_name="Model B", max_tokens=2048
        )
        (entry,) = self._available(apply_zed_update(self.sample, [entry_def]))
        assert entry["display_name"] == "Model B"
        assert entry["max_tokens"] == 2048
        # keys the caller did not supply are left alone
        assert entry["supports_tools"] is True

    def test_sets_capability_fields_on_existing_entry(self):
        entry_def = _zed_entry(
            "a/b",
            ["x/fp8"],
            supports_tools=False,
            supports_images=True,
            mode={"type": "adaptive"},
            reasoning_effort="low",
        )
        (entry,) = self._available(apply_zed_update(self.sample, [entry_def]))
        # A supplied False overwrites a stored True; omitted fields in
        # the preset entry (display_name/max_tokens) stay untouched.
        assert entry["supports_tools"] is False
        assert entry["supports_images"] is True
        assert entry["mode"] == {"type": "adaptive"}
        assert entry["reasoning_effort"] == "low"
        assert entry["display_name"] == "B"
        # ...and the result is stable under a second apply.
        once = apply_zed_update(self.sample, [entry_def])
        assert apply_zed_update(once, [entry_def]) == once

    def test_appends_missing_entry_preserving_existing(self):
        new = _zed_entry("c/d", ["y"], max_tokens=2000)
        out = apply_zed_update(self.sample, [new])
        entries = self._available(out)
        assert [e["name"] for e in entries] == ["a/b", "c/d"]
        assert entries[0]["provider"]["order"] == ["old"]
        assert entries[1] == new

    def test_creates_branch_when_absent(self):
        out = apply_zed_update('{"agent": {}}', [_zed_entry("a/b", ["x"])])
        parsed = _parsed(out)
        assert parsed["agent"] == {}
        assert parsed["language_models"]["open_router"]["available_models"] == [
            _zed_entry("a/b", ["x"])
        ]
        # No api_url: Zed's built-in OpenRouter default already applies.
        assert "api_url" not in parsed["language_models"]["open_router"]

    def test_idempotent_byte_for_byte(self):
        entries = [_zed_entry("a/b", ["x/fp8"]), _zed_entry("c/d", ["y"])]
        once = apply_zed_update(self.sample, entries)
        assert apply_zed_update(once, entries) == once

    def test_fresh_config(self):
        out = apply_zed_update(None, [_zed_entry("a/b", ["x"])])
        parsed = json.loads(out)
        assert parsed["language_models"]["open_router"]["available_models"] == [
            _zed_entry("a/b", ["x"])
        ]
        assert "agent" not in parsed
        assert apply_zed_update(out, [_zed_entry("a/b", ["x"])]) == out

    def test_non_array_available_models_refused(self):
        text = '{"language_models": {"open_router": {"available_models": {}}}}'
        with pytest.raises(ValueError, match="must be an array"):
            apply_zed_update(text, [_zed_entry("a/b", ["x"])])

    def test_invalid_jsonc_refused(self):
        with pytest.raises(ValueError, match="not valid JSONC"):
            apply_zed_update("{oops", [_zed_entry("a/b", ["x"])])


class TestUpdateZedConfigFile:
    def test_writes_backup_once_then_noops(self, tmp_path: Path):
        config = tmp_path / "settings.json"
        original = '{\n  // c\n  "agent": {},\n}\n'
        config.write_text(original, encoding="utf-8")
        entries = [_zed_entry("a/b", ["x/y"])]

        assert update_zed_config(config, entries) is True
        assert (tmp_path / "settings.json.bak").read_text(encoding="utf-8") == original
        first = config.read_text(encoding="utf-8")
        assert (
            _parsed(first)["language_models"]["open_router"]["available_models"]
            == entries
        )

        assert update_zed_config(config, entries) is False
        assert config.read_text(encoding="utf-8") == first
        assert (tmp_path / "settings.json.bak").read_text(encoding="utf-8") == original

    def test_crlf_line_endings_preserved(self, tmp_path: Path):
        config = tmp_path / "settings.json"
        original = '{\r\n  // c\r\n  "agent": {},\r\n}\r\n'
        config.write_bytes(original.encode("utf-8"))
        entries = [_zed_entry("a/b", ["x/y"], supports_tools=True)]

        assert update_zed_config(config, entries) is True
        written = config.read_bytes()
        assert b"\r\r" not in written
        assert written.count(b"\r\n") == original.count("\r\n")
        assert (tmp_path / "settings.json.bak").read_bytes() == original.encode("utf-8")
