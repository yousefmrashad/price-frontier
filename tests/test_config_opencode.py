"""Tests for the pure functions. No network, no CLI."""

import json
from pathlib import Path

import pytest
from helpers import _parsed, _pin

from price_frontier import (
    apply_opencode_update,
    provider_pins_for,
    resolve_opencode_config,
    update_opencode_config,
)


class TestProviderPinsFor:
    def test_groups_endpoints_per_model_in_entry_order(self):
        rows = [
            {"id": "a/b", "provider_tag": "x/fp8"},
            {"id": "c/d", "provider_tag": "y"},
            {"id": "a/b", "provider_tag": "z/fp4"},
            {"id": "a/b", "provider_tag": "x/fp8"},
        ]
        assert provider_pins_for(rows) == {
            "a/b": ["x/fp8", "z/fp4"],
            "c/d": ["y"],
        }

    def test_falls_back_to_endpoint_label_without_tag(self):
        rows = [{"id": "a/b", "provider_tag": None, "endpoint": "x/fp8"}]
        assert provider_pins_for(rows) == {"a/b": ["x/fp8"]}


class TestApplyOpencodeUpdate:
    sample = """{
      // hand-written comment
      "$schema": "https://opencode.ai/config.json",
      "model": "deepseek/keep-me",
      "providers": {
        "openrouter": {
          "models": {
            "meta/muse-ember-1.1": {"body": {"provider": {"order": ["old"], "allow_fallbacks": true, "note": 1}}},
          },
        },
      },
      "permissions": [],
    }
    """

    def test_updates_existing_pin_preserving_rest(self):
        out = apply_opencode_update(
            self.sample, {"meta/muse-ember-1.1": ["google-vertex/global/priority"]}
        )
        parsed = _parsed(out)
        provider = parsed["providers"]["openrouter"]["models"]["meta/muse-ember-1.1"][
            "body"
        ]["provider"]
        assert provider["order"] == ["google-vertex/global/priority"]
        assert provider["allow_fallbacks"] is False
        assert provider["note"] == 1
        assert parsed["model"] == "deepseek/keep-me"
        assert parsed["permissions"] == []
        assert "// hand-written comment" in out

    def test_inserts_missing_model_without_touching_existing(self):
        out = apply_opencode_update(self.sample, {"z-ai/glm": ["tenstorrent/fp8"]})
        models = _parsed(out)["providers"]["openrouter"]["models"]
        assert models["z-ai/glm"] == _pin(["tenstorrent/fp8"])
        assert models["meta/muse-ember-1.1"]["body"]["provider"]["order"] == ["old"]

    def test_idempotent_byte_for_byte(self):
        pins = {
            "meta/muse-ember-1.1": ["google-vertex/global/priority"],
            "z-ai/glm": ["tenstorrent/fp8"],
        }
        once = apply_opencode_update(self.sample, pins)
        assert apply_opencode_update(once, pins) == once

    def test_fresh_config_has_pins_and_no_model_key(self):
        out = apply_opencode_update(None, {"a/b": ["x"]})
        parsed = json.loads(out)
        assert parsed["providers"]["openrouter"]["models"]["a/b"] == _pin(["x"])
        assert "model" not in parsed
        assert apply_opencode_update(out, {"a/b": ["x"]}) == out

    def test_creates_providers_block_when_absent(self):
        out = apply_opencode_update('{"$schema": "x"}', {"a/b": ["x"]})
        assert _parsed(out)["providers"]["openrouter"]["models"]["a/b"] == _pin(["x"])
        assert apply_opencode_update(out, {"a/b": ["x"]}) == out

    def test_partial_existing_entry_keeps_other_keys(self):
        text = '{"providers": {"openrouter": {"models": {"a/b": {"name": "B"}}}}}'
        models = _parsed(apply_opencode_update(text, {"a/b": ["x"]}))["providers"][
            "openrouter"
        ]["models"]
        assert models["a/b"]["name"] == "B"
        assert models["a/b"]["body"] == _pin(["x"])["body"]

    def test_legacy_provider_shape_refused(self):
        with pytest.raises(ValueError, match="legacy"):
            apply_opencode_update('{"provider": {"openrouter": {}}}', {"a/b": ["x"]})

    def test_invalid_jsonc_refused(self):
        with pytest.raises(ValueError, match="not valid JSONC"):
            apply_opencode_update("{oops", {"a/b": ["x"]})

    def test_non_object_top_level_refused(self):
        with pytest.raises(TypeError):
            apply_opencode_update("[]", {"a/b": ["x"]})


class TestUpdateOpencodeConfigFile:
    def test_writes_backup_once_then_noops(self, tmp_path: Path):
        config = tmp_path / "opencode.jsonc"
        original = '{\n  // c\n  "model": "keep-me",\n}\n'
        config.write_text(original, encoding="utf-8")
        pins = {"a/b": ["x/y"]}

        assert update_opencode_config(config, pins) is True
        assert (tmp_path / "opencode.jsonc.bak").read_text(encoding="utf-8") == original
        first = config.read_text(encoding="utf-8")
        parsed = _parsed(first)
        assert parsed["model"] == "keep-me"
        assert parsed["providers"]["openrouter"]["models"]["a/b"] == _pin(["x/y"])

        assert update_opencode_config(config, pins) is False
        assert config.read_text(encoding="utf-8") == first
        # second (no-op) run must not clobber the backup of the original
        assert (tmp_path / "opencode.jsonc.bak").read_text(encoding="utf-8") == original

    def test_creates_missing_file_and_parents(self, tmp_path: Path):
        config = tmp_path / "sub" / "opencode.jsonc"
        assert update_opencode_config(config, {"a/b": ["x"]}) is True
        assert not (tmp_path / "sub" / "opencode.jsonc.bak").exists()
        assert json.loads(config.read_text(encoding="utf-8"))["providers"][
            "openrouter"
        ]["models"]["a/b"] == _pin(["x"])


class TestResolveOpencodeConfig:
    def test_explicit_wins(self, tmp_path: Path):
        assert resolve_opencode_config("somewhere.jsonc", "xdg", tmp_path) == Path(
            "somewhere.jsonc"
        )

    def test_xdg_default_is_jsonc(self, tmp_path: Path):
        got = resolve_opencode_config(None, str(tmp_path / "xdg"), tmp_path / "home")
        assert got == tmp_path / "xdg" / "opencode" / "opencode.jsonc"

    def test_existing_plain_json_wins_over_new_jsonc(self, tmp_path: Path):
        base = tmp_path / "xdg" / "opencode"
        base.mkdir(parents=True)
        (base / "opencode.json").write_text("{}", encoding="utf-8")
        assert resolve_opencode_config(None, str(tmp_path / "xdg"), tmp_path) == (
            base / "opencode.json"
        )

    def test_home_fallback_without_xdg(self, tmp_path: Path):
        got = resolve_opencode_config(None, None, tmp_path / "home")
        assert got == tmp_path / "home" / ".config" / "opencode" / "opencode.jsonc"
