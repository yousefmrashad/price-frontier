"""Tests for the pure functions. No network, no CLI."""

import json
from pathlib import Path
from typing import Any

import pytest

from price_frontier import (
    app,
    parse_pareto_selection,
)


class TestParseParetoSelection:
    def test_empty_is_no_selection(self):
        assert parse_pareto_selection("", 3) == []
        assert parse_pareto_selection("  ", 3) == []

    def test_comma_and_space_separated(self):
        assert parse_pareto_selection("1, 3 2", 3) == [0, 2, 1]

    def test_duplicates_keep_first_position_only(self):
        assert parse_pareto_selection("2,2,1", 3) == [1, 0]

    def test_trailing_separator_tolerated(self):
        assert parse_pareto_selection("1,", 3) == [0]

    def test_out_of_range_rejected(self):
        for bad in ("0", "4", "-1"):
            with pytest.raises(ValueError, match="out of range"):
                parse_pareto_selection(bad, 3)

    def test_non_number_rejected(self):
        with pytest.raises(ValueError, match="not a number"):
            parse_pareto_selection("1,x", 3)


class TestHelpTextLength:
    def test_all_help_fits_one_completion_line(self):
        # Typer's PowerShell completion emits one "flag:::help" line per
        # option, but Rich wraps the help at ~80 columns inside that
        # response. Longer help spills onto continuation lines, which the
        # installed PowerShell scriptblock then offers as separate bogus
        # completions (the "--update-opencode-config:::after the tables..."
        # paste seen in the shell). Keep every help string on one line;
        # details belong in the README.
        from typer.main import get_command

        command = get_command(app)
        long_help = {
            param.opts[0]: getattr(param, "help", None)
            for param in command.params
            if len(getattr(param, "help", None) or "") > 80
        }
        assert long_help == {}


class TestOutArgument:
    def _invoke(self, monkeypatch: pytest.MonkeyPatch, args: list[str]) -> Any:
        from typer.testing import CliRunner

        import price_frontier.cli as pf

        pricing = {"prompt": "0.000001", "completion": "0.000002"}
        monkeypatch.setattr(
            pf,
            "fetch_models",
            lambda *a, **k: [
                {
                    "id": "a/b",
                    "name": "B",
                    "context_length": 1000,
                    "pricing": pricing,
                }
            ],
        )
        monkeypatch.setattr(pf, "fetch_zdr_keys", lambda *a, **k: set())
        # build_provider_rows lives in rows.py now; patch where it is used.
        import price_frontier.rows as rows_pf

        monkeypatch.setattr(
            rows_pf,
            "fetch_endpoints",
            lambda *a, **k: [
                {
                    "provider_name": "X",
                    "tag": "x",
                    "model_id": "a/b",
                    "pricing": pricing,
                }
            ],
        )
        return CliRunner().invoke(app, args)

    def test_table_goes_to_out_file_not_stdout(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        out = tmp_path / "result.txt"
        result = self._invoke(monkeypatch, ["--out", str(out), "--limit", "1"])
        assert result.exit_code == 0, result.output
        assert "models matched" not in result.output
        text = out.read_text(encoding="utf-8")
        assert "models matched" in text
        assert "a/b" in text

    def test_json_goes_to_out_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        out = tmp_path / "result.json"
        result = self._invoke(
            monkeypatch, ["--json", "--out", str(out), "--limit", "1"]
        )
        assert result.exit_code == 0, result.output
        assert result.output.strip() == ""
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["count"] == 1

    def test_default_still_stdout(self, monkeypatch: pytest.MonkeyPatch):
        result = self._invoke(monkeypatch, ["--limit", "1"])
        assert result.exit_code == 0, result.output
        assert "models matched" in result.output

    def test_out_must_differ_from_plot(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        target = tmp_path / "plot.html"
        result = self._invoke(
            monkeypatch, ["--plot", str(target), "--out", str(target)]
        )
        assert result.exit_code != 0
        assert "must be different files" in result.output


class TestIncludeExclude:
    def _invoke(self, monkeypatch: pytest.MonkeyPatch, args: list[str]) -> Any:
        from typer.testing import CliRunner

        import price_frontier.cli as pf

        pricing = {"prompt": "0.000001", "completion": "0.000002"}
        monkeypatch.setattr(
            pf,
            "fetch_models",
            lambda *a, **k: [
                {
                    "id": "openai/gpt-5-mini",
                    "name": "GPT-5 Mini",
                    "context_length": 1000,
                    "pricing": pricing,
                },
                {
                    "id": "anthropic/claude-sonnet",
                    "name": "Claude Sonnet",
                    "context_length": 1000,
                    "pricing": pricing,
                },
            ],
        )
        return CliRunner().invoke(app, ["--json", "--no-providers", *args])

    def _ids(self, monkeypatch: pytest.MonkeyPatch, args: list[str]) -> list[str]:
        result = self._invoke(monkeypatch, args)
        assert result.exit_code == 0, result.output
        return [m["id"] for m in json.loads(result.output)["models"]]

    def test_exclude_matches_name_not_just_id(self, monkeypatch: pytest.MonkeyPatch):
        # "GPT-5 Mini" (with a space) appears only in the display name.
        assert self._ids(monkeypatch, ["--exclude", "GPT-5 Mini"]) == [
            "anthropic/claude-sonnet"
        ]

    def test_exclude_matches_id(self, monkeypatch: pytest.MonkeyPatch):
        assert self._ids(monkeypatch, ["--exclude", "anthropic"]) == [
            "openai/gpt-5-mini"
        ]

    def test_include_matches_name(self, monkeypatch: pytest.MonkeyPatch):
        assert self._ids(monkeypatch, ["--include", "Claude Sonnet"]) == [
            "anthropic/claude-sonnet"
        ]
