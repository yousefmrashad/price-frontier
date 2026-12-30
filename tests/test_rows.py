"""Tests for the pure functions. No network, no CLI."""

from typing import Any

import pytest

from price_frontier import (
    Retention,
    SessionFactory,
    Settings,
    build_provider_rows,
    hover_text,
)


class TestBuildProviderRowsZdr:
    def _model(self) -> dict[str, Any]:
        return {
            "id": "openai/gpt-5-mini",
            "intelligence_index": 50.0,
            "context_length": 1000,
            "blended_per_mtok": 1.0,
        }

    def _endpoint(self, **overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "provider_name": "OpenAI",
            "tag": "openai",
            "model_id": "openai/gpt-5-mini",
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        }
        return {**base, **overrides}

    def _cfg(
        self,
        monkeypatch: pytest.MonkeyPatch,
        endpoint: dict[str, Any],
        zdr_keys: set[tuple[str, str, str]] | None,
    ) -> Settings:
        import price_frontier.rows as pf

        def fake_fetch(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return [endpoint]

        monkeypatch.setattr(pf, "fetch_endpoints", fake_fetch)
        return Settings(
            api_base="https://x.test",
            timeout=5.0,
            cache_hit_rate=0.0,
            output_ratio=0.0,
            cache_reads_per_write=0.0,
            provider_workers=1,
            sessions=SessionFactory(None),
            zdr_keys=zdr_keys,
        )

    def test_marks_zdr_true_when_listed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rows = build_provider_rows(
            [self._model()],
            self._cfg(
                monkeypatch,
                self._endpoint(),
                {("openai/gpt-5-mini", "OpenAI", "openai")},
            ),
        )
        assert rows[0]["zdr"] is True

    def test_marks_zdr_false_when_absent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rows = build_provider_rows(
            [self._model()], self._cfg(monkeypatch, self._endpoint(), set())
        )
        assert rows[0]["zdr"] is False

    def test_marks_zdr_none_when_list_unreachable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = build_provider_rows(
            [self._model()], self._cfg(monkeypatch, self._endpoint(), None)
        )
        assert rows[0]["zdr"] is None

    def test_endpoint_label_and_tag_stored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = build_provider_rows(
            [self._model()],
            self._cfg(
                monkeypatch,
                self._endpoint(provider_name="OpenAI", tag="openai/flex"),
                set(),
            ),
        )
        assert rows[0]["endpoint"] == "openai/flex"
        assert rows[0]["provider_tag"] == "openai/flex"
        assert rows[0]["provider_slug"] == "openai"

    def test_uptime_percent_scale_normalized_to_fraction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = build_provider_rows(
            [self._model()],
            self._cfg(monkeypatch, self._endpoint(uptime_last_30m=100), set()),
        )
        assert rows[0]["uptime"] == pytest.approx(1.0)

    def test_throughput_p50_comes_from_the_p50_percentile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        endpoint = self._endpoint(
            throughput_last_30m={"p50": 12.0, "p75": 40.0, "p99": 90.0}
        )
        rows = build_provider_rows(
            [self._model()], self._cfg(monkeypatch, endpoint, set())
        )
        assert rows[0]["throughput_p50"] == pytest.approx(12.0)
        # The mean is still carried for --tps avg.
        assert rows[0]["throughput_avg"] == pytest.approx((12 + 40 + 90) / 3)

    def test_uptime_fraction_scale_left_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = build_provider_rows(
            [self._model()],
            self._cfg(monkeypatch, self._endpoint(uptime_last_30m=0.997), set()),
        )
        assert rows[0]["uptime"] == pytest.approx(0.997)

    def test_hover_shows_endpoint_label(self) -> None:
        base: dict[str, Any] = {
            "id": "m",
            "provider_name": "OpenAI",
            "endpoint": "OpenAI/flex",
            "intelligence_index": 40.0,
            "context_length": 1000,
            "provider_blended_per_mtok": 1.0,
            "model_blended_per_mtok": 2.0,
            "delta_vs_model": -1.0,
            "throughput_p50": 10.0,
            "throughput_percentiles": {},
        }
        assert "endpoint: OpenAI/flex" in hover_text({**base, "zdr": None})

    def test_hover_renders_full_uptime_as_100_percent(self) -> None:
        base: dict[str, Any] = {
            "id": "m",
            "provider_name": "P",
            "intelligence_index": 40.0,
            "context_length": 1000,
            "provider_blended_per_mtok": 1.0,
            "model_blended_per_mtok": 2.0,
            "delta_vs_model": -1.0,
            "throughput_p50": 10.0,
            "throughput_percentiles": {},
            "uptime": 1.0,
            "latency": None,
        }
        assert "uptime 30m: 100.0%" in hover_text(base)

    def test_hover_falls_back_to_provider_without_endpoint(self) -> None:
        base: dict[str, Any] = {
            "id": "m",
            "provider_name": "P",
            "intelligence_index": 40.0,
            "context_length": 1000,
            "provider_blended_per_mtok": 1.0,
            "model_blended_per_mtok": 2.0,
            "delta_vs_model": -1.0,
            "throughput_p50": 10.0,
            "throughput_percentiles": {},
        }
        assert "endpoint: P" in hover_text({**base, "zdr": None})

    def test_retention_enum_values(self):
        assert {r.value for r in Retention} == {"all", "zdr", "non-zdr"}
