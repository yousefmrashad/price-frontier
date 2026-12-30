"""Tests for the pure functions. No network, no CLI."""

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from price_frontier import (
    PERCENTILE_KEYS,
    Retention,
    SessionFactory,
    Settings,
    _strip_jsonc,
    app,
    apply_opencode_update,
    apply_zed_update,
    base_model_id,
    blended_per_mtok,
    build_provider_rows,
    cap_blended,
    endpoint_is_zdr,
    endpoint_label,
    fetch_endpoints,
    fetch_zdr_keys,
    hover_text,
    inject_plot_search,
    intelligence_index,
    pareto_offer_rows,
    pareto_points,
    parse_pareto_selection,
    parse_percentile,
    plot_path,
    plot_points,
    primary_throughput,
    provider_pins_for,
    provider_slug,
    resolve_opencode_config,
    resolve_zed_config,
    retention_label,
    retention_mark,
    throughput_percentiles,
    to_float,
    update_opencode_config,
    update_zed_config,
    zdr_key,
    zed_pins_for,
)


class TestToFloat:
    def test_numeric_strings_and_floats(self):
        assert to_float("1.5") == 1.5
        assert to_float(2) == 2.0

    def test_rejects_none_bool_and_junk(self):
        assert to_float(None) is None
        assert to_float(True) is None
        assert to_float("not a number") is None
        assert to_float([]) is None

    def test_blank_string_is_none(self):
        assert to_float("") is None


class TestBaseModelId:
    def test_strips_variant_suffix(self):
        assert base_model_id("openai/gpt-5.5:free") == "openai/gpt-5.5"

    def test_no_suffix_is_identity(self):
        assert base_model_id("openai/gpt-5.5") == "openai/gpt-5.5"

    def test_only_splits_on_first_colon(self):
        assert base_model_id("a:b:c") == "a"


class TestIntelligenceIndex:
    def test_finds_top_level_score(self):
        assert intelligence_index({"intelligence_index": 42.0}) == 42.0

    def test_normalizes_hyphens_and_case(self):
        assert intelligence_index({"Intelligence-Index": 7}) == 7.0

    def test_finds_nested_score(self):
        model = {"a": {"b": [{"artificial_analysis": {"intelligence_index": 55}}]}}
        assert intelligence_index(model) == 55.0

    def test_absent_returns_none(self):
        assert intelligence_index({"pricing": {"prompt": "1"}}) is None

    def test_non_numeric_returns_none(self):
        assert intelligence_index({"intelligence_index": "n/a"}) is None

    def test_cycle_does_not_hang(self):
        node: dict[str, Any] = {"intelligence_index": 3.0}
        node["self"] = node
        assert intelligence_index(node) == 3.0

    def test_requires_both_words(self):
        assert intelligence_index({"intelligence": 10}) is None
        assert intelligence_index({"index": 10}) is None


class TestBlendedPerMtok:
    pricing: ClassVar[dict[str, str]] = {
        "prompt": "0.000003",
        "completion": "0.000015",
    }

    def test_missing_pricing_is_none(self):
        blended, prices = blended_per_mtok(None, 0.85, 0.01, 0.0)
        assert blended is None
        assert prices["cache_read_priced"] is False

    def test_partial_pricing_is_none(self):
        assert blended_per_mtok({"prompt": "1"}, 0.85, 0.01, 0.0)[0] is None

    def test_falls_back_to_prompt_when_no_cache_price(self):
        blended, prices = blended_per_mtok(self.pricing, 0.85, 0.01, 0.0)
        # every input token at prompt, plus 1% of them at completion
        assert blended == pytest.approx(0.85 * 3 + 0.15 * 3 + 0.01 * 15)
        assert prices["cache_read_priced"] is False

    def test_uses_cache_read_when_priced(self):
        prices_in = {**self.pricing, "input_cache_read": "0.000001"}
        _, prices = blended_per_mtok(prices_in, 0.85, 0.01, 0.0)
        assert prices["cache_read_priced"] is True
        assert prices["cache_read"] == pytest.approx(1.0)

    def test_cache_write_share_split(self):
        prices_in = {
            **self.pricing,
            "input_cache_read": "0.000001",
            "input_cache_write": "0.000004",
        }
        blended, _ = blended_per_mtok(prices_in, 0.5, 0.0, 0.5)
        # 0.5 hit at 1, 0.5 uncached split evenly between write(4) and prompt(3)
        assert blended == pytest.approx(0.5 * 1 + 0.25 * 4 + 0.25 * 3)

    def test_write_share_is_clamped_to_uncached_share(self):
        prices_in = {**self.pricing, "input_cache_write": "0.000009"}
        blended, _ = blended_per_mtok(prices_in, 0.8, 0.0, 5.0)
        # write_share is a fraction of the uncached tokens, so it clamps to 0.2:
        # 0.8 at prompt(3), and the 0.2 uncached split 0.2/0.8 -> 0.04 write(9) + 0.16 prompt
        assert blended == pytest.approx(0.8 * 3 + 0.04 * 9 + 0.16 * 3)

    def test_negative_write_share_clamped_to_zero(self):
        _, prices = blended_per_mtok(self.pricing, 0.5, 0.0, -1.0)
        assert prices["prompt"] == pytest.approx(3.0)

    def test_zero_output_ratio_excludes_completion(self):
        with_out, without = (
            blended_per_mtok(self.pricing, 0.0, 0.01, 0.0)[0],
            blended_per_mtok(self.pricing, 0.0, 0.0, 0.0)[0],
        )
        assert with_out != without


class TestThroughputPercentiles:
    def test_absent_returns_empty(self):
        assert throughput_percentiles({}) == {}

    def test_explicit_null_returns_empty(self):
        assert throughput_percentiles({"throughput_last_30m": None}) == {}

    def test_dict_shape_with_p_keys(self):
        endpoint = {"throughput_last_30m": {"p50": 10, "p99": 100}}
        assert throughput_percentiles(endpoint) == {50: 10, 99: 100}

    def test_dict_shape_with_bare_percentile_keys(self):
        endpoint = {"throughput_last_30m": {"50": 10, "95": 90}}
        assert throughput_percentiles(endpoint) == {50: 10, 95: 90}

    def test_prefers_30m_over_1h(self):
        endpoint = {
            "throughput_last_1h": {"p50": 1},
            "throughput_last_30m": {"p50": 2},
        }
        assert throughput_percentiles(endpoint) == {50: 2}

    def test_falls_back_to_longer_window(self):
        endpoint = {"throughput_last_24h": {"p75": 5}}
        assert throughput_percentiles(endpoint) == {75: 5}

    def test_list_shape(self):
        endpoint = {"throughput_last_1h": [{"percentile": "p50", "value": 12.5}]}
        assert throughput_percentiles(endpoint) == {50: 12.5}

    def test_list_shape_alt_field_names(self):
        endpoint = {"throughput_last_1h": [{"p": 90, "tokens_per_second": 42}]}
        assert throughput_percentiles(endpoint) == {90: 42}

    def test_list_entries_missing_value_dropped(self):
        endpoint = {"throughput_last_1h": [{"percentile": "p50"}]}
        assert throughput_percentiles(endpoint) == {}

    def test_non_dict_entries_ignored(self):
        endpoint = {"throughput_last_1h": ["junk", 7, {"p": 50, "value": 1}]}
        assert throughput_percentiles(endpoint) == {50: 1}

    def test_empty_dict_yields_empty(self):
        assert throughput_percentiles({"throughput_last_30m": {}}) == {}

    def test_unparseable_values_skipped(self):
        endpoint = {"throughput_last_30m": {"p50": "fast"}}
        assert throughput_percentiles(endpoint) == {}

    def test_zero_is_preserved(self):
        # 0 is falsy upstream but a real reading, so it must survive to_float
        endpoint = {"throughput_last_6h": {"p50": 0}}
        assert throughput_percentiles(endpoint) == {50: 0.0}


class TestPlotPoints:
    def row(self, **overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "throughput_p50": 100.0,
            "intelligence_index": 40.0,
            "provider_blended_per_mtok": 5.0,
        }
        return {**base, **overrides}

    def test_keeps_complete_rows(self):
        assert len(plot_points([self.row()])) == 1

    def test_drops_rows_without_throughput(self):
        assert plot_points([self.row(throughput_p50=None)]) == []

    def test_drops_rows_without_intelligence(self):
        assert plot_points([self.row(intelligence_index=None)]) == []

    def test_keeps_zero_price_and_zero_tps(self):
        point = self.row(provider_blended_per_mtok=0.0, throughput_p50=0.0)
        assert plot_points([point]) == [point]


def test_percentile_keys_match_display_order():
    assert PERCENTILE_KEYS == (50, 75, 90, 95, 99)


class TestParsePercentile:
    def test_accepts_bare_number(self):
        assert parse_percentile(50) == 50
        assert parse_percentile("50") == 50

    def test_accepts_p_prefixed(self):
        assert parse_percentile("p50") == 50
        assert parse_percentile("P99") == 99

    def test_accepts_percent_sign(self):
        assert parse_percentile("95%") == 95

    def test_tolerates_surrounding_space(self):
        assert parse_percentile(" p75 ") == 75

    def test_rejects_unparseable(self):
        assert parse_percentile("median") is None
        assert parse_percentile(None) is None


class TestHoverText:
    def row(self, **overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "id": "openai/gpt-6-astra",
            "provider_name": "OpenAI",
            "quantization": "fp8",
            "intelligence_index": 48.0,
            "context_length": 1050000,
            "provider_blended_per_mtok": 1.5,
            "model_blended_per_mtok": 3.0,
            "delta_vs_model": -1.5,
            "throughput_p50": 230.4,
            "throughput_percentiles": {50: 210.0, 95: 280.0},
            "uptime": 0.997,
            "latency": 0.42,
        }
        return {**base, **overrides}

    def test_always_identifies_model_and_provider(self):
        text = hover_text(self.row())
        assert "openai/gpt-6-astra" in text
        assert "OpenAI" in text

    def test_includes_prices_and_percentiles(self):
        text = hover_text(self.row())
        assert "$1.500/Mtok" in text
        assert "$-1.500" in text
        assert "210/280" in text

    def test_omits_unknown_quantization(self):
        assert "quantization" not in hover_text(self.row(quantization="unknown"))

    def test_omits_absent_uptime_and_latency(self):
        text = hover_text(self.row(uptime=None, latency=None))
        assert "uptime" not in text
        assert "latency" not in text

    def test_omits_percentile_line_when_empty(self):
        text = hover_text(self.row(throughput_percentiles={}))
        assert "p50/75" not in text


class TestPrimaryThroughput:
    def test_prefers_p50_over_the_mean(self):
        pcts = {50: 10.0, 75: 50.0, 90: 100.0, 99: 400.0}
        assert primary_throughput(pcts) == 10.0

    def test_falls_back_to_mean_without_p50(self):
        assert primary_throughput({75: 20.0, 90: 40.0}) == pytest.approx(30.0)

    def test_empty_is_none(self):
        assert primary_throughput({}) is None

    def test_zero_is_preserved(self):
        assert primary_throughput({50: 0.0, 75: 5.0}) == 0.0


class TestParetoPoints:
    def _row(
        self, tps: float, price: float, intelligence: float = 40.0
    ) -> dict[str, Any]:
        return {
            "throughput_p50": tps,
            "provider_blended_per_mtok": price,
            "intelligence_index": intelligence,
        }

    def test_drops_dominated_points(self):
        slow_cheap = self._row(10, 1.0)
        fast_cheap = self._row(20, 1.0)
        slow_expensive = self._row(10, 5.0)
        assert pareto_points([slow_cheap, fast_cheap, slow_expensive]) == [fast_cheap]

    def test_keeps_tradeoff_points(self):
        slow_cheap = self._row(10, 1.0)
        fast_pricey = self._row(100, 9.0)
        assert pareto_points([slow_cheap, fast_pricey]) == [slow_cheap, fast_pricey]

    def test_ties_are_all_kept(self):
        a, b = self._row(10, 1.0), self._row(10, 1.0)
        assert pareto_points([a, b]) == [a, b]

    def test_fast_cheap_low_intelligence_does_not_dominate_smart(self):
        slow_smart = self._row(10, 5.0, 60.0)
        fast_cheap_dumb = self._row(100, 1.0, 20.0)
        assert pareto_points([slow_smart, fast_cheap_dumb]) == [
            slow_smart,
            fast_cheap_dumb,
        ]

    def test_faster_cheaper_smarter_dominates(self):
        worse = self._row(10, 5.0, 20.0)
        better = self._row(100, 1.0, 60.0)
        assert pareto_points([worse, better]) == [better]

    def test_smarter_dominates_at_equal_speed_and_price(self):
        dumb = self._row(50, 1.0, 20.0)
        smart = self._row(50, 1.0, 60.0)
        assert pareto_points([dumb, smart]) == [smart]

    def test_rows_without_throughput_are_ignored(self):
        complete = self._row(10, 1.0)
        incomplete = {**self._row(50, 0.5), "throughput_p50": None}
        assert pareto_points([complete, incomplete]) == [complete]

    def test_empty_input(self):
        assert pareto_points([]) == []


class TestCapBlended:
    def _row(self, price: float) -> dict[str, float]:
        return {"provider_blended_per_mtok": price}

    def test_none_keeps_every_row(self):
        rows = [self._row(0.01), self._row(99.0)]
        assert cap_blended(rows, None) == rows

    def test_drops_rows_above_cap(self):
        rows = [self._row(0.05), self._row(19.167)]
        assert cap_blended(rows, 1.0) == [rows[0]]

    def test_keeps_row_exactly_at_cap(self):
        row = self._row(1.0)
        assert cap_blended([row], 1.0) == [row]

    def test_all_above_cap_returns_empty(self):
        assert cap_blended([self._row(50.0)], 1.0) == []


class TestInjectPlotSearch:
    def test_panel_sits_before_plot_and_script_before_body(self, tmp_path):
        page = tmp_path / "plot.html"
        page.write_text('<html><body><div id="pf-plot"></div></body></html>')
        inject_plot_search(str(page))
        html = page.read_text()
        assert html.index('id="pf-panel"') < html.index('id="pf-plot"')
        assert 'id="pf-search"' in html
        assert html.index("Plotly.restyle") < html.index("</body>")

    def test_filter_removes_points_instead_of_only_shrinking(self, tmp_path):
        # With hoverdistance=-1 a zero-size marker still answers hover, so the
        # filter has to drop x/y/text, not just the marker size.
        page = tmp_path / "plot.html"
        page.write_text('<html><body><div id="pf-plot"></div></body></html>')
        inject_plot_search(str(page))
        script = page.read_text()
        assert "x: [keep.map(" in script
        assert "y: [keep.map(" in script
        assert "text: [keep.map(" in script

    def test_axis_ranges_are_restored_after_filtering(self, tmp_path):
        # Restyling a subset makes plotly autoscale, which would move every
        # point still shown, so the on-screen range is replayed afterwards.
        page = tmp_path / "plot.html"
        page.write_text('<html><body><div id="pf-plot"></div></body></html>')
        inject_plot_search(str(page))
        script = page.read_text()
        assert '"xaxis.range": here.x' in script
        assert '"yaxis.range": here.y' in script
        assert '"xaxis.autorange": false' in script

    def test_clicking_a_point_pins_a_selectable_tooltip(self, tmp_path):
        page = tmp_path / "plot.html"
        page.write_text('<html><body><div id="pf-plot"></div></body></html>')
        inject_plot_search(str(page))
        script = page.read_text()
        assert "plotly_click" in script
        assert "user-select:text" in script

    def test_pin_disables_hover_and_crosshair_until_unpinned(self, tmp_path):
        page = tmp_path / "plot.html"
        page.write_text('<html><body><div id="pf-plot"></div></body></html>')
        inject_plot_search(str(page))
        script = page.read_text()
        assert "hovermode: false" in script
        assert "spikedistance: -1" in script
        assert "xaxis.showspikes" in script
        assert "yaxis.showspikes" in script
        assert 'hovermode: "closest"' in script
        assert "Escape" in script

    def test_leaves_page_without_plot_div_untouched(self, tmp_path):
        page = tmp_path / "plot.html"
        original = "<html><body><p>no chart</p></body></html>"
        page.write_text(original)
        inject_plot_search(str(page))
        assert page.read_text() == original


class TestPlotPath:
    def test_appends_html_when_no_suffix(self):
        assert plot_path("chart") == "chart.html"

    def test_respects_explicit_suffix(self):
        assert plot_path("chart.png") == "chart.png"

    def test_dotted_name_is_not_treated_as_suffixless(self):
        assert plot_path("plot.v2") == "plot.v2"

    def test_handles_directory_prefix(self):
        assert plot_path("out/chart") == "out/chart.html"


class TestZdrKey:
    def test_keeps_variant_suffix(self):
        # The list has separate :tee entries, so variants must not collapse.
        assert zdr_key("openai/gpt-6:tee", "OpenAI", "openai") == (
            "openai/gpt-6:tee",
            "OpenAI",
            "openai",
        )

    def test_missing_tag_normalizes_to_empty(self):
        assert zdr_key("m", "P", None)[2] == ""
        assert zdr_key("m", "P", "")[2] == ""

    def test_missing_provider_normalizes_to_unknown(self):
        assert zdr_key("m", None, "t")[1] == "unknown"


class TestEndpointIsZdr:
    keys: ClassVar[set[tuple[str, str, str]]] = {
        ("z-ai/glm-5.3-flash", "Near AI", "near-ai/fp8"),
        ("z-ai/glm-5.3-flash:tee", "Near AI", "near-ai/fp8"),
    }

    def test_unavailable_list_is_unknown(self):
        assert endpoint_is_zdr(None, "m", "P", "t") is None

    def test_exact_triple_matches(self):
        assert (
            endpoint_is_zdr(
                self.keys, "z-ai/glm-5.3-flash:tee", "Near AI", "near-ai/fp8"
            )
            is True
        )

    def test_variant_falls_back_to_base_entry(self):
        keys = {("openai/gpt-6.2-astra", "OpenAI", "openai")}
        assert (
            endpoint_is_zdr(keys, "openai/gpt-6.2-astra:batch", "OpenAI", "openai")
            is True
        )

    def test_unlisted_is_false(self):
        assert endpoint_is_zdr(set(), "m", "P", "t") is False
        assert endpoint_is_zdr({("other/model", "P", "t")}, "m", "P", "t") is False


class TestEndpointLabel:
    def test_returns_tag_verbatim(self):
        assert endpoint_label("OpenAI", "openai/flex") == "openai/flex"
        assert endpoint_label("BaseTen", "baseten/fp4") == "baseten/fp4"

    def test_keeps_full_nested_qualifier(self):
        assert (
            endpoint_label("Google", "google-vertex/global/priority")
            == "google-vertex/global/priority"
        )

    def test_bare_slug_tag_is_kept(self):
        assert endpoint_label("Azure", "azure") == "azure"
        assert endpoint_label("OpenAI", "openai") == "openai"

    def test_missing_tag_falls_back_to_slugified_name(self):
        assert endpoint_label("Phala", None) == "phala"
        assert endpoint_label("Phala", "") == "phala"
        assert (
            endpoint_label("Claude Platform on AWS", None) == "claude-platform-on-aws"
        )

    def test_missing_provider_uses_tag(self):
        assert endpoint_label(None, "openai/flex") == "openai/flex"


class TestProviderSlug:
    def test_tag_prefix_is_the_slug(self):
        assert provider_slug("OpenAI", "openai/flex") == "openai"
        assert provider_slug("BaseTen", "baseten/fp8/us") == "baseten"

    def test_bare_tag_is_the_slug(self):
        assert provider_slug("Phala", "phala") == "phala"

    def test_missing_tag_slugifies_display_name(self):
        assert provider_slug("Claude Platform on AWS", None) == "claude-platform-on-aws"
        assert provider_slug(None, None) == "unknown"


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


class TestFetchZdrKeys:
    def test_builds_triple_set(self):
        session = FakeSession(
            {
                "data": [
                    {
                        "model_id": "openai/gpt-5-mini",
                        "provider_name": "OpenAI",
                        "tag": "openai",
                    }
                ]
            }
        )
        assert fetch_zdr_keys(session, "https://x.test", 5.0) == {
            ("openai/gpt-5-mini", "OpenAI", "openai")
        }
        assert session.urls == ["https://x.test/endpoints/zdr"]

    def test_skips_non_dict_entries(self):
        session = FakeSession(
            {"data": ["junk", 7, {"model_id": "m", "provider_name": "P"}]}
        )
        assert fetch_zdr_keys(session) == {("m", "P", "")}

    def test_failure_returns_none(self):
        import requests

        session = FakeSession(exc=requests.RequestException("down"))
        assert fetch_zdr_keys(session) is None

    def test_missing_data_returns_none(self):
        assert fetch_zdr_keys(FakeSession({})) is None
        assert fetch_zdr_keys(FakeSession({"data": {}})) is None


class TestFetchEndpoints:
    def test_queries_the_variant_id_verbatim(self):
        # The variant has its own listing and its own prices; asking for the
        # base id would report base pricing under the variant's name.
        session = FakeSession({"data": {"endpoints": [{"provider_name": "Near AI"}]}})
        endpoints = fetch_endpoints(
            session, "z-ai/glm-5.3-flash:tee", "https://x.test", 5.0
        )
        assert endpoints == [{"provider_name": "Near AI"}]
        assert session.urls == [
            "https://x.test/models/z-ai/glm-5.3-flash:tee/endpoints"
        ]

    def test_plain_id_url_unencoded(self):
        session = FakeSession({"data": {"endpoints": []}})
        fetch_endpoints(session, "openai/gpt-5-mini", "https://x.test", 5.0)
        assert session.urls == ["https://x.test/models/openai/gpt-5-mini/endpoints"]

    def test_missing_endpoints_is_empty(self):
        assert fetch_endpoints(FakeSession({}), "m", "https://x.test", 5.0) == []
        assert (
            fetch_endpoints(
                FakeSession({"data": {"endpoints": "nope"}}), "m", "https://x.test", 5.0
            )
            == []
        )


class TestRetentionLabels:
    def test_label(self):
        assert retention_label(True) == "zero-retention"
        assert retention_label(False) == "retains"
        assert retention_label(None) == "unknown"

    def test_mark(self):
        assert retention_mark(True) == "yes"
        assert retention_mark(False) == "no"
        assert retention_mark(None) == "?"

    def test_hover_shows_retention(self):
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
        assert "zero-retention" in hover_text({**base, "zdr": True})
        assert "retains" in hover_text({**base, "zdr": False})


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
            cache_write_share=0.0,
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


class TestParetoOfferRows:
    def _row(self, tps: float, price: float, pareto: bool = True) -> dict[str, Any]:
        return {
            "throughput_p50": tps,
            "provider_blended_per_mtok": price,
            "pareto": pareto,
        }

    def test_filters_to_pareto_and_sorts_by_blended(self):
        slow, fast, dominated = (
            self._row(10, 1.0),
            self._row(100, 5.0),
            self._row(50, 9.0, pareto=False),
        )
        assert pareto_offer_rows([fast, dominated, slow]) == [slow, fast]

    def test_unmarked_rows_excluded(self):
        assert pareto_offer_rows([{"throughput_p50": 1.0}]) == []

    def test_sorts_globally_by_blended_not_grouped_by_model(self):
        def row(model: str, tps: float, price: float) -> dict[str, Any]:
            return {
                "id": model,
                "throughput_p50": tps,
                "provider_blended_per_mtok": price,
                "pareto": True,
            }

        rows = [row("a/b", 300, 0.5), row("c/d", 100, 2.0), row("a/b", 50, 1.0)]
        ordered = pareto_offer_rows(rows)
        # pure blended order: same-model rows interleave freely
        assert [(r["id"], r["provider_blended_per_mtok"]) for r in ordered] == [
            ("a/b", 0.5),
            ("a/b", 1.0),
            ("c/d", 2.0),
        ]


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


def _parsed(text: str) -> Any:
    return json.loads(_strip_jsonc(text))


def _pin(tags: list[str]) -> dict[str, Any]:
    return {"body": {"provider": {"order": tags, "allow_fallbacks": False}}}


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


class TestZedPinsFor:
    def test_groups_by_model_in_typed_order_with_context_and_tools(self):
        rows = [
            {
                "id": "a/b",
                "provider_tag": "x/fp8",
                "context_length": 128000,
                "model_name": "Model B",
                "supports_tools": True,
            },
            {"id": "c/d", "provider_tag": "y", "context_length": 0},
            {
                "id": "a/b",
                "provider_tag": "z/fp4",
                "context_length": 128000,
                "model_name": "Model B",
                "supports_tools": True,
            },
        ]
        # Only the required fields (name, max_tokens) plus a proper
        # display_name and the pin: no supports_tools guessing. Unknown
        # context falls back to Zed's 2,000,000 catalog default so the
        # required max_tokens is always present.
        assert zed_pins_for(rows) == [
            {
                "name": "a/b",
                "display_name": "Model B",
                "max_tokens": 128000,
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


def _zed_entry(name: str, tags: list[str], **extra: Any) -> dict[str, Any]:
    return {
        "name": name,
        **extra,
        "provider": {"order": tags, "allow_fallbacks": False},
    }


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
