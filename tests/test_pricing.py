"""Tests for the pure functions. No network, no CLI."""

from typing import Any, ClassVar

import pytest

from price_frontier import (
    PERCENTILE_KEYS,
    blended_per_mtok,
    cap_blended,
    intelligence_index,
    parse_percentile,
    primary_throughput,
    throughput_percentiles,
    to_float,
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

    def test_reads_per_write_split(self):
        prices_in = {
            **self.pricing,
            "input_cache_read": "0.000001",
            "input_cache_write": "0.000004",
        }
        blended, _ = blended_per_mtok(prices_in, 0.5, 0.0, 2.0)
        # 0.5 hit at 1; reads/write=2 implies writes are 0.5/2=0.25 of all
        # tokens at 4, leaving 0.25 fresh at prompt(3)
        assert blended == pytest.approx(0.5 * 1 + 0.25 * 4 + 0.25 * 3)

    def test_writes_capped_at_misses(self):
        prices_in = {**self.pricing, "input_cache_write": "0.000009"}
        blended, _ = blended_per_mtok(prices_in, 0.8, 0.0, 1.0)
        # reads/write=1 would imply writes are 0.8 of all tokens, but writes
        # cannot exceed the 0.2 misses: 0.8 at prompt(3), 0.2 at write(9)
        assert blended == pytest.approx(0.8 * 3 + 0.2 * 9)

    def test_low_reads_per_write_bills_all_uncached_as_writes(self):
        prices_in = {
            **self.pricing,
            "input_cache_read": "0.000001",
            "input_cache_write": "0.000004",
        }
        blended, _ = blended_per_mtok(prices_in, 0.85, 0.0, 1.0)
        # 0.85 hit at 1, all 0.15 uncached at write(4), none at prompt(3)
        assert blended == pytest.approx(0.85 * 1 + 0.15 * 4)

    def test_zero_reads_per_write_ignores_writes(self):
        prices_in = {
            **self.pricing,
            "input_cache_read": "0.000001",
            "input_cache_write": "0.000004",
        }
        blended, _ = blended_per_mtok(prices_in, 0.85, 0.0, 0.0)
        # writes ignored: 0.85 hit at 1, all 0.15 uncached at prompt(3)
        assert blended == pytest.approx(0.85 * 1 + 0.15 * 3)

    def test_many_reads_per_write_amortizes_write_cost(self):
        prices_in = {
            **self.pricing,
            "input_cache_read": "0.000001",
            "input_cache_write": "0.000004",
        }
        blended, _ = blended_per_mtok(prices_in, 0.85, 0.0, 99.0)
        writes = 0.85 / 99
        assert blended == pytest.approx(0.85 * 1 + writes * 4 + (0.15 - writes) * 3)

    def test_negative_reads_per_write_ignored(self):
        blended, prices = blended_per_mtok(self.pricing, 0.5, 0.0, -1.0)
        assert blended == pytest.approx(0.5 * 3 + 0.5 * 3)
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
