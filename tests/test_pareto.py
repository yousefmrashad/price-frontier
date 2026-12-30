"""Tests for the pure functions. No network, no CLI."""

from typing import Any

from price_frontier import (
    pareto_offer_rows,
    pareto_points,
    plot_points,
)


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
