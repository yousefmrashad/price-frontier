from __future__ import annotations

from typing import Any


def pareto_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Non-dominated rows: no other point is faster, cheaper, and smarter.

    Dominance is three-objective — throughput_p50, provider blended $/Mtok,
    and intelligence index — so a fast-and-cheap but low-intelligence endpoint
    does not knock a slower, pricier, smarter one off the frontier. Ties are
    kept (neither strictly better), so a duplicated endpoint is not silently
    collapsed. Rows without throughput, price, or intelligence are excluded
    upstream by plot_points().
    """
    points = plot_points(rows)
    frontier: list[dict[str, Any]] = []
    for candidate in points:
        dominated = False
        for other in points:
            if other is candidate:
                continue
            faster = other["throughput_p50"] >= candidate["throughput_p50"]
            cheaper = (
                other["provider_blended_per_mtok"]
                <= candidate["provider_blended_per_mtok"]
            )
            smarter = other["intelligence_index"] >= candidate["intelligence_index"]
            strictly_better = (
                other["throughput_p50"] > candidate["throughput_p50"]
                or other["provider_blended_per_mtok"]
                < candidate["provider_blended_per_mtok"]
                or other["intelligence_index"] > candidate["intelligence_index"]
            )
            if faster and cheaper and smarter and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return frontier


def plot_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows that can actually be placed: needs both throughput and price.

    Rows without an intelligence index are dropped rather than painted grey,
    since the color channel is the whole point of the chart.
    """
    return [
        r
        for r in rows
        if r["throughput_p50"] is not None
        and r["intelligence_index"] is not None
        and r["provider_blended_per_mtok"] is not None
    ]


def pareto_offer_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pareto rows marked by main(), cheapest blended first, for writing.

    main() already flagged each row with "pareto"; the offer list sorts
    globally by provider blended $/Mtok (throughput breaks ties) rather
    than in whatever order the current --provider-sort left the table in.
    Same-model rows are told apart by color in the offer table, not by
    grouping.
    """
    return sorted(
        (r for r in rows if r.get("pareto")),
        key=lambda r: (r["provider_blended_per_mtok"], r["throughput_p50"]),
    )
