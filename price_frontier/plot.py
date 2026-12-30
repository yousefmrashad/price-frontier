from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Any

from .output import console, fail
from .pareto import pareto_points, plot_points
from .pricing import PERCENTILE_KEYS
from .tables import money, retention_label

_ASSETS = files("price_frontier.assets")
PLOT_SEARCH_PANEL = _ASSETS.joinpath("plot_search_panel.html").read_text(
    encoding="utf-8"
)
PLOT_SEARCH_SCRIPT = _ASSETS.joinpath("plot_search_script.js").read_text(
    encoding="utf-8"
)


def hover_text(row: dict[str, Any]) -> str:
    """Tooltip body. This is how you tell the points apart, so it carries
    every field the table would have shown plus the ones it doesn't."""
    pcts = row["throughput_percentiles"]
    lines = [
        f"<b>{row['id']}</b>",
        f"endpoint: {row.get('endpoint') or row['provider_name']}",
    ]
    if row.get("quantization") and row["quantization"] != "unknown":
        lines.append(f"quantization: {row['quantization']}")
    lines += [
        f"intelligence: {row['intelligence_index']:.1f}",
        f"context: {row['context_length']:,}",
        f"blended: {money(row['provider_blended_per_mtok'])}/Mtok",
        f"model blended: {money(row['model_blended_per_mtok'])}/Mtok",
        f"delta: {money(row['delta_vs_model'])}",
        f"retention: {retention_label(row.get('zdr'))}",
        f"throughput p50: {row['throughput_p50']:.0f} tok/s",
    ]
    if pcts:
        lines.append(
            "p50/75/90/95/99: "
            + "/".join(f"{pcts[p]:.0f}" for p in PERCENTILE_KEYS if p in pcts)
        )
    if row.get("pareto"):
        lines.append("pareto: optimal")
    if row.get("uptime") is not None:
        lines.append(f"uptime 30m: {row['uptime'] * 100:.1f}%")
    if row.get("latency") is not None:
        lines.append(f"latency 30m: {row['latency']:.2f}s")
    return "<br>".join(lines)


def plot_path(raw: str) -> str:
    """Default to .html so `--plot chart` still opens as an interactive page."""
    return raw if Path(raw).suffix else f"{raw}.html"


PLOT_DIV_ID = "pf-plot"

# Plotly has no built-in search, so the written page gets a small filter box
# above the chart. Non-matching points are removed from each trace's arrays,
# which keeps them out of hover as well as out of view. Axis ranges are pinned
# to the full-data extent (captured once from the rendered layout, so log-scale
# units carry over) because otherwise every keystroke re-autoscales the chart
# and the remaining points jump around.


def inject_plot_search(path: str) -> None:
    """Add the search panel above the chart and its script before </body>."""
    html = Path(path).read_text(encoding="utf-8")
    div = f'<div id="{PLOT_DIV_ID}"'
    if "</body>" not in html or div not in html:
        return
    html = html.replace(div, PLOT_SEARCH_PANEL + div, 1)
    html = html.replace("</body>", (PLOT_SEARCH_SCRIPT % PLOT_DIV_ID) + "</body>", 1)
    Path(path).write_text(html, encoding="utf-8")


def write_plot(
    rows: list[dict[str, Any]],
    path: str,
    cache_hit_rate: float,
    output_ratio: float,
    cache_reads_per_write: float,
) -> None:
    path = plot_path(path)
    points = plot_points(rows)
    if not points:
        fail(
            "no provider row has both throughput and an intelligence index, "
            "so there is nothing to plot. Throughput needs an API key "
            "($OPENROUTER_API_KEY); try a wider --include or a higher --limit."
        )

    # Imported lazily so the table and JSON paths do not pay for it.
    import plotly.graph_objects as go

    frontier = sorted(pareto_points(points), key=lambda r: r["throughput_p50"])
    reads_per_write = (
        f"{cache_reads_per_write:g}" if cache_reads_per_write > 0 else "off"
    )

    fig = go.Figure(
        go.Scatter(
            x=[r["throughput_p50"] for r in points],
            y=[r["provider_blended_per_mtok"] for r in points],
            text=[hover_text(r) for r in points],
            hovertemplate="%{text}<extra></extra>",
            mode="markers",
            marker={
                # Price is already the y axis; spending marker size on it again
                # would duplicate the axis. Size by intelligence instead, which
                # is otherwise only carried by color.
                "size": [12 + r["intelligence_index"] / 4 for r in points],
                "sizemode": "diameter",
                "color": [r["intelligence_index"] for r in points],
                "colorscale": "Viridis",
                "colorbar": {"title": {"text": "intelligence<br>index"}},
                "line": {"color": "white", "width": 0.8},
                "opacity": 0.85,
                "showscale": True,
            },
            name="model@endpoint",
        )
    )

    if frontier:
        fig.add_trace(
            go.Scatter(
                x=[r["throughput_p50"] for r in frontier],
                y=[r["provider_blended_per_mtok"] for r in frontier],
                text=[hover_text(r) for r in frontier],
                hovertemplate="%{text}<extra></extra>",
                mode="lines+markers",
                line={"color": "#111", "width": 1.4, "dash": "dot"},
                marker={
                    "symbol": "diamond-open",
                    "size": 15,
                    "color": "#111",
                    "line": {"color": "#111", "width": 1.4},
                },
                name="Pareto frontier",
            )
        )

    fig.update_layout(
        title={
            "text": (
                "Cost vs throughput by model@endpoint"
                f"<br><sup>color and size = intelligence index | "
                f"cache_hit={cache_hit_rate:.0%}, output_ratio={output_ratio:.0%}, "
                f"reads_per_write={reads_per_write}</sup>"
            )
        },
        xaxis_title="Throughput (tokens/sec, p50)",
        yaxis_title="Blended $/Mtok (provider, log scale)",
        yaxis_type="log",
        # On a log axis plotly abbreviates a narrow range to a mantissa ladder
        # ("9", "8", ... "2"), which reads like plain integers. Ask for the
        # significant digits instead; ~ drops the trailing zeros it pads with.
        yaxis_tickformat="$,.3~g",
        template="plotly_white",
        hovermode="closest",
        # Hover anywhere in the column, not just on the marker itself, so the
        # exact x/y can still be read in a crowded cluster.
        hoverdistance=-1,
        width=1100,
        height=700,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        margin={"t": 110},
    )
    try:
        fig.write_html(path, include_plotlyjs="cdn", div_id=PLOT_DIV_ID)
        inject_plot_search(path)
    except (OSError, ValueError) as exc:
        fail(f"could not write {path}: {exc}")

    console.print(
        f"wrote {path} ({len(points)} of {len(rows)} provider rows had both "
        f"throughput and an intelligence index)",
        style="green",
        markup=False,
    )
    console.print(
        "open it in a browser: search by model or endpoint slug, hover a point "
        "for the full price/throughput breakdown, click a point to pin it",
        style="dim",
    )
