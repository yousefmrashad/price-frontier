#!/usr/bin/env python3
"""Cache-aware blended $/Mtok pricing for OpenRouter models and providers.

Headline pricing per model is misleading: a cache hit costs a fraction of a
fresh token, and the same model is often cheaper or faster at one provider than
another. This computes one comparable number that accounts for both, at the
model level and per provider.

Blended cost model (defaults):
  - 1,000,000 input tokens per unit of work
  - --cache-hit-rate (0.85) of input tokens priced at input_cache_read
  - remaining input tokens priced at prompt, unless --cache-write-share
    routes a portion of them at input_cache_write
  - output tokens = --output-ratio (0.01) * input tokens, priced at completion

The top --limit models are expanded per endpoint via /models/{id}/endpoints and
joined on (model, provider, tag), so each model@endpoint row carries both the
model-level and endpoint-level blended price. Output is a table, JSON, or an
interactive --plot of cost against throughput.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import threading
import urllib.parse
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, NoReturn, Protocol, TextIO

import requests
import typer
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .jsonc import (
    _append_array_item,
    _array_items,
    _child_object_start,
    _find_entry,
    _set_entry,
    _skip_ws_comments,
    _strip_jsonc,
    _validate_opencode_config,
)
from .pareto import pareto_offer_rows, pareto_points, plot_points
from .pricing import (
    PERCENTILE_KEYS,
    blended_per_mtok,
    cap_blended,
    intelligence_index,
    primary_throughput,
    throughput_percentiles,
    to_float,
)

API_BASE = "https://openrouter.ai/api/v1"
MODELS_URL = f"{API_BASE}/models"
USER_AGENT = "price-frontier/0.1.0"

# Default Rich consoles resolve sys.stdout/stderr at print time, so the
# --out redirect_stdout in main() captures table output correctly.
console = Console()
err_console = Console(stderr=True)


class SortKey(str, Enum):
    BLENDED = "blended"
    INTELLIGENCE = "intelligence"
    PROMPT = "prompt"
    CONTEXT = "context"


class TpsMode(str, Enum):
    P50 = "p50"
    AVG = "avg"
    PERCENTILES = "percentiles"


class ProviderSort(str, Enum):
    PROVIDER = "provider"
    DELTA = "delta"
    MODEL = "model"
    NAME = "name"


class Retention(str, Enum):
    ALL = "all"
    ZDR = "zdr"
    NON_ZDR = "non-zdr"


def fail(message: str) -> NoReturn:
    """Exit with a clean one-line error.

    typer.BadParameter is for argument validation and renders every failure as
    "Invalid value for <flag>", which is wrong for a bad URL or a 5xx.
    """
    err_console.print(f"error: {message}", style="red", markup=False)
    raise typer.Exit(1)


@contextmanager
def _result_stream(path: str | None) -> Generator[TextIO]:
    """Where the table/JSON result goes: stdout, or the --out file.

    Only the result emission runs under this stream; status notices (the
    --plot "wrote ..." lines) and the interactive Pareto prompt stay on
    stdout so they remain visible when the result itself is filed away.
    """
    if path is None:
        yield sys.stdout
        return
    with open(path, "w", encoding="utf-8") as handle:
        yield handle


class JsonResponse(Protocol):
    """Anything with raise_for_status/json, e.g. requests.Response or a fake."""

    def raise_for_status(self) -> None: ...
    def json(self) -> Any: ...


class SessionLike(Protocol):
    """Anything with requests.Session.get's shape, so tests can pass a fake."""

    def get(self, url: str, **kwargs: Any) -> JsonResponse: ...


class SessionFactory:
    """Hands out one requests.Session per thread.

    Session keeps mutable connection-pool state and is not documented as
    thread-safe, so the provider fan-out cannot share a single instance.
    """

    def __init__(self, api_key: str | None) -> None:
        self._api_key = api_key
        self._local = threading.local()

    def get(self) -> requests.Session:
        session: requests.Session | None = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(
                {"Accept": "application/json", "User-Agent": USER_AGENT}
            )
            if self._api_key:
                session.headers["Authorization"] = f"Bearer {self._api_key}"
            self._local.session = session
        return session


def _get_json(session: SessionLike, url: str, timeout: float) -> dict[str, Any]:
    resp = session.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_models(
    session: SessionLike, url: str = MODELS_URL, timeout: float = 30.0
) -> list[dict[str, Any]]:
    try:
        payload = _get_json(session, url, timeout)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        fail(f"HTTP {status} from {url}")
    except requests.RequestException as exc:
        fail(f"request to {url} failed: {exc}")
    data = payload.get("data")
    if not isinstance(data, list):
        fail(f"unexpected response from {url}: missing 'data' array")
    return data


def base_model_id(model_id: str) -> str:
    return model_id.split(":", 1)[0]


def provider_slug(provider_name: Any, tag: Any) -> str:
    """Routing slug for the provider, e.g. "openai" or "baseten".

    OpenRouter's provider preferences are configured with these slugs, and the
    endpoint tag is always "<slug>[/<qualifier>...]", so the tag is the exact
    source when present. Fall back to slugifying the display name.
    """
    raw = str(tag or "").strip()
    if raw:
        return raw.split("/", 1)[0]
    return re.sub(r"[^a-z0-9]+", "-", str(provider_name or "unknown").lower()).strip(
        "-"
    )


def endpoint_label(provider_name: Any, tag: Any) -> str:
    """Display label for one serving endpoint, exactly as configured.

    The tag is the routing tag OpenRouter accepts in provider preferences
    ("openai/flex", "baseten/fp4", "google-vertex/global/priority"), so it is
    shown verbatim rather than rebuilt from the display name. Only when a tag
    is missing does this fall back to the provider slug.
    """
    raw = str(tag or "").strip()
    return raw if raw else provider_slug(provider_name, tag)


def fetch_endpoints(
    session: SessionLike,
    model_id: str,
    base: str = API_BASE,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Endpoints for this exact id, variants included.

    ":batch", ":free", and ":tee" ids are separate offerings with their own
    endpoint listings and their own prices (a :batch endpoint costs half, a
    :tee endpoint is a different provider entirely). Querying the base id here
    reported base pricing under the variant's name and duplicated every base
    endpoint once per variant.
    """
    quoted = urllib.parse.quote(model_id, safe="/:")
    try:
        payload = _get_json(session, f"{base}/models/{quoted}/endpoints", timeout)
    except (requests.RequestException, ValueError, OSError):
        return []
    data = payload.get("data")
    if not isinstance(data, dict):
        return []
    endpoints = data.get("endpoints")
    return endpoints if isinstance(endpoints, list) else []


def zdr_key(model_id: str, provider_name: Any, tag: Any) -> tuple[str, str, str]:
    """Join key between per-model endpoints and the global ZDR endpoint list.

    Both payloads carry the same (model_id, provider_name, tag) triple. The id
    is kept verbatim because the list has separate entries for :tee endpoints;
    folding variants onto the base id would leak one variant's policy onto
    another. Tag may be absent; normalize it to "" so a missing tag still joins.
    """
    return (
        str(model_id),
        str(provider_name or "unknown"),
        str(tag or ""),
    )


def endpoint_is_zdr(
    zdr_keys: set[tuple[str, str, str]] | None,
    model_id: str,
    provider_name: Any,
    tag: Any,
) -> bool | None:
    """ZDR status for one endpoint, or None when the list is unavailable.

    An exact triple wins. Otherwise fall back to the base model id: shared
    endpoints are listed under the base id, so batch/free variants that reuse a
    provider+tag would otherwise look non-ZDR.
    """
    if zdr_keys is None:
        return None
    if zdr_key(model_id, provider_name, tag) in zdr_keys:
        return True
    base = base_model_id(str(model_id))
    if base != str(model_id):
        return zdr_key(base, provider_name, tag) in zdr_keys
    return False


def fetch_zdr_keys(
    session: SessionLike,
    base: str = API_BASE,
    timeout: float = 30.0,
) -> set[tuple[str, str, str]] | None:
    """ZDR endpoint triples, or None when the list cannot be fetched.

    None (unknown) is distinct from an empty set (no endpoint is ZDR): callers
    need the difference so a requested --retention filter can fail loudly
    instead of silently dropping every row.
    """
    try:
        payload = _get_json(session, f"{base}/endpoints/zdr", timeout)
    except (requests.RequestException, ValueError, OSError):
        return None
    data = payload.get("data")
    if not isinstance(data, list):
        return None
    keys: set[tuple[str, str, str]] = set()
    for ep in data:
        if not isinstance(ep, dict):
            continue
        keys.add(
            zdr_key(ep.get("model_id", ""), ep.get("provider_name"), ep.get("tag"))
        )
    return keys


def money(value: float | None) -> str:
    return "-" if value is None else f"${value:,.3f}"


def retention_label(zdr: bool | None) -> str:
    if zdr is True:
        return "zero-retention"
    if zdr is False:
        return "retains"
    return "unknown"


def retention_mark(zdr: bool | None) -> str:
    if zdr is True:
        return "yes"
    if zdr is False:
        return "no"
    return "?"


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
PLOT_SEARCH_PANEL = """
<div id="pf-panel" style="margin:10px 12px 0;background:#fff;border:1px solid #d0d7de;
  border-radius:8px;padding:8px 10px;font:13px/1.4 system-ui,sans-serif;
  box-shadow:0 1px 4px rgba(0,0,0,.06);display:inline-block">
  <label for="pf-search" style="font-weight:600;margin-right:6px">Search</label>
  <input id="pf-search" type="search" placeholder="model or endpoint slug"
    style="width:230px;padding:4px 6px;border:1px solid #c8d1da;border-radius:5px" />
  <span id="pf-count" style="margin-left:8px;color:#57606a"></span>
</div>
"""

PLOT_SEARCH_SCRIPT = """
<script>
(function () {
  var gd = document.getElementById("%s");
  var box = document.getElementById("pf-search");
  var count = document.getElementById("pf-count");
  if (!gd || !box || !count) return;
  // Keep the full series so clearing the query restores every point. Points
  // are removed from x/y/text rather than shrunk, because with
  // hoverdistance=-1 a zero-size marker still answers hover.
  var base = gd.data.map(function (trace) {
    return {
      x: (trace.x || []).slice(),
      y: (trace.y || []).slice(),
      text: (trace.text || []).slice(),
      size: Array.isArray(trace.marker && trace.marker.size)
        ? trace.marker.size.slice() : null,
      color: Array.isArray(trace.marker && trace.marker.color)
        ? trace.marker.color.slice() : null
    };
  });
  // Ranges come from the rendered layout, which already accounts for the log
  // y axis and plotly's padding, so they can be replayed verbatim.
  function snapshot() {
    var xa = gd._fullLayout && gd._fullLayout.xaxis;
    var ya = gd._fullLayout && gd._fullLayout.yaxis;
    if (!xa || !ya || !xa.range || !ya.range) return null;
    return {x: xa.range.slice(), y: ya.range.slice()};
  }

  // Clicking a point pins a selectable HTML tooltip. Plotly's native hover
  // label is SVG and disappears when the mouse moves, so it cannot be read
  // comfortably or copied from. While pinned, hover is disabled entirely so
  // the crosshair and nearest-point label do not fight the pinned text.
  var pinned = null;
  var pointClicked = false;
  var tip = document.createElement("div");
  tip.id = "pf-pin";
  tip.style.cssText = "position:absolute;display:none;z-index:10;max-width:360px;" +
    "background:#fff;border:1px solid #c8d1da;border-radius:6px;padding:8px 10px;" +
    "font:12px/1.45 system-ui,sans-serif;color:#24292f;text-align:left;" +
    "box-shadow:0 4px 16px rgba(0,0,0,.18);white-space:normal";
  var tipBody = document.createElement("div");
  tipBody.style.cssText = "user-select:text;-webkit-user-select:text;cursor:text";
  var tipHint = document.createElement("div");
  tipHint.textContent = "click point again or press Esc to unpin";
  tipHint.style.cssText = "margin-top:6px;padding-top:4px;border-top:1px solid #e5e9ee;" +
    "font-size:11px;color:#57606a;user-select:none";
  tip.appendChild(tipBody);
  tip.appendChild(tipHint);
  gd.style.position = "relative";
  gd.appendChild(tip);

  function setHover(enabled) {
    Plotly.relayout(gd, enabled ? {
      hovermode: "closest",
      hoverdistance: -1,
      "xaxis.showspikes": false,
      "yaxis.showspikes": false
    } : {
      hovermode: false,
      hoverdistance: 0,
      spikedistance: -1,
      "xaxis.showspikes": false,
      "yaxis.showspikes": false
    });
  }

  function unpin() {
    if (!pinned) return;
    pinned = null;
    tip.style.display = "none";
    if (gd._hoverlayer) gd._hoverlayer.style.display = "";
    setHover(true);
  }

  function pin(pt, ev) {
    pinned = {trace: pt.curveNumber, point: pt.pointNumber};
    tipBody.innerHTML = String(pt.text || "");
    tip.style.display = "block";
    var rect = gd.getBoundingClientRect();
    var cx = typeof ev.clientX === "number" ? ev.clientX - rect.left : rect.width / 2;
    var cy = typeof ev.clientY === "number" ? ev.clientY - rect.top : rect.height / 2;
    var w = tip.offsetWidth, h = tip.offsetHeight;
    var x = cx + 14, y = cy + 14;
    if (x + w > gd.clientWidth - 8) x = cx - w - 14;
    if (y + h > gd.clientHeight - 8) y = cy - h - 14;
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
    if (gd._hoverlayer) gd._hoverlayer.style.display = "none";
    setHover(false);
  }

  gd.on("plotly_click", function (data) {
    if (!data || !data.points || !data.points.length) return;
    pointClicked = true;
    var pt = data.points[0];
    var ev = data.event || {};
    if (pinned && pinned.trace === pt.curveNumber && pinned.point === pt.pointNumber) {
      unpin();
      return;
    }
    pin(pt, ev);
  });

  // A click that did not land on a point has no plotly_click event; clear the
  // pin after the event loop so a point click (and its pin/toggle) wins.
  gd.addEventListener("click", function (ev) {
    if (tip.contains(ev.target)) return;
    setTimeout(function () {
      if (pointClicked) {
        pointClicked = false;
        return;
      }
      if (pinned) unpin();
    }, 0);
  });

  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape" && pinned) unpin();
  });

  function apply() {
    if (pinned) unpin();
    // Hold the range that is on screen right now: restyling fewer points makes
    // plotly autoscale to the subset, which would move every remaining point.
    // Reading the live range (rather than a fixed initial one) also means a
    // zoom the user chose survives a search.
    var here = snapshot();
    var term = box.value.trim().toLowerCase();
    var total = 0, hits = 0;
    var pending = [];
    gd.data.forEach(function (trace, i) {
      var texts = base[i].text;
      var keep = [];
      texts.forEach(function (t, j) {
        if (!term || String(t).toLowerCase().indexOf(term) !== -1) keep.push(j);
      });
      // The frontier duplicates rows from the main trace, so only the main
      // trace contributes to the badge.
      if (trace.name !== "Pareto frontier") {
        hits += keep.length;
        total += texts.length;
      }
      var upd = {
        x: [keep.map(function (j) { return base[i].x[j]; })],
        y: [keep.map(function (j) { return base[i].y[j]; })],
        text: [keep.map(function (j) { return base[i].text[j]; })]
      };
      if (base[i].size) {
        upd["marker.size"] = [keep.map(function (j) { return base[i].size[j]; })];
      }
      if (base[i].color) {
        upd["marker.color"] = [keep.map(function (j) { return base[i].color[j]; })];
      }
      pending.push(Plotly.restyle(gd, upd, [i]));
    });
    if (here) {
      Promise.all(pending).then(function () {
        Plotly.relayout(gd, {
          "xaxis.range": here.x,
          "yaxis.range": here.y,
          "xaxis.autorange": false,
          "yaxis.autorange": false
        });
      });
    }
    count.textContent = term ? hits + " / " + total + " points" : total + " points";
  }

  box.addEventListener("input", apply);
  count.textContent = base.reduce(function (n, t, i) {
    return gd.data[i].name === "Pareto frontier" ? n : n + t.text.length;
  }, 0) + " points";
})();
</script>
"""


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
    cache_write_share: float,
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
                f"cache_write_share={cache_write_share:.0%}</sup>"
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


def _model_table(rows: list[dict[str, Any]]) -> Table:
    """The model table as a Rich table; cells are Text so model ids are
    never interpreted as Rich markup."""
    table = Table(header_style="bold cyan", box=box.SIMPLE, show_lines=False)
    table.add_column("ID", no_wrap=True)
    table.add_column("INTL", justify="right")
    table.add_column("CTX", justify="right")
    table.add_column("BLEND", justify="right")
    table.add_column("PROMPT", justify="right")
    table.add_column("COMPL", justify="right")
    table.add_column("CACHE_R", justify="right")
    table.add_column("CR?", justify="right")
    for row in rows:
        intl = (
            ""
            if row["intelligence_index"] is None
            else format(row["intelligence_index"], ".1f")
        )
        table.add_row(
            Text(str(row["id"])),
            Text(intl),
            Text(f"{row['context_length']:,}"),
            Text(money(row["blended_per_mtok"])),
            Text(money(row["prompt_per_mtok"])),
            Text(money(row["completion_per_mtok"])),
            Text(money(row["cache_read_per_mtok"])),
            Text("" if row["cache_read_priced"] else "~"),
        )
    return table


def _provider_table(rows: list[dict[str, Any]], tps: TpsMode) -> Table:
    """The per-endpoint table as a Rich table (see _model_table)."""
    if tps is TpsMode.P50:
        tps_col = "TPS_P50"
    elif tps is TpsMode.AVG:
        tps_col = "TPS_AVG"
    else:
        tps_col = "TPS 50/75/90/95/99"
    table = Table(header_style="bold cyan", box=box.SIMPLE, show_lines=False)
    table.add_column("ENDPOINT", no_wrap=True)
    table.add_column("MODEL", no_wrap=True)
    table.add_column("QUANT", no_wrap=True)
    table.add_column(tps_col, justify="right")
    table.add_column("MODEL_B", justify="right")
    table.add_column("PROV_B", justify="right")
    table.add_column("DELTA", justify="right")
    table.add_column("P_PROMPT", justify="right")
    table.add_column("P_COMPL", justify="right")
    table.add_column("P_CR", justify="right")
    table.add_column("CR?", justify="right")
    table.add_column("ZDR", justify="right")
    for r in rows:
        quant = str(r["quantization"] or "-")[:10]
        intl = (
            ""
            if r["intelligence_index"] is None
            else format(r["intelligence_index"], ".1f")
        )
        if tps is TpsMode.P50:
            p50 = r["throughput_p50"]
            tps_val = "-" if p50 is None else f"{p50:.0f}"
        elif tps is TpsMode.AVG:
            avg = r["throughput_avg"]
            tps_val = "-" if avg is None else f"{avg:.0f}"
        else:
            pcts = r["throughput_percentiles"]
            tps_val = (
                "/".join(f"{pcts[p]:.0f}" for p in PERCENTILE_KEYS if p in pcts)
                if pcts
                else "-"
            )
        delta = money(r["delta_vs_model"])
        table.add_row(
            Text(str(r.get("endpoint") or r["provider_name"])),
            Text(f"{r['id']} {intl}".strip()),
            Text(quant),
            Text(tps_val),
            Text(money(r["model_blended_per_mtok"])),
            Text(money(r["provider_blended_per_mtok"])),
            Text(delta, style="bold" if delta.startswith("$-") else ""),
            Text(money(r["provider_prompt_per_mtok"])),
            Text(money(r["provider_completion_per_mtok"])),
            Text(money(r["provider_cache_read_per_mtok"])),
            Text("" if r["provider_cache_read_priced"] else "~"),
            Text(retention_mark(r.get("zdr"))),
        )
    return table


OPENCODE_SCHEMA = "https://opencode.ai/config.json"


def parse_pareto_selection(text: str, count: int) -> list[int]:
    """Parse "1, 3 4" into zero-based indexes, input order kept, dupes dropped.

    Empty input is an empty selection (the caller treats it as cancel).
    Anything that is not a number in 1..count raises ValueError: re-prompting
    on a typo beats silently writing the wrong endpoint into the config.
    """
    indexes: list[int] = []
    for token in re.split(r"[\s,]+", text.strip()):
        if not token:
            continue
        try:
            number = int(token)
        except ValueError:
            raise ValueError(f"{token!r} is not a number") from None
        if not 1 <= number <= count:
            raise ValueError(f"{number} is out of range (1-{count})")
        if number - 1 not in indexes:
            indexes.append(number - 1)
    return indexes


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


def zed_pins_for(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Zed available_models entries for the chosen rows, in entry order.

    Grouped like provider_pins_for (one entry per model, tags in typed
    order) and carrying only what Zed requires plus the picker's label:
    name, a proper display_name (the model's name as OpenRouter lists it,
    falling back to the id), max_tokens (the row's context length, or
    Zed's own 2,000,000 catalog default when unknown, so the field Zed's
    settings schema requires is always present), and the provider pin.
    Optional fields such as supports_tools are not guessed at.
    """
    entries: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for row in selected:
        model_id = str(row["id"])
        entry = by_id.get(model_id)
        if entry is None:
            context = row.get("context_length")
            max_tokens = (
                int(context)
                if isinstance(context, (int, float)) and context > 0
                else 2000000
            )
            proper_name = str(row.get("model_name") or row.get("name") or "")
            entry = {
                "name": model_id,
                "display_name": proper_name or model_id,
                "max_tokens": max_tokens,
                "provider": {"order": [], "allow_fallbacks": False},
            }
            by_id[model_id] = entry
            entries.append(entry)
        tag = _row_tag(row)
        order = entry["provider"]["order"]
        if tag not in order:
            order.append(tag)
    return entries


def resolve_opencode_config(
    explicit: str | None, xdg_config_home: str | None, home: Path
) -> Path:
    """The opencode.jsonc to update: --opencode-config, else the global config.

    Global means $XDG_CONFIG_HOME/opencode when XDG is set, else
    ~/.config/opencode. An existing opencode.json wins over inventing a
    sibling opencode.jsonc, so a JSON (not C) install is edited in place.
    """
    if explicit:
        return Path(explicit).expanduser()
    if xdg_config_home:
        base = Path(xdg_config_home).expanduser() / "opencode"
    else:
        base = home / ".config" / "opencode"
    jsonc = base / "opencode.jsonc"
    if jsonc.exists():
        return jsonc
    plain = base / "opencode.json"
    return plain if plain.exists() else jsonc


def resolve_zed_config(
    explicit: str | None,
    system: str,
    appdata: str | None,
    xdg_config_home: str | None,
    home: Path,
) -> Path:
    """The Zed settings.json to update: --zed-config, else Zed's global one.

    Windows uses %APPDATA%/Zed, macOS ~/Library/Application Support/Zed,
    everything else $XDG_CONFIG_HOME/zed or ~/.config/zed. Parameters are
    passed in (rather than read from the environment here) so each branch
    is testable on any host.
    """
    if explicit:
        return Path(explicit).expanduser()
    if system == "win32":
        base = Path(appdata).expanduser() if appdata else home / "AppData" / "Roaming"
        return base / "Zed" / "settings.json"
    if system == "darwin":
        return home / "Library" / "Application Support" / "Zed" / "settings.json"
    if xdg_config_home:
        return Path(xdg_config_home).expanduser() / "zed" / "settings.json"
    return home / ".config" / "zed" / "settings.json"


def _pin_entry(tags: list[str]) -> dict[str, Any]:
    return {"body": {"provider": {"order": list(tags), "allow_fallbacks": False}}}


def _set_provider_pin(text: str, model_id: str, tags: list[str]) -> str:
    """Pin providers.openrouter.models[model_id] to the given endpoint tags.

    Creates whichever of providers/openrouter/models/model the config is
    missing and preserves any other keys already on those objects. The
    legacy top-level "provider" shape is refused rather than guessed at:
    writing a second, parallel providers block next to it could silently
    change which one OpenCode honours.
    """
    root_start = _skip_ws_comments(text, 0)
    providers = _find_entry(text, root_start, "providers")
    if providers is None:
        if _find_entry(text, root_start, "provider") is not None:
            raise ValueError(
                'config uses the legacy top-level "provider" shape; migrate it '
                'to "providers" (OpenCode V2) before updating it here'
            )
        return _set_entry(
            text,
            root_start,
            "providers",
            {"openrouter": {"models": {model_id: _pin_entry(tags)}}},
        )
    providers_start = _child_object_start(text, providers, '"providers"')
    openrouter = _find_entry(text, providers_start, "openrouter")
    if openrouter is None:
        return _set_entry(
            text,
            providers_start,
            "openrouter",
            {"models": {model_id: _pin_entry(tags)}},
        )
    openrouter_start = _child_object_start(text, openrouter, '"providers.openrouter"')
    models = _find_entry(text, openrouter_start, "models")
    if models is None:
        return _set_entry(
            text, openrouter_start, "models", {model_id: _pin_entry(tags)}
        )
    models_start = _child_object_start(text, models, '"providers.openrouter.models"')
    model_entry = _find_entry(text, models_start, model_id)
    if model_entry is None:
        return _set_entry(text, models_start, model_id, _pin_entry(tags))
    model_start = _child_object_start(text, model_entry, f'models["{model_id}"]')
    body = _find_entry(text, model_start, "body")
    if body is None:
        return _set_entry(text, model_start, "body", _pin_entry(tags)["body"])
    body_start = _child_object_start(text, body, f'models["{model_id}"].body')
    provider = _find_entry(text, body_start, "provider")
    if provider is None:
        return _set_entry(
            text, body_start, "provider", _pin_entry(tags)["body"]["provider"]
        )
    provider_start = _child_object_start(
        text, provider, f'models["{model_id}"].body.provider'
    )
    text = _set_entry(text, provider_start, "order", list(tags))
    return _set_entry(text, provider_start, "allow_fallbacks", False)


def _set_zed_provider_pin(text: str, entry_def: dict[str, Any]) -> str:
    """Pin one model in language_models.open_router.available_models.

    Zed's available_models is an array matched on each entry's "name", and
    the routing preferences sit directly on the entry as "provider" (no
    "body" wrapper like OpenCode's). An existing entry keeps every other
    key; provider.order, provider.allow_fallbacks, and — when the caller
    supplies them — display_name and max_tokens are set. Missing levels
    are created without an api_url (Zed's OpenRouter default is already
    the OpenRouter endpoint); agent.default_model is never touched.
    """
    model_id = str(entry_def["name"])
    tags = list(entry_def["provider"]["order"])
    root_start = _skip_ws_comments(text, 0)
    language_models = _find_entry(text, root_start, "language_models")
    if language_models is None:
        return _set_entry(
            text,
            root_start,
            "language_models",
            {"open_router": {"available_models": [entry_def]}},
        )
    lm_start = _child_object_start(text, language_models, '"language_models"')
    open_router = _find_entry(text, lm_start, "open_router")
    if open_router is None:
        return _set_entry(
            text, lm_start, "open_router", {"available_models": [entry_def]}
        )
    or_start = _child_object_start(text, open_router, '"language_models.open_router"')
    available = _find_entry(text, or_start, "available_models")
    if available is None:
        return _set_entry(text, or_start, "available_models", [entry_def])
    if text[available.value_start] != "[":
        raise ValueError(
            'config "language_models.open_router.available_models" must be an array'
        )
    arr_start = available.value_start
    for item_start, _item_end in _array_items(text, arr_start):
        if text[item_start] != "{":
            continue
        name_entry = _find_entry(text, item_start, "name")
        if name_entry is None:
            continue
        try:
            name_value = json.loads(
                _strip_jsonc(text[name_entry.value_start : name_entry.value_end])
            )
        except ValueError:
            continue
        if name_value != model_id:
            continue
        provider = _find_entry(text, item_start, "provider")
        if provider is None:
            text = _set_entry(text, item_start, "provider", entry_def["provider"])
        else:
            provider_start = _child_object_start(
                text, provider, f'available_models["{model_id}"].provider'
            )
            text = _set_entry(text, provider_start, "order", tags)
            # Respect the caller's allow_fallbacks (tool pins always pass
            # False; a ported entry may carry True from its source config).
            text = _set_entry(
                text,
                provider_start,
                "allow_fallbacks",
                bool(entry_def["provider"].get("allow_fallbacks", False)),
            )
        # Keep the required/label fields current when the caller supplies
        # them; item_start still points at this entry's "{" because every
        # edit above landed inside it.
        if entry_def.get("display_name"):
            text = _set_entry(
                text, item_start, "display_name", entry_def["display_name"]
            )
        if entry_def.get("max_tokens"):
            text = _set_entry(text, item_start, "max_tokens", entry_def["max_tokens"])
        return text
    return _append_array_item(text, arr_start, entry_def)


def apply_zed_update(text: str | None, entries: list[dict[str, Any]]) -> str:
    """New Zed settings text with each entry pinned, or `text` unchanged
    when it already matches. None/blank starts a fresh settings file.

    Only language_models.open_router.available_models provider pins are
    written; everything else (agent.default_model included) is left
    exactly as found. Edits are surgical and the result is validated as
    JSONC before it is returned, as in apply_opencode_update.
    """
    if text is None or not text.strip():
        fresh: dict[str, Any] = {
            "language_models": {"open_router": {"available_models": entries}}
        }
        return json.dumps(fresh, indent=2, ensure_ascii=False) + "\n"
    _validate_opencode_config(text)
    for entry_def in entries:
        text = _set_zed_provider_pin(text, entry_def)
    _validate_opencode_config(text)
    return text


def apply_opencode_update(text: str | None, pins: dict[str, list[str]]) -> str:
    """New config text with each model pinned, or `text` unchanged when it
    already matches. None/blank starts a fresh config.

    Only providers.openrouter.models pins are written; the top-level
    "model" key is left exactly as found. Edits are surgical (see
    _set_entry), so comments and unrelated keys survive; the result is
    validated as JSONC before it is returned, so a malformed edit can
    never reach disk.
    """
    if text is None or not text.strip():
        fresh: dict[str, Any] = {
            "$schema": OPENCODE_SCHEMA,
            "providers": {
                "openrouter": {
                    "models": {mid: _pin_entry(tags) for mid, tags in pins.items()}
                }
            },
        }
        return json.dumps(fresh, indent=2, ensure_ascii=False) + "\n"
    _validate_opencode_config(text)
    for model_id, tags in pins.items():
        text = _set_provider_pin(text, model_id, tags)
    _validate_opencode_config(text)
    return text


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
    path.write_text(new_text, encoding="utf-8")
    return True


def update_opencode_config(path: Path, pins: dict[str, list[str]]) -> bool:
    return _write_updated_config(path, lambda text: apply_opencode_update(text, pins))


def update_zed_config(path: Path, entries: list[dict[str, Any]]) -> bool:
    return _write_updated_config(path, lambda text: apply_zed_update(text, entries))


def offer_config_update(
    rows: list[dict[str, Any]],
    opencode_path: Path | None,
    zed_path: Path | None,
) -> None:
    """Re-offer every Pareto row numbered; write the ones entered.

    One selection, applied to each target passed in (either may be None).
    The entered numbers are the consent: there is no second confirmation,
    and choosing none (empty answer, or Ctrl-C/EOF at the prompt) writes
    nothing. Only provider pins are written (OpenCode's
    providers.openrouter.models, Zed's available_models provider objects);
    neither editor's top-level default-model key is ever touched.
    """
    offers = pareto_offer_rows(rows)
    if not offers:
        console.print(
            "no Pareto frontier rows to offer (they need throughput and an "
            "intelligence index); config not updated",
            style="yellow",
        )
        return
    targets = ", ".join(str(p) for p in (opencode_path, zed_path) if p is not None)
    console.print(
        f"\nPareto frontier - enter numbers to pin in {targets}",
        style="bold",
        markup=False,
    )
    console.print(
        "comma-separated; each number pins that model@endpoint in the "
        "target config(s); empty answer cancels",
        style="dim",
    )
    pareto_table = Table(header_style="bold cyan", box=box.SIMPLE, show_lines=False)
    pareto_table.add_column("#", justify="right")
    pareto_table.add_column("MODEL@ENDPOINT", no_wrap=True)
    pareto_table.add_column("BLENDED", justify="right")
    pareto_table.add_column("TPS", justify="right")
    pareto_table.add_column("INTL", justify="right")
    # One color per model, assigned in order of first appearance in the
    # blended-sorted list and cycled, so a model's providers share a color
    # wherever they land in the table.
    model_colors: dict[str, str] = {}
    palette = (
        "cyan",
        "magenta",
        "green",
        "yellow",
        "blue",
        "bright_cyan",
        "bright_magenta",
        "bright_green",
    )
    for number, row in enumerate(offers, 1):
        endpoint = row.get("endpoint") or row["provider_name"]
        intl = (
            ""
            if row["intelligence_index"] is None
            else f"{row['intelligence_index']:.1f}"
        )
        tps = "-" if row["throughput_p50"] is None else f"{row['throughput_p50']:.0f}"
        model_id = str(row["id"])
        if model_id not in model_colors:
            model_colors[model_id] = palette[len(model_colors) % len(palette)]
        pareto_table.add_row(
            Text(str(number)),
            Text(f"{model_id}@{endpoint}", style=model_colors[model_id]),
            Text(money(row["provider_blended_per_mtok"])),
            Text(tps),
            Text(intl),
        )
    console.print(pareto_table)
    while True:
        try:
            answer = typer.prompt("Pareto numbers to write")
        except typer.Abort:
            console.print("\ncancelled; config not updated", style="dim")
            return
        if not str(answer).strip():
            console.print("cancelled; config not updated", style="dim")
            return
        try:
            indexes = parse_pareto_selection(str(answer), len(offers))
        except ValueError as exc:
            err_console.print(f"error: {exc}", style="red", markup=False)
            continue
        break
    selected = [offers[i] for i in indexes]
    if opencode_path is not None:
        pins = provider_pins_for(selected)
        try:
            changed = update_opencode_config(opencode_path, pins)
        except (OSError, TypeError, ValueError) as exc:
            fail(f"could not update {opencode_path}: {exc}")
        if changed:
            console.print(f"updated {opencode_path}", style="green", markup=False)
        else:
            console.print(
                f"{opencode_path} already matches; no change made", markup=False
            )
        for model_id, tags in pins.items():
            console.print(
                f"  providers.openrouter.models[{model_id!r}].order = {tags}",
                markup=False,
            )
    if zed_path is not None:
        entries = zed_pins_for(selected)
        try:
            changed = update_zed_config(zed_path, entries)
        except (OSError, TypeError, ValueError) as exc:
            fail(f"could not update {zed_path}: {exc}")
        if changed:
            console.print(f"updated {zed_path}", style="green", markup=False)
        else:
            console.print(f"{zed_path} already matches; no change made", markup=False)
        for entry in entries:
            console.print(
                f"  language_models.open_router.available_models"
                f"[{entry['name']!r}].provider.order = "
                f"{entry['provider']['order']}",
                markup=False,
            )


@dataclass
class Settings:
    api_base: str
    timeout: float
    cache_hit_rate: float
    output_ratio: float
    cache_write_share: float
    provider_workers: int
    sessions: SessionFactory
    zdr_keys: set[tuple[str, str, str]] | None = None


def build_provider_rows(
    models: list[dict[str, Any]], cfg: Settings
) -> list[dict[str, Any]]:
    def load(row: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        # Called on a pool worker thread, so this resolves that thread's own session.
        endpoints = fetch_endpoints(
            cfg.sessions.get(), row["id"], cfg.api_base, cfg.timeout
        )
        return row, endpoints

    rows: list[dict[str, Any]] = []
    workers = max(1, min(cfg.provider_workers, len(models)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, endpoints in pool.map(load, models):
            for ep in endpoints:
                if not isinstance(ep, dict):
                    continue
                pricing = (
                    ep.get("pricing") if isinstance(ep.get("pricing"), dict) else {}
                )
                provider_blended, pprices = blended_per_mtok(
                    pricing, cfg.cache_hit_rate, cfg.output_ratio, cfg.cache_write_share
                )
                if provider_blended is None:
                    continue
                provider_name = str(
                    ep.get("provider_name") or ep.get("name") or "unknown"
                )
                tag = ep.get("tag")
                endpoint = endpoint_label(ep.get("provider_name"), tag)
                slug = provider_slug(ep.get("provider_name"), tag)
                pcts = throughput_percentiles(ep)
                quantization = ep.get("quantization")
                ctx = to_float(ep.get("context_length")) or row["context_length"]
                uptime_raw = to_float(ep.get("uptime_last_30m"))
                # The API reports uptime as a 0-100 percentage (e.g. 100 for
                # full uptime); store a 0-1 fraction so hover renders 100.0%.
                if uptime_raw is not None and uptime_raw > 1:
                    uptime: float | None = uptime_raw / 100.0
                else:
                    uptime = uptime_raw
                zdr = endpoint_is_zdr(
                    cfg.zdr_keys,
                    str(ep.get("model_id", row["id"])),
                    ep.get("provider_name"),
                    ep.get("tag"),
                )
                rows.append(
                    {
                        "id": row["id"],
                        "provider_name": provider_name,
                        "provider_slug": slug,
                        "provider_tag": tag,
                        "endpoint": endpoint,
                        "provider_endpoint_name": ep.get("name"),
                        "quantization": quantization,
                        "model_name": row.get("name"),
                        "context_length": int(ctx),
                        "max_completion_tokens": to_float(
                            ep.get("max_completion_tokens")
                        ),
                        "intelligence_index": row["intelligence_index"],
                        "model_blended_per_mtok": row["blended_per_mtok"],
                        "provider_blended_per_mtok": provider_blended,
                        "delta_vs_model": provider_blended - row["blended_per_mtok"],
                        "provider_prompt_per_mtok": pprices["prompt"],
                        "provider_completion_per_mtok": pprices["completion"],
                        "provider_cache_read_per_mtok": pprices["cache_read"],
                        "provider_cache_write_per_mtok": pprices["cache_write"],
                        "provider_cache_read_priced": pprices["cache_read_priced"],
                        "uptime": uptime,
                        "latency": to_float(ep.get("latency_last_30m")),
                        "throughput_percentiles": pcts,
                        "throughput_p50": primary_throughput(pcts),
                        "throughput_avg": (sum(pcts.values()) / len(pcts))
                        if pcts
                        else None,
                        "zdr": zdr,
                        "pricing": pricing,
                    }
                )
    return rows


def main(
    min_intelligence: Annotated[
        float | None,
        typer.Option(
            "--min-intelligence",
            help="drop models below this Artificial Analysis intelligence index",
        ),
    ] = None,
    cache_hit_rate: Annotated[
        float,
        typer.Option(
            "--cache-hit-rate",
            help="fraction of input tokens served from cache (default 0.85)",
        ),
    ] = 0.85,
    output_ratio: Annotated[
        float,
        typer.Option(
            "--output-ratio", help="output tokens per input token (default 0.01)"
        ),
    ] = 0.01,
    cache_write_share: Annotated[
        float,
        typer.Option(
            "--cache-write-share",
            help="fraction of non-cached input tokens billed as cache writes (default 0.0)",
        ),
    ] = 0.0,
    max_blended: Annotated[
        float | None,
        typer.Option(
            "--max-blended",
            help="only show models and endpoints at or below this $/Mtok blended price",
        ),
    ] = None,
    min_context: Annotated[
        int, typer.Option("--min-context", help="minimum context_length")
    ] = 0,
    include: Annotated[
        str | None,
        typer.Option(
            "--include", help="regex filter on model id/name, case-insensitive"
        ),
    ] = None,
    exclude: Annotated[
        str | None,
        typer.Option("--exclude", help="regex to drop, applied after --include"),
    ] = None,
    limit: Annotated[
        int,
        typer.Option("--limit", min=0, help="max models to expand (default 10)"),
    ] = 10,
    sort: Annotated[SortKey, typer.Option("--sort")] = SortKey.BLENDED,
    descending: Annotated[
        bool, typer.Option("--descending", help="reverse the sort order")
    ] = False,
    with_intelligence_only: Annotated[
        bool,
        typer.Option(
            "--with-intelligence-only",
            help="require an intelligence index to be present",
        ),
    ] = False,
    no_providers: Annotated[
        bool,
        typer.Option("--no-providers", help="skip the per-provider endpoints join"),
    ] = False,
    provider_limit: Annotated[
        int,
        typer.Option(
            "--provider-limit", min=0, help="max provider rows per model (0 = no cap)"
        ),
    ] = 0,
    provider_workers: Annotated[
        int,
        typer.Option(
            "--provider-workers",
            min=1,
            help="parallel endpoints requests (default 6)",
        ),
    ] = 6,
    tps: Annotated[
        TpsMode,
        typer.Option(
            "--tps",
            help="throughput column: p50 (default), avg, or percentiles",
        ),
    ] = TpsMode.P50,
    provider_sort: Annotated[ProviderSort, typer.Option("--provider-sort")] = (
        ProviderSort.PROVIDER
    ),
    retention: Annotated[
        Retention,
        typer.Option(
            "--retention",
            help="provider data-retention filter: all, zdr (zero data "
            "retention only), or non-zdr",
        ),
    ] = Retention.ALL,
    api_key: Annotated[
        str | None,
        typer.Option(
            "--api-key",
            envvar="OPENROUTER_API_KEY",
            help="OpenRouter API key; required for throughput",
        ),
    ] = None,
    api_base: Annotated[
        str, typer.Option("--api-base", help="override the API base URL")
    ] = API_BASE,
    url: Annotated[
        str, typer.Option("--url", help="override the models endpoint")
    ] = MODELS_URL,
    timeout: Annotated[float, typer.Option("--timeout", min=0.1)] = 30.0,
    as_json: Annotated[
        bool, typer.Option("--json", help="emit JSON instead of a table")
    ] = False,
    plot: Annotated[
        str | None,
        typer.Option(
            "--plot",
            metavar="PATH",
            help="write an interactive blended-cost scatter to PATH (.html default)",
        ),
    ] = None,
    out: Annotated[
        str | None,
        typer.Option(
            "--out",
            metavar="PATH",
            help="write the table/JSON result to PATH instead of stdout",
        ),
    ] = None,
    update_config: Annotated[
        bool,
        typer.Option(
            "--update-opencode-config",
            help="re-offer Pareto rows numbered; pin entered ones in opencode.jsonc",
        ),
    ] = False,
    opencode_config: Annotated[
        str | None,
        typer.Option(
            "--opencode-config",
            metavar="PATH",
            help="opencode.jsonc for --update-opencode-config (default global)",
        ),
    ] = None,
    update_zed: Annotated[
        bool,
        typer.Option(
            "--update-zed-config",
            help="also pin entered Pareto endpoints in Zed settings.json",
        ),
    ] = False,
    zed_config: Annotated[
        str | None,
        typer.Option(
            "--zed-config",
            metavar="PATH",
            help="Zed settings.json for --update-zed-config (default global)",
        ),
    ] = None,
) -> None:
    if cache_hit_rate < 0 or cache_hit_rate > 1:
        raise typer.BadParameter(
            "must be between 0 and 1", param_hint="--cache-hit-rate"
        )
    if output_ratio < 0:
        raise typer.BadParameter("must be >= 0", param_hint="--output-ratio")
    if update_config or update_zed:
        if as_json:
            fail(
                "--update-opencode-config/--update-zed-config prompt "
                "interactively; cannot use with --json"
            )
        if not sys.stdin.isatty():
            fail(
                "--update-opencode-config/--update-zed-config prompt "
                "interactively; stdin is not a terminal"
            )
    if out and plot and Path(out).resolve() == Path(plot_path(plot)).resolve():
        fail("--out and --plot must be different files")

    include_re = re.compile(include, re.IGNORECASE) if include else None
    exclude_re = re.compile(exclude, re.IGNORECASE) if exclude else None

    sessions = SessionFactory(api_key)
    session = sessions.get()

    rows: list[dict[str, Any]] = []
    for model in fetch_models(session, url, timeout):
        model_id = str(model.get("id", ""))
        name = str(model.get("name", model_id))
        if include_re and not (include_re.search(model_id) or include_re.search(name)):
            continue
        if exclude_re and exclude_re.search(model_id):
            continue

        context = to_float(model.get("context_length")) or 0.0
        if context < min_context:
            continue

        index = intelligence_index(model)
        if min_intelligence is not None:
            if index is None or index < min_intelligence:
                continue
        elif with_intelligence_only and index is None:
            continue

        blended, prices = blended_per_mtok(
            model.get("pricing"), cache_hit_rate, output_ratio, cache_write_share
        )
        if blended is None:
            continue
        if max_blended is not None and blended > max_blended:
            continue

        rows.append(
            {
                "id": model_id,
                "name": name,
                "intelligence_index": index,
                "context_length": int(context),
                "blended_per_mtok": blended,
                "prompt_per_mtok": prices["prompt"],
                "completion_per_mtok": prices["completion"],
                "cache_read_per_mtok": prices["cache_read"],
                "cache_write_per_mtok": prices["cache_write"],
                "cache_read_priced": prices["cache_read_priced"],
                "pricing": model.get("pricing") or {},
            }
        )

    key = {
        SortKey.BLENDED: lambda r: r["blended_per_mtok"],
        SortKey.INTELLIGENCE: lambda r: -(r["intelligence_index"] or 0.0),
        SortKey.PROMPT: lambda r: r["prompt_per_mtok"] or 0.0,
        SortKey.CONTEXT: lambda r: r["context_length"],
    }[sort]
    rows.sort(key=key, reverse=not descending)
    models_shown = rows[:limit]

    provider_rows: list[dict[str, Any]] = []
    zdr_keys: set[tuple[str, str, str]] | None = None
    if not no_providers and models_shown:
        # One extra request marks every provider row ZDR or not, so the
        # retention filter and the ZDR column never depend on per-model data.
        zdr_keys = fetch_zdr_keys(session, api_base, timeout)
        if retention is not Retention.ALL and zdr_keys is None:
            fail(
                f"could not fetch the ZDR endpoint list from {api_base}, "
                "so --retention cannot be applied; retry or use --retention all"
            )
        provider_rows = build_provider_rows(
            models_shown,
            Settings(
                api_base=api_base,
                timeout=timeout,
                cache_hit_rate=cache_hit_rate,
                output_ratio=output_ratio,
                cache_write_share=cache_write_share,
                provider_workers=provider_workers,
                sessions=sessions,
                zdr_keys=zdr_keys,
            ),
        )
        if retention is Retention.ZDR:
            provider_rows = [r for r in provider_rows if r["zdr"] is True]
        elif retention is Retention.NON_ZDR:
            provider_rows = [r for r in provider_rows if r["zdr"] is False]
        provider_rows = cap_blended(provider_rows, max_blended)
        pkey = {
            ProviderSort.PROVIDER: lambda r: r["provider_blended_per_mtok"],
            ProviderSort.DELTA: lambda r: r["delta_vs_model"],
            ProviderSort.MODEL: lambda r: r["model_blended_per_mtok"],
            ProviderSort.NAME: lambda r: r.get("endpoint") or r["provider_name"],
        }[provider_sort]
        provider_rows.sort(key=pkey)
        if provider_limit > 0:
            kept: list[dict[str, Any]] = []
            seen: dict[str, int] = {}
            for r in provider_rows:
                count = seen.get(r["id"], 0)
                if count >= provider_limit:
                    continue
                seen[r["id"]] = count + 1
                kept.append(r)
            provider_rows = kept

    pareto_ids = {id(r) for r in pareto_points(provider_rows)}
    for r in provider_rows:
        r["pareto"] = id(r) in pareto_ids

    assumptions = {
        "cache_hit_rate": cache_hit_rate,
        "output_ratio": output_ratio,
        "cache_write_share": cache_write_share,
        "min_intelligence": min_intelligence,
        "limit": limit,
        "retention": retention.value,
    }

    if plot:
        write_plot(provider_rows, plot, cache_hit_rate, output_ratio, cache_write_share)

    try:
        with _result_stream(out) as stream, contextlib.redirect_stdout(stream):
            if as_json:
                print(
                    json.dumps(
                        {
                            "assumptions": assumptions,
                            "count": len(models_shown),
                            "models": models_shown,
                            "provider_count": len(provider_rows),
                            "providers": provider_rows,
                        },
                        indent=2,
                    )
                )
                return

            # Rich rendering for the human tables; --json above stays plain
            # print() so its output is never wrapped or highlighted. Width
            # 240 keeps the wide provider table at natural column widths
            # (Rich would otherwise squeeze/truncate columns to fit 80
            # when stdout is piped or redirected to an --out file).
            rconsole = Console(file=stream, width=240)
            rconsole.print(
                f"models matched: {len(rows)}   showing: {len(models_shown)}   "
                f"(cache_hit={cache_hit_rate:.0%}, output_ratio={output_ratio:.0%}, "
                f"cache_write_share={cache_write_share:.0%}, retention={retention.value})",
                style="bold",
                markup=False,
            )
            rconsole.print(_model_table(models_shown))

            if no_providers:
                rconsole.print(
                    "\n(per-provider join skipped: --no-providers)", style="yellow"
                )
            elif not provider_rows:
                if retention is not Retention.ALL:
                    rconsole.print(
                        f"\nno provider endpoint data returned for --retention {retention.value}",
                        style="yellow",
                        markup=False,
                    )
                else:
                    rconsole.print(
                        "\nno provider endpoint data returned", style="yellow"
                    )
            else:
                rconsole.print(
                    f"\njoined on endpoint - {len(provider_rows)} rows across "
                    f"{len({r['id'] for r in provider_rows})} models",
                    style="bold",
                    markup=False,
                )
                rconsole.print(_provider_table(provider_rows, tps))

            for note in (
                "\nBLEND = $/Mtok blended. CR? ~ means no input_cache_read price; prompt price used.",
                "Blended = hit*cache_read + (1-hit)*[write*cache_write + (1-write)*prompt] + out*completion",
                "DELTA = provider_blended - model_blended (negative = provider is cheaper than the model row)",
                "ZDR = zero data retention: yes/no/? (unknown when the ZDR list is unreachable)",
            ):
                rconsole.print(note, style="dim", markup=False)
            if (
                any(not r["throughput_percentiles"] for r in provider_rows)
                and not api_key
            ):
                rconsole.print(
                    "TPS = throughput tokens/sec percentiles; all '-' because no --api-key/"
                    "$OPENROUTER_API_KEY was set (endpoint stats require auth).",
                    style="yellow",
                    markup=False,
                )

    except OSError as exc:
        fail(f"could not write {out}: {exc}")

    if update_config or update_zed:
        offer_config_update(
            provider_rows,
            resolve_opencode_config(
                opencode_config, os.environ.get("XDG_CONFIG_HOME"), Path.home()
            )
            if update_config
            else None,
            resolve_zed_config(
                zed_config,
                sys.platform,
                os.environ.get("APPDATA"),
                os.environ.get("XDG_CONFIG_HOME"),
                Path.home(),
            )
            if update_zed
            else None,
        )


app = typer.Typer(help="OpenRouter blended $/Mtok price with provider join.")
app.command()(main)

if __name__ == "__main__":
    app()
