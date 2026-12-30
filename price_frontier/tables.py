from __future__ import annotations

from typing import Any

from rich import box
from rich.table import Table
from rich.text import Text

from .models import TpsMode
from .pricing import PERCENTILE_KEYS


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
