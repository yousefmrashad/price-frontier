#!/usr/bin/env python3
"""Cache-aware blended $/Mtok pricing for OpenRouter models and providers.

Headline pricing per model is misleading: a cache hit costs a fraction of a
fresh token, and the same model is often cheaper or faster at one provider than
another. This computes one comparable number that accounts for both, at the
model level and per provider.

Blended cost model (defaults):
  - 1,000,000 input tokens per unit of work
  - --cache-hit-rate (0.85) of input tokens priced at input_cache_read
  - remaining input tokens priced at prompt, except write tokens:
    --cache-reads-per-write (read tokens per write token, 0 = ignore
    writes) implies writes billed at input_cache_write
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
from pathlib import Path
from typing import Annotated, Any

import typer
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .api import (
    SessionFactory,
    fetch_models,
    fetch_zdr_keys,
)
from .config_common import provider_pins_for
from .config_opencode import resolve_opencode_config, update_opencode_config
from .config_zed import resolve_zed_config, update_zed_config, zed_pins_for
from .models import (
    API_BASE,
    MODELS_URL,
    ProviderSort,
    Retention,
    SortKey,
    TpsMode,
)
from .output import _result_stream, console, err_console, fail
from .pareto import pareto_offer_rows, pareto_points
from .plot import plot_path, write_plot
from .pricing import (
    blended_per_mtok,
    cap_blended,
    intelligence_index,
    to_float,
)
from .rows import Settings, build_provider_rows
from .tables import _model_table, _provider_table, money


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
    cache_reads_per_write: Annotated[
        float,
        typer.Option(
            "--cache-reads-per-write",
            help="reads per cache write; 0 = ignore writes (default)",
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
    if cache_reads_per_write < 0:
        raise typer.BadParameter("must be >= 0", param_hint="--cache-reads-per-write")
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
        if exclude_re and (exclude_re.search(model_id) or exclude_re.search(name)):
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
            model.get("pricing"), cache_hit_rate, output_ratio, cache_reads_per_write
        )
        if blended is None:
            continue
        if max_blended is not None and blended > max_blended:
            continue

        # Capability metadata the Zed config updater needs (see
        # zed_pins_for): derived from the same OpenRouter fields Zed
        # itself derives them from. None means the payload did not say.
        supported = model.get("supported_parameters")
        supported_params = supported if isinstance(supported, list) else None
        architecture = model.get("architecture")
        modalities = (
            architecture.get("input_modalities")
            if isinstance(architecture, dict)
            else None
        )
        reasoning = model.get("reasoning")
        reasoning = reasoning if isinstance(reasoning, dict) else {}
        efforts = reasoning.get("supported_efforts")
        supported_efforts = (
            [str(e) for e in efforts] if isinstance(efforts, list) else None
        )
        default_effort = reasoning.get("default_effort")
        default_effort = str(default_effort) if default_effort else None

        rows.append(
            {
                "id": model_id,
                "name": name,
                "intelligence_index": index,
                "context_length": int(context),
                "supports_tools": (
                    None if supported_params is None else "tools" in supported_params
                ),
                "supports_images": (
                    None if not isinstance(modalities, list) else "image" in modalities
                ),
                "supports_reasoning": (
                    None
                    if supported_params is None
                    else "reasoning" in supported_params
                ),
                "supported_efforts": supported_efforts,
                "default_effort": default_effort,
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
                cache_reads_per_write=cache_reads_per_write,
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
        "cache_reads_per_write": cache_reads_per_write,
        "min_intelligence": min_intelligence,
        "limit": limit,
        "retention": retention.value,
    }

    if plot:
        write_plot(
            provider_rows, plot, cache_hit_rate, output_ratio, cache_reads_per_write
        )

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
            reads_per_write = (
                f"{cache_reads_per_write:g}" if cache_reads_per_write > 0 else "off"
            )
            rconsole.print(
                f"models matched: {len(rows)}   showing: {len(models_shown)}   "
                f"(cache_hit={cache_hit_rate:.0%}, output_ratio={output_ratio:.0%}, "
                f"reads_per_write={reads_per_write}, retention={retention.value})",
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
                "Blended = hit*cache_read + writes*cache_write + (1-hit-writes)*prompt + out*completion",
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
