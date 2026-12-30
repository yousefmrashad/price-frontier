from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .api import (
    SessionFactory,
    endpoint_is_zdr,
    endpoint_label,
    fetch_endpoints,
    provider_slug,
)
from .pricing import (
    blended_per_mtok,
    primary_throughput,
    throughput_percentiles,
    to_float,
)


@dataclass
class Settings:
    api_base: str
    timeout: float
    cache_hit_rate: float
    output_ratio: float
    cache_reads_per_write: float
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
                    pricing,
                    cfg.cache_hit_rate,
                    cfg.output_ratio,
                    cfg.cache_reads_per_write,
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
                        "supports_tools": row.get("supports_tools"),
                        "supports_images": row.get("supports_images"),
                        "supports_reasoning": row.get("supports_reasoning"),
                        "supported_efforts": row.get("supported_efforts"),
                        "default_effort": row.get("default_effort"),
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
