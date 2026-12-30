from __future__ import annotations

from typing import Any

TOKENS = 1_000_000


PERCENTILE_KEYS = (50, 75, 90, 95, 99)


def to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def intelligence_index(model: dict[str, Any]) -> float | None:
    """Find an intelligence score anywhere in the model payload.

    The key sits at a different depth depending on the OpenRouter response, so
    walk the whole structure. Lists must be descended into explicitly: the AA
    scores arrive nested under things like {"architectures": [...]}.
    """
    stack: list[Any] = [model]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if id(node) in seen:
                continue
            seen.add(id(node))
            for key, value in node.items():
                lowered = key.lower().replace("-", "_")
                if "intelligence" in lowered and "index" in lowered:
                    score = to_float(value)
                    if score is not None:
                        return score
            stack.extend(node.values())
        elif isinstance(node, list):
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.extend(node)
    return None


def blended_per_mtok(
    pricing: dict[str, Any] | None,
    cache_hit_rate: float,
    output_ratio: float,
    cache_reads_per_write: float,
) -> tuple[float | None, dict[str, Any]]:
    pricing = pricing or {}
    prompt = to_float(pricing.get("prompt"))
    completion = to_float(pricing.get("completion"))
    if prompt is None or completion is None:
        return None, {
            "prompt": None,
            "completion": None,
            "cache_read": None,
            "cache_write": None,
            "cache_read_priced": False,
        }

    cache_read = to_float(pricing.get("input_cache_read"))
    cache_read_priced = cache_read is not None
    if cache_read is None:
        cache_read = prompt

    cache_write = to_float(pricing.get("input_cache_write"))
    if cache_write is None:
        cache_write = cache_read

    uncached_share = 1.0 - cache_hit_rate
    # cache_reads_per_write is read tokens per write token (0 = ignore
    # writes), so writes are hit_rate / reads_per_write of all input --
    # capped at the misses, since writes cannot exceed them. A value
    # below hit_rate / uncached_share therefore bills every miss as a
    # write, which is the most write-heavy workload the hit rate allows.
    if cache_reads_per_write > 0:
        write_tokens = min(cache_hit_rate / cache_reads_per_write, uncached_share)
    else:
        write_tokens = 0.0
    fresh_tokens = uncached_share - write_tokens

    blended = (
        cache_hit_rate * cache_read
        + write_tokens * cache_write
        + fresh_tokens * prompt
        + output_ratio * completion
    )

    return blended * TOKENS, {
        "prompt": prompt * TOKENS,
        "completion": completion * TOKENS,
        "cache_read": cache_read * TOKENS,
        "cache_write": cache_write * TOKENS,
        "cache_read_priced": cache_read_priced,
    }


def primary_throughput(pcts: dict[int, float]) -> float | None:
    """The single throughput number used for charts and ranking.

    p50 is the typical request rather than a mean dragged around by a long
    tail, which is what makes one endpoint look faster than another. Endpoint
    payloads always carry p50 alongside the other percentiles; if a response
    ever omits it, fall back to the mean of what was reported instead of
    dropping the row.
    """
    if 50 in pcts:
        return pcts[50]
    return sum(pcts.values()) / len(pcts) if pcts else None


def cap_blended(
    rows: list[dict[str, Any]], max_blended: float | None
) -> list[dict[str, Any]]:
    """Drop endpoint rows above the blended cap.

    --max-blended filters models before the endpoint fan-out, but one model can
    be served far above its model-level price (a mispriced or premium endpoint),
    so the cap has to be re-applied to the endpoint rows too.
    """
    if max_blended is None:
        return rows
    return [r for r in rows if r["provider_blended_per_mtok"] <= max_blended]


def throughput_percentiles(endpoint: dict[str, Any]) -> dict[int, float]:
    """Extract {percentile: tokens/sec} from an endpoint's throughput field.

    The field is either null or an object/list keyed by p50..p99; tolerate both
    shapes so a populated value is never dropped by a format difference.
    """
    raw = None
    for key in (
        "throughput_last_30m",
        "throughput_last_1h",
        "throughput_last_6h",
        "throughput_last_24h",
    ):
        if endpoint.get(key):
            raw = endpoint[key]
            break
    if raw is None:
        return {}

    out: dict[int, float] = {}
    if isinstance(raw, dict):
        for pct in PERCENTILE_KEYS:
            # Same value may be spelled "p50", "50", or "50%" depending on window.
            for key in (f"p{pct}", str(pct), f"{pct}%"):
                value = to_float(raw.get(key))
                if value is not None:
                    out[pct] = value
                    break
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            pct = parse_percentile(
                item.get("percentile", item.get("p", item.get("quantile")))
            )
            value = first_float(
                item, "value", "tokens_per_second", "tokens_per_sec", "throughput"
            )
            if pct is not None and value is not None:
                out[pct] = value
    return out


def parse_percentile(label: Any) -> int | None:
    """Normalize a percentile label to its integer.

    The dict branch keys off "p50", so the list branch accepts the same spelling
    rather than only a bare number.
    """
    if label is None:
        return None
    text = str(label).strip().lower().removeprefix("p").removesuffix("%")
    value = to_float(text)
    return int(value) if value is not None else None


def first_float(node: dict[str, Any], *keys: str) -> float | None:
    """First key that parses as a number.

    Uses explicit None checks rather than `or` chaining so a legitimate 0.0
    reading is not skipped in favour of a later key.
    """
    for key in keys:
        value = to_float(node.get(key))
        if value is not None:
            return value
    return None
