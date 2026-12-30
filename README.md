# price-frontier

Cache-aware blended $/Mtok pricing for OpenRouter models and providers.

OpenRouter publishes a `prompt` price per model, but that number rarely
describes what you actually pay. A cache hit costs a fraction of a fresh token,
output tokens cost more than input, and the same model is often cheaper at one
provider than another. `price-frontier` collapses all of that into one
comparable number, at the model level and per provider, then shows the
result as a table, JSON, or an interactive cost-versus-throughput plot.

![Cost vs throughput by model@endpoint](docs/frontier.png)

*Blended $/Mtok against throughput for zero-retention endpoints, generated
with `price-frontier --min-intelligence 34 --descending --plot plot.html
--exclude batch --retention zdr`. Hovering a point in the interactive HTML
names the model@endpoint with the full price and throughput breakdown, and
clicking a point pins its tooltip so the text can be selected; click it again,
click empty plot space, or press Esc to unpin and restore hover.*

## Why blended pricing

The naive reading of a price card assumes every input token is fresh and that
input and output cost the same. Both are usually wrong for an agent workload,
so the blended price is parameterized:

```
writes  = min(hit / reads_per_write, 1 - hit)   # 0 when reads_per_write is 0
blended = hit * cache_read + writes * cache_write
        + (1 - hit - writes) * prompt + output_ratio * completion
```

Defaults reflect a cached agent loop: `--cache-hit-rate 0.85`,
`--output-ratio 0.01`, `--cache-reads-per-write 0` (writes ignored). Raise
`--output-ratio` for chat or summarization. Set `--cache-reads-per-write`
to the number of cache-read tokens you get per cache-write token —
measurable from a bill as read tokens ÷ write tokens — when writes are
worth modeling: a long-lived prefix might reach 99, a cache that expires
between calls might not reach 1. Writes are capped at the misses, since
write tokens cannot exceed uncached tokens. When a provider does not publish
`input_cache_read`, the prompt price is substituted and the row is marked `~`.

## Install

```bash
git clone https://github.com/yousefmrashad/price-frontier
cd price-frontier
uv sync
```

Or run it directly:

```bash
uv run python -m price_frontier --help
```

Requires Python 3.13+.

## Usage

The cheapest models by blended price:

```bash
price-frontier
```

Filter and sort by intelligence index instead:

```bash
price-frontier --min-intelligence 30 --sort intelligence --limit 25
```

Compare providers for the top models. `DELTA` is `provider_blended -
model_blended`, so a negative value means that provider undercuts the model's
own headline price:

```bash
price-frontier --limit 6 --provider-sort delta
```

Write an interactive plot and open it in a browser. Points are searchable by
model or endpoint slug, and the Pareto frontier (nothing faster, cheaper, and
smarter) is drawn over them. Hovering a point names the model and endpoint,
with the full price and throughput breakdown:

```bash
price-frontier --limit 30 --plot frontier.html --provider-sort delta
```

Throughput figures come from OpenRouter's endpoint stats, which require an API
key. Set one for the throughput columns and the plot:

```bash
export OPENROUTER_API_KEY=sk-or-...
```

Machine-readable output:

```bash
price-frontier --limit 20 --json
```

Pin Pareto endpoints in your OpenCode config. `--update-opencode-config`
re-offers every Pareto row numbered (cheapest blended first, throughput
breaking ties) after the tables; enter the numbers you want — comma-separated — and each
becomes a `providers.openrouter.models[<id>].body.provider.order` pin for
that model@endpoint in the global `opencode.jsonc`. The top-level `"model"`
key is never touched. The update is surgical (comments and unrelated keys
survive), validated before writing, backed up to `opencode.jsonc.bak`, and
idempotent: entering the same numbers again changes nothing.

```bash
price-frontier --min-intelligence 34 --update-opencode-config
# Pareto frontier — enter numbers to pin in ~/.config/opencode/opencode.jsonc
#   1. deepseek/deepseek-v4-pro@deepseek/fp8  blended $0.400/Mtok  tps 40  intl 52.0
#   2. ...
# Pareto numbers to write: 1,4
```

Use `--opencode-config PATH` to target a different OpenCode file. The prompt needs a
terminal and is refused with `--json`. A config still using the legacy
top-level `"provider"` key is refused rather than rewritten in a
guessed-at shape.

The same numbered selection can also pin Zed: add `--update-zed-config` and
each entered model@endpoint becomes a custom entry under
`language_models.open_router.available_models` in Zed's global
`settings.json`, with the endpoints in typed (priority) order under
`provider.order` and `allow_fallbacks: false`. Neither editor's
default-model key is touched. Use `--zed-config PATH` to target a different
Zed settings file. Zed shows these as custom models in its picker — select
the pinned entry there for the pin to apply.

## Reading the output

The model table lists each candidate with its intelligence index, context
length, and the blended price alongside the raw `prompt`, `completion`, and
`cache_read` rates it was derived from, so the blend can be checked by hand.

The provider table expands the top models across every endpoint serving them.
Each row is one model@endpoint pair labeled with the endpoint's routing tag
exactly as OpenRouter exposes it (for example `openai/flex`, `baseten/fp4`, or
`google-vertex/global/priority`), so the label can be pasted straight into
provider preferences. The same provider often serves the same model at
different prices and speeds, so those suffixes matter. The same model can
appear several times: `:batch` variants often cost half and serve a small
fraction of the throughput, and Azure mirrors OpenAI at the same price.

| Column | Meaning |
| --- | --- |
| `ENDPOINT` | Routing tag, e.g. `openai/flex` (matches the configurable provider slug) |
| `MODEL_B` / `PROV_B` | Blended $/Mtok at the model level / at this endpoint |
| `DELTA` | `PROV_B - MODEL_B`; negative means the endpoint is cheaper |
| `CR?` | `~` marks an endpoint with no `input_cache_read` price |
| `ZDR` | Zero data retention: `yes`, `no`, or `?` when unreachable |
| `TPS_P50` | Median throughput; the metric used to rank and plot endpoints |
| `INTL` | Artificial Analysis intelligence index |

Filter endpoints by data retention with `--retention zdr` (zero-retention only)
or `--retention non-zdr`. The plot shows one point per model@endpoint row, and
hovering a point names the endpoint.

## Options

| Option | Default | Purpose |
| --- | --- | --- |
| `--cache-hit-rate` | `0.85` | Fraction of input tokens served from cache |
| `--output-ratio` | `0.01` | Output tokens per input token |
| `--cache-reads-per-write` | `0` | Cache-read tokens per cache-write token; `0` ignores writes (writes capped at misses) |
| `--min-intelligence` | none | Drop models below this intelligence index |
| `--with-intelligence-only` | off | Require an intelligence index |
| `--max-blended` | none | Cap blended $/Mtok for models and endpoints |
| `--min-context` | `0` | Minimum context length |
| `--include` / `--exclude` | none | Case-insensitive regex on model id or name |
| `--limit` | `10` | Models to expand per provider |
| `--sort` | `blended` | `blended`, `intelligence`, `prompt`, `context` |
| `--descending` | off | Reverse the sort order |
| `--no-providers` | off | Skip the per-provider join |
| `--provider-limit` | `0` | Cap provider rows per model (`0` = no cap) |
| `--provider-sort` | `provider` | `provider`, `delta`, `model`, `name` (endpoint label) |
| `--retention` | `all` | `all`, `zdr`, or `non-zdr` endpoint data-retention filter |
| `--provider-workers` | `6` | Parallel endpoint requests |
| `--tps` | `p50` | `p50`, `avg`, or `percentiles` for the throughput column |
| `--plot PATH` | none | Write an interactive HTML scatter |
| `--json` | off | Emit JSON instead of a table |
| `--out PATH` | stdout | Write the table/JSON result to PATH instead of stdout (status and prompt output stay on stdout) |
| `--update-opencode-config` | off | After the tables, offer every Pareto row numbered and pin the entered numbers in the global `opencode.jsonc` (interactive only) |
| `--opencode-config PATH` | global `opencode.jsonc` | Config file for `--update-opencode-config` |
| `--update-zed-config` | off | Also pin the entered numbers in Zed's global `settings.json` (`available_models` provider routing) |
| `--zed-config PATH` | global Zed `settings.json` | Config file for `--update-zed-config` |
| `--api-key` | `$OPENROUTER_API_KEY` | OpenRouter key; needed for throughput |
| `--api-base` / `--url` | OpenRouter | Override the API endpoints |
| `--timeout` | `30.0` | Per-request timeout in seconds |

## Development

```bash
uv sync --extra dev
uv run pytest        # 70+ tests, no network
uv run ruff check .
uv run ruff format .
```

The test suite covers the pure functions: the blend arithmetic, percentile
parsing across the several shapes OpenRouter returns, and intelligence-index
discovery at arbitrary nesting depth.

## Notes

Prices and throughputs are read live from the OpenRouter API and change
constantly. Nothing here is cached, so two runs a minute apart can disagree.
Provider pricing varies by plan and region; a blended number computed from list
prices will not match an invoice.

`--api-base` and `--url` are plain HTTP overrides, so the tool is not bound to
OpenRouter, but nothing outside the OpenRouter response shape is tested.

## License

GPL-3.0. See [LICENSE](LICENSE).