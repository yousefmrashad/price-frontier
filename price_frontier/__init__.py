"""price-frontier: cache-aware blended $/Mtok pricing for OpenRouter.

This package facade re-exports the public names that used to live in the
single-module layout, so `from price_frontier import blended_per_mtok`
(and the `price_frontier:app` console script) keep working.
"""

from .api import (
    SessionFactory,
    base_model_id,
    endpoint_is_zdr,
    endpoint_label,
    fetch_endpoints,
    fetch_models,
    fetch_zdr_keys,
    provider_slug,
    zdr_key,
)
from .cli import app, main, offer_config_update, parse_pareto_selection
from .config_common import provider_pins_for
from .config_opencode import (
    OPENCODE_SCHEMA,
    apply_opencode_update,
    resolve_opencode_config,
    update_opencode_config,
)
from .config_zed import (
    apply_zed_update,
    resolve_zed_config,
    update_zed_config,
    zed_pins_for,
)
from .jsonc import _strip_jsonc
from .models import (
    API_BASE,
    MODELS_URL,
    USER_AGENT,
    ProviderSort,
    Retention,
    SortKey,
    TpsMode,
)
from .output import console, err_console, fail
from .pareto import pareto_offer_rows, pareto_points, plot_points
from .plot import hover_text, inject_plot_search, plot_path, write_plot
from .pricing import (
    PERCENTILE_KEYS,
    TOKENS,
    blended_per_mtok,
    cap_blended,
    first_float,
    intelligence_index,
    parse_percentile,
    primary_throughput,
    throughput_percentiles,
    to_float,
)
from .rows import Settings, build_provider_rows
from .tables import money, retention_label, retention_mark

__all__ = [
    "API_BASE",
    "MODELS_URL",
    "OPENCODE_SCHEMA",
    "PERCENTILE_KEYS",
    "TOKENS",
    "USER_AGENT",
    "ProviderSort",
    "Retention",
    "SessionFactory",
    "Settings",
    "SortKey",
    "TpsMode",
    "_strip_jsonc",
    "app",
    "apply_opencode_update",
    "apply_zed_update",
    "base_model_id",
    "blended_per_mtok",
    "build_provider_rows",
    "cap_blended",
    "console",
    "endpoint_is_zdr",
    "endpoint_label",
    "err_console",
    "fail",
    "fetch_endpoints",
    "fetch_models",
    "fetch_zdr_keys",
    "first_float",
    "hover_text",
    "inject_plot_search",
    "intelligence_index",
    "main",
    "money",
    "offer_config_update",
    "pareto_offer_rows",
    "pareto_points",
    "parse_pareto_selection",
    "parse_percentile",
    "plot_path",
    "plot_points",
    "primary_throughput",
    "provider_pins_for",
    "provider_slug",
    "resolve_opencode_config",
    "resolve_zed_config",
    "retention_label",
    "retention_mark",
    "throughput_percentiles",
    "to_float",
    "update_opencode_config",
    "update_zed_config",
    "write_plot",
    "zdr_key",
    "zed_pins_for",
]
