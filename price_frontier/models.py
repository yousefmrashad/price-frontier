from __future__ import annotations

from enum import Enum

API_BASE = "https://openrouter.ai/api/v1"
MODELS_URL = f"{API_BASE}/models"
USER_AGENT = "price-frontier/0.1.0"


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
