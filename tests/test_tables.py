"""Tests for the pure functions. No network, no CLI."""

from typing import Any

from price_frontier import (
    hover_text,
    retention_label,
    retention_mark,
)


class TestRetentionLabels:
    def test_label(self):
        assert retention_label(True) == "zero-retention"
        assert retention_label(False) == "retains"
        assert retention_label(None) == "unknown"

    def test_mark(self):
        assert retention_mark(True) == "yes"
        assert retention_mark(False) == "no"
        assert retention_mark(None) == "?"

    def test_hover_shows_retention(self):
        base: dict[str, Any] = {
            "id": "m",
            "provider_name": "P",
            "intelligence_index": 40.0,
            "context_length": 1000,
            "provider_blended_per_mtok": 1.0,
            "model_blended_per_mtok": 2.0,
            "delta_vs_model": -1.0,
            "throughput_p50": 10.0,
            "throughput_percentiles": {},
        }
        assert "zero-retention" in hover_text({**base, "zdr": True})
        assert "retains" in hover_text({**base, "zdr": False})
