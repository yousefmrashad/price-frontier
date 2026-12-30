"""Tests for the pure functions. No network, no CLI."""

from typing import Any

from price_frontier import (
    hover_text,
    inject_plot_search,
    plot_path,
)


class TestHoverText:
    def row(self, **overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "id": "openai/gpt-6-astra",
            "provider_name": "OpenAI",
            "quantization": "fp8",
            "intelligence_index": 48.0,
            "context_length": 1050000,
            "provider_blended_per_mtok": 1.5,
            "model_blended_per_mtok": 3.0,
            "delta_vs_model": -1.5,
            "throughput_p50": 230.4,
            "throughput_percentiles": {50: 210.0, 95: 280.0},
            "uptime": 0.997,
            "latency": 0.42,
        }
        return {**base, **overrides}

    def test_always_identifies_model_and_provider(self):
        text = hover_text(self.row())
        assert "openai/gpt-6-astra" in text
        assert "OpenAI" in text

    def test_includes_prices_and_percentiles(self):
        text = hover_text(self.row())
        assert "$1.500/Mtok" in text
        assert "$-1.500" in text
        assert "210/280" in text

    def test_omits_unknown_quantization(self):
        assert "quantization" not in hover_text(self.row(quantization="unknown"))

    def test_omits_absent_uptime_and_latency(self):
        text = hover_text(self.row(uptime=None, latency=None))
        assert "uptime" not in text
        assert "latency" not in text

    def test_omits_percentile_line_when_empty(self):
        text = hover_text(self.row(throughput_percentiles={}))
        assert "p50/75" not in text


class TestInjectPlotSearch:
    def test_panel_sits_before_plot_and_script_before_body(self, tmp_path):
        page = tmp_path / "plot.html"
        page.write_text('<html><body><div id="pf-plot"></div></body></html>')
        inject_plot_search(str(page))
        html = page.read_text()
        assert html.index('id="pf-panel"') < html.index('id="pf-plot"')
        assert 'id="pf-search"' in html
        assert html.index("Plotly.restyle") < html.index("</body>")

    def test_filter_removes_points_instead_of_only_shrinking(self, tmp_path):
        # With hoverdistance=-1 a zero-size marker still answers hover, so the
        # filter has to drop x/y/text, not just the marker size.
        page = tmp_path / "plot.html"
        page.write_text('<html><body><div id="pf-plot"></div></body></html>')
        inject_plot_search(str(page))
        script = page.read_text()
        assert "x: [keep.map(" in script
        assert "y: [keep.map(" in script
        assert "text: [keep.map(" in script

    def test_axis_ranges_are_restored_after_filtering(self, tmp_path):
        # Restyling a subset makes plotly autoscale, which would move every
        # point still shown, so the on-screen range is replayed afterwards.
        page = tmp_path / "plot.html"
        page.write_text('<html><body><div id="pf-plot"></div></body></html>')
        inject_plot_search(str(page))
        script = page.read_text()
        assert '"xaxis.range": here.x' in script
        assert '"yaxis.range": here.y' in script
        assert '"xaxis.autorange": false' in script

    def test_clicking_a_point_pins_a_selectable_tooltip(self, tmp_path):
        page = tmp_path / "plot.html"
        page.write_text('<html><body><div id="pf-plot"></div></body></html>')
        inject_plot_search(str(page))
        script = page.read_text()
        assert "plotly_click" in script
        assert "user-select:text" in script

    def test_pin_disables_hover_and_crosshair_until_unpinned(self, tmp_path):
        page = tmp_path / "plot.html"
        page.write_text('<html><body><div id="pf-plot"></div></body></html>')
        inject_plot_search(str(page))
        script = page.read_text()
        assert "hovermode: false" in script
        assert "spikedistance: -1" in script
        assert "xaxis.showspikes" in script
        assert "yaxis.showspikes" in script
        assert 'hovermode: "closest"' in script
        assert "Escape" in script

    def test_leaves_page_without_plot_div_untouched(self, tmp_path):
        page = tmp_path / "plot.html"
        original = "<html><body><p>no chart</p></body></html>"
        page.write_text(original)
        inject_plot_search(str(page))
        assert page.read_text() == original


class TestPlotPath:
    def test_appends_html_when_no_suffix(self):
        assert plot_path("chart") == "chart.html"

    def test_respects_explicit_suffix(self):
        assert plot_path("chart.png") == "chart.png"

    def test_dotted_name_is_not_treated_as_suffixless(self):
        assert plot_path("plot.v2") == "plot.v2"

    def test_handles_directory_prefix(self):
        assert plot_path("out/chart") == "out/chart.html"
