"""The package facade keeps the old single-module import surface working."""

import price_frontier
from price_frontier import api, config_opencode, config_zed, jsonc, pricing, rows


def test_facade_reexports_are_the_home_objects():
    assert price_frontier.blended_per_mtok is pricing.blended_per_mtok
    assert price_frontier._strip_jsonc is jsonc._strip_jsonc
    assert price_frontier.SessionFactory is api.SessionFactory
    assert price_frontier.Settings is rows.Settings
    assert price_frontier.apply_opencode_update is config_opencode.apply_opencode_update
    assert price_frontier.apply_zed_update is config_zed.apply_zed_update


def test_facade_exposes_app():
    assert callable(price_frontier.app)
