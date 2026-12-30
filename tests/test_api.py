"""Tests for the pure functions. No network, no CLI."""

from typing import ClassVar

from helpers import FakeSession

from price_frontier import (
    base_model_id,
    endpoint_is_zdr,
    endpoint_label,
    fetch_endpoints,
    fetch_zdr_keys,
    provider_slug,
    zdr_key,
)


class TestBaseModelId:
    def test_strips_variant_suffix(self):
        assert base_model_id("openai/gpt-5.5:free") == "openai/gpt-5.5"

    def test_no_suffix_is_identity(self):
        assert base_model_id("openai/gpt-5.5") == "openai/gpt-5.5"

    def test_only_splits_on_first_colon(self):
        assert base_model_id("a:b:c") == "a"


class TestZdrKey:
    def test_keeps_variant_suffix(self):
        # The list has separate :tee entries, so variants must not collapse.
        assert zdr_key("openai/gpt-6:tee", "OpenAI", "openai") == (
            "openai/gpt-6:tee",
            "OpenAI",
            "openai",
        )

    def test_missing_tag_normalizes_to_empty(self):
        assert zdr_key("m", "P", None)[2] == ""
        assert zdr_key("m", "P", "")[2] == ""

    def test_missing_provider_normalizes_to_unknown(self):
        assert zdr_key("m", None, "t")[1] == "unknown"


class TestEndpointIsZdr:
    keys: ClassVar[set[tuple[str, str, str]]] = {
        ("z-ai/glm-5.3-flash", "Near AI", "near-ai/fp8"),
        ("z-ai/glm-5.3-flash:tee", "Near AI", "near-ai/fp8"),
    }

    def test_unavailable_list_is_unknown(self):
        assert endpoint_is_zdr(None, "m", "P", "t") is None

    def test_exact_triple_matches(self):
        assert (
            endpoint_is_zdr(
                self.keys, "z-ai/glm-5.3-flash:tee", "Near AI", "near-ai/fp8"
            )
            is True
        )

    def test_variant_falls_back_to_base_entry(self):
        keys = {("openai/gpt-6.2-astra", "OpenAI", "openai")}
        assert (
            endpoint_is_zdr(keys, "openai/gpt-6.2-astra:batch", "OpenAI", "openai")
            is True
        )

    def test_unlisted_is_false(self):
        assert endpoint_is_zdr(set(), "m", "P", "t") is False
        assert endpoint_is_zdr({("other/model", "P", "t")}, "m", "P", "t") is False


class TestEndpointLabel:
    def test_returns_tag_verbatim(self):
        assert endpoint_label("OpenAI", "openai/flex") == "openai/flex"
        assert endpoint_label("BaseTen", "baseten/fp4") == "baseten/fp4"

    def test_keeps_full_nested_qualifier(self):
        assert (
            endpoint_label("Google", "google-vertex/global/priority")
            == "google-vertex/global/priority"
        )

    def test_bare_slug_tag_is_kept(self):
        assert endpoint_label("Azure", "azure") == "azure"
        assert endpoint_label("OpenAI", "openai") == "openai"

    def test_missing_tag_falls_back_to_slugified_name(self):
        assert endpoint_label("Phala", None) == "phala"
        assert endpoint_label("Phala", "") == "phala"
        assert (
            endpoint_label("Claude Platform on AWS", None) == "claude-platform-on-aws"
        )

    def test_missing_provider_uses_tag(self):
        assert endpoint_label(None, "openai/flex") == "openai/flex"


class TestProviderSlug:
    def test_tag_prefix_is_the_slug(self):
        assert provider_slug("OpenAI", "openai/flex") == "openai"
        assert provider_slug("BaseTen", "baseten/fp8/us") == "baseten"

    def test_bare_tag_is_the_slug(self):
        assert provider_slug("Phala", "phala") == "phala"

    def test_missing_tag_slugifies_display_name(self):
        assert provider_slug("Claude Platform on AWS", None) == "claude-platform-on-aws"
        assert provider_slug(None, None) == "unknown"


class TestFetchZdrKeys:
    def test_builds_triple_set(self):
        session = FakeSession(
            {
                "data": [
                    {
                        "model_id": "openai/gpt-5-mini",
                        "provider_name": "OpenAI",
                        "tag": "openai",
                    }
                ]
            }
        )
        assert fetch_zdr_keys(session, "https://x.test", 5.0) == {
            ("openai/gpt-5-mini", "OpenAI", "openai")
        }
        assert session.urls == ["https://x.test/endpoints/zdr"]

    def test_skips_non_dict_entries(self):
        session = FakeSession(
            {"data": ["junk", 7, {"model_id": "m", "provider_name": "P"}]}
        )
        assert fetch_zdr_keys(session) == {("m", "P", "")}

    def test_failure_returns_none(self):
        import requests

        session = FakeSession(exc=requests.RequestException("down"))
        assert fetch_zdr_keys(session) is None

    def test_missing_data_returns_none(self):
        assert fetch_zdr_keys(FakeSession({})) is None
        assert fetch_zdr_keys(FakeSession({"data": {}})) is None


class TestFetchEndpoints:
    def test_queries_the_variant_id_verbatim(self):
        # The variant has its own listing and its own prices; asking for the
        # base id would report base pricing under the variant's name.
        session = FakeSession({"data": {"endpoints": [{"provider_name": "Near AI"}]}})
        endpoints = fetch_endpoints(
            session, "z-ai/glm-5.3-flash:tee", "https://x.test", 5.0
        )
        assert endpoints == [{"provider_name": "Near AI"}]
        assert session.urls == [
            "https://x.test/models/z-ai/glm-5.3-flash:tee/endpoints"
        ]

    def test_plain_id_url_unencoded(self):
        session = FakeSession({"data": {"endpoints": []}})
        fetch_endpoints(session, "openai/gpt-5-mini", "https://x.test", 5.0)
        assert session.urls == ["https://x.test/models/openai/gpt-5-mini/endpoints"]

    def test_missing_endpoints_is_empty(self):
        assert fetch_endpoints(FakeSession({}), "m", "https://x.test", 5.0) == []
        assert (
            fetch_endpoints(
                FakeSession({"data": {"endpoints": "nope"}}), "m", "https://x.test", 5.0
            )
            == []
        )
