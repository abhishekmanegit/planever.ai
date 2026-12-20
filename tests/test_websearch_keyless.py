from __future__ import annotations

from backend.websearch import TavilySearchProvider, _default_providers


def test_tavily_provider_is_keyless() -> None:
    provider = TavilySearchProvider()
    assert provider.name == "tavily-keyless"
    assert provider.enabled
    assert not hasattr(provider, "api_key")


def test_default_providers_are_keyless(monkeypatch) -> None:
    monkeypatch.setenv("ABHIAI_SEARCH_PROVIDER", "auto")
    monkeypatch.setenv("TAVILY_API_KEY", "must-be-ignored")
    providers = _default_providers()
    assert [provider.name for provider in providers] == ["tavily-keyless", "wikipedia"]
