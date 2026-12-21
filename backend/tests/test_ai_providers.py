"""Unit & API contract tests for runtime AI provider config (no default URL), smoke tests, and model selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import build_test_adapters

from musica.ai_providers import (
    AIProviderStore,
    AIProviderUpdateRequest,
    normalize_openai_base_url,
    run_ai_provider_smoke_test,
    split_gemini_base_url,
    validate_base_url,
)
from musica.config import Settings
from musica.domain.enums import ReviewPolicy
from musica.main import create_app


def test_settings_have_no_default_base_urls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither Gemini nor GPT may fall back to a hardcoded default base URL."""
    for var in (
        "GEMINI_BASE_URL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GPT63A_BASE_URL",
        "GPT63A_API_KEY",
        "GPT63A_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None, MUSICA_DATA_DIR=tmp_path / "data")  # type: ignore[call-arg]
    assert settings.gemini_base_url is None
    assert settings.gpt63a_base_url is None
    assert settings.gemini_model is None
    assert settings.gpt63a_model is None

    with pytest.raises(ValueError, match="不提供默认 URL"):
        validate_base_url("")
    with pytest.raises(ValueError, match="http:// 或 https://"):
        validate_base_url("api.example.com/v1")

    assert normalize_openai_base_url("https://relay.example.com/v1/chat/completions") == (
        "https://relay.example.com/v1"
    )
    assert split_gemini_base_url("https://gemini.proxy.test/v1beta/") == (
        "https://gemini.proxy.test",
        "v1beta",
    )
    assert split_gemini_base_url("https://gemini.proxy.test") == (
        "https://gemini.proxy.test",
        "v1beta",
    )


@pytest.mark.asyncio
async def test_smoke_test_openai_compatible_discovers_models_and_retries_max_completion_tokens() -> None:
    """GPT smoke test lists models, probes chat/completions, and adapts for reasoning models."""
    seen_chat_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test-gpt-1234"
        if request.method == "GET" and request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "text-embedding-3-small"},
                        {"id": "gpt-4o"},
                        {"id": "gpt-4o-mini"},
                        {"id": "gpt-5"},
                    ]
                },
            )
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_chat_bodies.append(body)
            if "max_tokens" in body:
                return httpx.Response(
                    400,
                    json={"error": {"message": "Unsupported parameter: max_tokens, use max_completion_tokens"}},
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "OK"}}]},
            )
        return httpx.Response(404)

    res = await run_ai_provider_smoke_test(
        provider="gpt63a",
        base_url="https://custom-gpt.example.test/v1",
        api_key="sk-test-gpt-1234",
        transport=httpx.MockTransport(handler),
    )

    assert res.ok is True
    assert res.models_discovered is True
    assert res.protocol_used == "openai_compatible"
    assert res.tested_model == "gpt-4o-mini"
    assert res.reply_preview == "OK"
    assert res.latency_ms is not None and res.latency_ms >= 1
    assert "gpt-4o" in res.available_models
    assert "gpt-5" in res.recommended_models
    assert "text-embedding-3-small" not in res.recommended_models
    assert len(seen_chat_bodies) == 2
    assert "max_completion_tokens" in seen_chat_bodies[1]


@pytest.mark.asyncio
async def test_smoke_test_gemini_native_and_auto_openai_fallback() -> None:
    """Gemini smoke test supports native Gemini endpoints AND auto-detects OpenAI-compatible relays."""

    def native_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "gem-key-9999"
        if request.method == "GET" and request.url.path == "/v1beta/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/embedding-001",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                        {
                            "name": "models/gemini-2.5-pro",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-2.5-flash",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                    ]
                },
            )
        if request.method == "POST" and request.url.path == "/v1beta/models/gemini-2.5-flash:generateContent":
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "OK"}]}}]},
            )
        return httpx.Response(404)

    native_res = await run_ai_provider_smoke_test(
        provider="gemini",
        base_url="https://gemini-proxy.example.test",
        api_key="gem-key-9999",
        api_protocol="auto",
        transport=httpx.MockTransport(native_handler),
    )
    assert native_res.ok is True
    assert native_res.protocol_used == "gemini_native"
    assert native_res.tested_model == "gemini-2.5-flash"
    assert native_res.available_models == ["gemini-2.5-pro", "gemini-2.5-flash"]

    # Now verify OpenAI-compatible relay auto-detection for Gemini
    def relay_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models" and request.headers.get("Authorization") == "Bearer relay-key":
            return httpx.Response(
                200,
                json={"data": [{"id": "gemini-2.5-pro"}, {"id": "gpt-4o"}]},
            )
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "OK"}}]},
            )
        return httpx.Response(404)

    relay_res = await run_ai_provider_smoke_test(
        provider="gemini",
        base_url="https://oneapi.example.test/v1",
        api_key="relay-key",
        api_protocol="auto",
        transport=httpx.MockTransport(relay_handler),
    )
    assert relay_res.ok is True
    assert relay_res.protocol_used == "openai_compatible"
    assert relay_res.tested_model == "gemini-2.5-pro"
    assert "gemini-2.5-pro" in relay_res.recommended_models
    assert "gpt-4o" in relay_res.available_models


@pytest.mark.asyncio
async def test_api_ai_provider_crud_persistence_and_job_gating(tmp_path: Path) -> None:
    """Configuring via API unlocks capabilities, masks keys, copies keys across providers, and gates jobs."""
    settings = Settings(_env_file=None, MUSICA_DATA_DIR=tmp_path / "data")  # type: ignore[call-arg]
    app = create_app(settings, adapter_overrides=build_test_adapters())
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Initially unconfigured -> capabilities false, job creation with Gemini rejected
        caps0 = (await client.get("/api/v1/system/capabilities")).json()
        assert caps0["ai_providers"] == {"gemini": False, "gpt63a": False}
        assert caps0["ai_provider_models"] == {}

        rejected = await client.post(
            "/api/v1/jobs",
            files={"file": ("song.wav", b"RIFF0000WAVE", "audio/wav")},
            data={"config_json": json.dumps({"review_policy": ReviewPolicy.AI_GEMINI_ONLY.value})},
        )
        assert rejected.status_code == 400
        assert rejected.json()["error_code"] == "ERR_AI_PROVIDER_UNCONFIGURED"

        # 2. Invalid base_url rejected with 400
        bad_url = await client.put(
            "/api/v1/system/ai-providers/gemini",
            json={"base_url": "not-a-url", "api_key": "secret", "model": "gemini-2.5-pro"},
        )
        assert bad_url.status_code == 400

        # 3. Save Gemini config after user selects a model
        put_gem = await client.put(
            "/api/v1/system/ai-providers/gemini",
            json={
                "base_url": "https://relay.example.test/v1",
                "api_key": "sk-secret-gemini-9876",
                "model": "gemini-2.5-pro",
                "api_protocol": "openai_compatible",
                "available_models": ["gemini-2.5-pro", "gemini-2.5-flash", "gpt-4o"],
            },
        )
        assert put_gem.status_code == 200
        gem_body = put_gem.json()
        assert gem_body["configured"] is True
        assert gem_body["has_api_key"] is True
        assert "sk-secret-gemini-9876" not in json.dumps(gem_body)
        assert gem_body["api_key_masked"] == "sk-s••••9876"
        assert gem_body["model"] == "gemini-2.5-pro"

        # 4. Copy API key server-side from Gemini to GPT and choose gpt-4o
        put_gpt = await client.put(
            "/api/v1/system/ai-providers/gpt63a",
            json={
                "base_url": "https://relay.example.test/v1",
                "copy_api_key_from": "gemini",
                "model": "gpt-4o",
                "available_models": ["gpt-4o", "gpt-4o-mini"],
            },
        )
        assert put_gpt.status_code == 200
        gpt_body = put_gpt.json()
        assert gpt_body["configured"] is True
        assert gpt_body["api_key_masked"] == "sk-s••••9876"
        assert gpt_body["model"] == "gpt-4o"

        # 5. Capabilities immediately reflect both providers & user-chosen models
        caps1 = (await client.get("/api/v1/system/capabilities")).json()
        assert caps1["ai_providers"] == {"gemini": True, "gpt63a": True}
        assert caps1["ai_provider_models"] == {"gemini": "gemini-2.5-pro", "gpt63a": "gpt-4o"}

        # 6. Partial update (switch model without resending API key) preserves saved key
        switch_model = await client.put(
            "/api/v1/system/ai-providers/gemini",
            json={
                "base_url": "https://relay.example.test/v1",
                "model": "gemini-2.5-flash",
                "api_protocol": "openai_compatible",
            },
        )
        assert switch_model.status_code == 200
        assert switch_model.json()["configured"] is True
        assert switch_model.json()["model"] == "gemini-2.5-flash"

        # 7. Verify SQLite persistence across fresh store instance
        fresh_store = AIProviderStore(settings.db_path)
        resolved = fresh_store.resolve("gemini", settings)
        assert resolved.api_key == "sk-secret-gemini-9876"
        assert resolved.model == "gemini-2.5-flash"
        assert resolved.resolved_protocol() == "openai_compatible"

        # 8. Clear Gemini config -> capabilities revert to False
        del_gem = await client.delete("/api/v1/system/ai-providers/gemini")
        assert del_gem.status_code == 200
        assert del_gem.json()["configured"] is False
        caps2 = (await client.get("/api/v1/system/capabilities")).json()
        assert caps2["ai_providers"]["gemini"] is False
        assert "gemini" not in caps2["ai_provider_models"]


def test_store_upsert_without_model_is_not_configured(tmp_path: Path) -> None:
    """Having base_url + api_key without user-selected model keeps configured=False."""
    settings = Settings(_env_file=None, MUSICA_DATA_DIR=tmp_path / "data")  # type: ignore[call-arg]
    store = AIProviderStore(settings.db_path)
    pub = store.upsert(
        "gpt63a",
        AIProviderUpdateRequest(base_url="https://relay.example.test/v1", api_key="sk-1234567890", model=""),
        settings,
    )
    assert pub.has_api_key is True
    assert pub.configured is False
