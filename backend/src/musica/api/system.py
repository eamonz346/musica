"""System health, capability discovery, and runtime AI provider configuration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from musica.ai_providers import (
    AIProviderId,
    AIProviderPublicConfig,
    AIProviderSmokeTestRequest,
    AIProviderUpdateRequest,
    SmokeTestResult,
    run_ai_provider_smoke_test,
)
from musica.api.deps import AppContainer, get_container
from musica.domain.models import SystemCapabilities

router = APIRouter(prefix="/api/v1/system", tags=["system"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/capabilities", response_model=SystemCapabilities)
async def capabilities(container: AppContainer = Depends(get_container)) -> SystemCapabilities:
    return container.registry.system_capabilities(container.settings)


@router.get("/ai-providers", response_model=dict[str, AIProviderPublicConfig])
async def get_ai_providers(
    container: AppContainer = Depends(get_container),
) -> dict[str, AIProviderPublicConfig]:
    return container.ai_store.list_public(container.settings)


@router.put("/ai-providers/{provider}", response_model=AIProviderPublicConfig)
async def update_ai_provider(
    provider: AIProviderId,
    req: AIProviderUpdateRequest,
    container: AppContainer = Depends(get_container),
) -> AIProviderPublicConfig:
    try:
        return container.ai_store.upsert(provider, req, container.settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/ai-providers/{provider}", response_model=AIProviderPublicConfig)
async def clear_ai_provider(
    provider: AIProviderId,
    container: AppContainer = Depends(get_container),
) -> AIProviderPublicConfig:
    return container.ai_store.clear(provider, container.settings)


@router.post("/ai-providers/{provider}/smoke-test", response_model=SmokeTestResult)
async def smoke_test_ai_provider(
    provider: AIProviderId,
    req: AIProviderSmokeTestRequest,
    container: AppContainer = Depends(get_container),
) -> SmokeTestResult:
    existing = container.ai_store.resolve(provider, container.settings)
    api_key = (req.api_key or "").strip()
    if not api_key and req.copy_api_key_from is not None:
        api_key = container.ai_store.resolve(req.copy_api_key_from, container.settings).api_key
    if not api_key:
        api_key = existing.api_key
    if not api_key:
        raise HTTPException(status_code=400, detail="请先填写 API Key 再执行冒烟测试")

    try:
        return await run_ai_provider_smoke_test(
            provider=provider,
            base_url=req.base_url,
            api_key=api_key,
            model=req.model,
            api_protocol=req.api_protocol,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
