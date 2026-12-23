"""System health, capability discovery, Timbre/Voice catalog, Seed-VC reference upload, and AI provider endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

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
from musica.domain.timbres import (
    AuditionResponse,
    SampleAuditionRequest,
    TimbreCatalog,
    VCReferenceInfo,
)
from musica.timbre_service import (
    build_timbre_catalog,
    render_sample_audition,
    save_uploaded_vc_reference,
)

router = APIRouter(prefix="/api/v1/system", tags=["system"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/capabilities", response_model=SystemCapabilities)
async def capabilities(container: AppContainer = Depends(get_container)) -> SystemCapabilities:
    return container.registry.system_capabilities(container.settings)


@router.get("/timbres", response_model=TimbreCatalog)
async def get_timbre_catalog(container: AppContainer = Depends(get_container)) -> TimbreCatalog:
    return build_timbre_catalog(container.settings)


@router.post("/timbres/audition-sample", response_model=AuditionResponse)
async def audition_timbre_sample(
    req: SampleAuditionRequest,
    container: AppContainer = Depends(get_container),
) -> AuditionResponse:
    try:
        return await render_sample_audition(
            container.settings,
            container.orchestrator.runner,
            req,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"音色样音渲染失败: {exc}") from exc


@router.post("/timbres/vc-references", response_model=VCReferenceInfo, status_code=201)
async def upload_vc_reference(
    file: UploadFile = File(...),
    label: str | None = Form(default=None),
    container: AppContainer = Depends(get_container),
) -> VCReferenceInfo:
    data = await file.read(30 * 1024 * 1024)
    if not data:
        raise HTTPException(status_code=400, detail="上传的参考音频为空")
    try:
        return await save_uploaded_vc_reference(
            container.settings,
            container.orchestrator.runner,
            filename=file.filename or "reference.wav",
            file_bytes=data,
            label=label,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"保存参考干声失败: {exc}") from exc


@router.get("/timbres/vc-references/{filename}")
async def get_vc_reference_audio(
    filename: str,
    container: AppContainer = Depends(get_container),
) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="非法文件名")
    ref_dir = container.settings.vc_references_dir.resolve()
    target = (ref_dir / filename).resolve()
    if not target.is_relative_to(ref_dir) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="参考音频不存在")
    media_type = "audio/mpeg" if target.suffix.lower() == ".mp3" else "audio/wav"
    return FileResponse(target, media_type=media_type)


@router.get("/timbres/cache/{filename}")
async def get_timbre_cache_audio(
    filename: str,
    container: AppContainer = Depends(get_container),
) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="非法文件名")
    cache_dir = (container.settings.data_dir / "_timbre_cache").resolve()
    target = (cache_dir / filename).resolve()
    if not target.is_relative_to(cache_dir) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="试听音频不存在或已过期")
    media_type = "audio/mpeg" if target.suffix.lower() == ".mp3" else "audio/wav"
    return FileResponse(target, media_type=media_type)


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
