"""Job lifecycle, SSE streaming, retry, cancel, and Stage 7 fast-remake endpoints."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from musica.api.deps import AppContainer, get_container
from musica.domain.models import JobConfig, JobManifest, JobSummary, RemakeOverrideRequest

router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


@router.post("", response_model=JobManifest, status_code=201)
async def create_job(
    file: UploadFile = File(...),
    config_json: str = Form(default="{}"),
    container: AppContainer = Depends(get_container),
) -> JobManifest:
    try:
        config = JobConfig.model_validate(json.loads(config_json))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=f"非法任务配置: {exc}") from exc

    max_bytes = container.settings.max_upload_mb * 1024 * 1024
    audio_bytes = await file.read(max_bytes + 1)
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="上传的音频文件为空")
    if len(audio_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"音频文件超过上限 ({container.settings.max_upload_mb} MB)",
        )

    filename = file.filename or "upload.wav"
    return await container.orchestrator.create_job(
        filename=filename,
        audio_bytes=audio_bytes,
        config=config,
    )


@router.get("", response_model=list[JobSummary])
async def list_jobs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    container: AppContainer = Depends(get_container),
) -> list[JobSummary]:
    return container.repo.list_summaries(limit=limit, offset=offset)


@router.get("/{job_id}", response_model=JobManifest)
async def get_job(
    job_id: str,
    container: AppContainer = Depends(get_container),
) -> JobManifest:
    manifest = container.repo.get(job_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"任务不存在: {job_id}")
    return manifest


@router.get("/{job_id}/events")
async def stream_job_events(
    job_id: str,
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    if container.repo.get(job_id) is None:
        raise HTTPException(status_code=404, detail=f"任务不存在: {job_id}")

    async def _event_gen() -> AsyncIterator[str]:
        sub = container.events.subscribe(job_id)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(sub.__anext__(), timeout=15.0)
                    yield f"event: {event.event_type}\ndata: {event.model_dump_json()}\n\n"
                except TimeoutError:
                    yield ": keep-alive\n\n"
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/{job_id}/cancel", response_model=JobManifest)
async def cancel_job(
    job_id: str,
    container: AppContainer = Depends(get_container),
) -> JobManifest:
    return await container.orchestrator.cancel_job(job_id)


@router.post("/{job_id}/retry", response_model=JobManifest)
async def retry_job(
    job_id: str,
    from_stage: int | None = Query(default=None, ge=1, le=7),
    container: AppContainer = Depends(get_container),
) -> JobManifest:
    return await container.orchestrator.retry_job(job_id, from_stage=from_stage)


@router.post("/{job_id}/remake", response_model=JobManifest)
async def trigger_remake(
    job_id: str,
    override: RemakeOverrideRequest,
    container: AppContainer = Depends(get_container),
) -> JobManifest:
    return await container.orchestrator.trigger_remake_override(job_id, override)
