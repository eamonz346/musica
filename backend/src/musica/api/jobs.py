"""Job lifecycle, SSE streaming, retry, cancel, and v2.0 multi-version Stage 7 remake endpoints."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from musica.api.deps import AppContainer, get_container
from musica.domain.models import (
    AIRemakeSuggestRequest,
    CreateRemakeVersionRequest,
    JobConfig,
    JobEvent,
    JobManifest,
    JobSummary,
    MidiPreviewRequest,
    RemakeArrangementPlan,
    RemakeVersionRecord,
    TrackTimbreUpdateRequest,
    UpdateRemakeVersionRequest,
)
from musica.domain.timbres import AuditionResponse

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
    request: Request,
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    if container.repo.get(job_id) is None:
        raise HTTPException(status_code=404, detail=f"任务不存在: {job_id}")

    async def _event_gen() -> AsyncIterator[str]:
        sub = container.events.subscribe(job_id)

        async def _next_event() -> JobEvent:
            return await sub.__anext__()

        try:
            while not container.shutdown_event.is_set():
                if await request.is_disconnected():
                    return
                next_task: asyncio.Task[JobEvent] = asyncio.create_task(_next_event())
                stop_task: asyncio.Task[bool] = asyncio.create_task(
                    container.shutdown_event.wait()
                )
                done, pending = await asyncio.wait(
                    {next_task, stop_task},
                    timeout=15.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                if stop_task in done or container.shutdown_event.is_set():
                    return
                if next_task in done:
                    try:
                        event = next_task.result()
                    except StopAsyncIteration:
                        return
                    yield f"event: {event.event_type}\ndata: {event.model_dump_json()}\n\n"
                else:
                    yield ": keep-alive\n\n"
        except asyncio.CancelledError:
            return
        finally:
            aclose = getattr(sub, "aclose", None)
            if callable(aclose):
                await aclose()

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


@router.post("/{job_id}/remake/ai-suggest", response_model=RemakeArrangementPlan)
async def ai_suggest_remake_plan(
    job_id: str,
    req: AIRemakeSuggestRequest,
    container: AppContainer = Depends(get_container),
) -> RemakeArrangementPlan:
    return await container.orchestrator.ai_suggest_remake_plan(job_id, req)


@router.get("/{job_id}/remake/versions", response_model=list[RemakeVersionRecord])
async def list_remake_versions(
    job_id: str,
    container: AppContainer = Depends(get_container),
) -> list[RemakeVersionRecord]:
    return container.orchestrator.list_remake_versions(job_id)


@router.post("/{job_id}/remake/versions", response_model=RemakeVersionRecord, status_code=201)
async def create_remake_version(
    job_id: str,
    req: CreateRemakeVersionRequest,
    container: AppContainer = Depends(get_container),
) -> RemakeVersionRecord:
    return await container.orchestrator.create_remake_version(job_id, req)


@router.put("/{job_id}/remake/versions/{version_id}", response_model=RemakeVersionRecord)
async def update_remake_version(
    job_id: str,
    version_id: str,
    req: UpdateRemakeVersionRequest,
    container: AppContainer = Depends(get_container),
) -> RemakeVersionRecord:
    return await container.orchestrator.update_and_render_remake_version(job_id, version_id, req)


@router.delete("/{job_id}/remake/versions/{version_id}")
async def delete_remake_version(
    job_id: str,
    version_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    await container.orchestrator.delete_remake_version(job_id, version_id)
    return {"deleted": version_id}


@router.put("/{job_id}/timbres", response_model=JobManifest)
async def update_track_timbres(
    job_id: str,
    req: TrackTimbreUpdateRequest,
    container: AppContainer = Depends(get_container),
) -> JobManifest:
    return await container.orchestrator.update_track_timbres(job_id, req)


@router.post("/{job_id}/preview-midi", response_model=AuditionResponse)
async def preview_job_midi(
    job_id: str,
    req: MidiPreviewRequest,
    container: AppContainer = Depends(get_container),
) -> AuditionResponse:
    return await container.orchestrator.preview_job_midi(job_id, req)
