"""Stage 5 Human Review Workbench, instant LilyPond re-engraving, and MuseScore round-trip endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from musica.api.deps import AppContainer, get_container
from musica.domain.models import JobManifest, ReviewPackage
from musica.domain.patch import HumanReviewSubmission, ReEngraveRequest

router = APIRouter(prefix="/api/v1/jobs", tags=["review"])


@router.get("/{job_id}/review", response_model=ReviewPackage)
async def get_review_package(
    job_id: str,
    container: AppContainer = Depends(get_container),
) -> ReviewPackage:
    return container.orchestrator.get_review_package(job_id)


@router.post("/{job_id}/review/submit", response_model=JobManifest)
async def submit_human_review(
    job_id: str,
    submission: HumanReviewSubmission,
    container: AppContainer = Depends(get_container),
) -> JobManifest:
    return await container.orchestrator.submit_human_review(job_id, submission)


@router.post("/{job_id}/score/re-engrave", response_model=ReviewPackage)
async def re_engrave_score(
    job_id: str,
    req: ReEngraveRequest,
    container: AppContainer = Depends(get_container),
) -> ReviewPackage:
    return await container.orchestrator.re_engrave_score(job_id, req)


@router.post("/{job_id}/score/open-musescore")
async def open_in_musescore(
    job_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    return await container.orchestrator.open_in_musescore(job_id)


@router.post("/{job_id}/score/import-score", response_model=ReviewPackage)
async def import_external_score(
    job_id: str,
    file: UploadFile = File(...),
    container: AppContainer = Depends(get_container),
) -> ReviewPackage:
    data = await file.read(20 * 1024 * 1024)
    if not data:
        raise HTTPException(status_code=400, detail="上传的曲谱文件为空")
    return await container.orchestrator.import_external_score(
        job_id,
        filename=file.filename or "edited.musicxml",
        file_bytes=data,
    )
