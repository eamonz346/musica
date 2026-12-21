"""Safe artifact download & Range-capable audio streaming endpoint."""

from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from musica.api.deps import AppContainer, get_container

router = APIRouter(prefix="/api/v1/jobs", tags=["artifacts"])

_EXTRA_MIMES: dict[str, str] = {
    ".musicxml": "application/vnd.recordare.musicxml+xml",
    ".mid": "audio/midi",
    ".midi": "audio/midi",
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".mscz": "application/octet-stream",
    ".png": "image/png",
    ".json": "application/json",
}


@router.get("/{job_id}/artifacts/{relpath:path}")
async def get_artifact(
    job_id: str,
    relpath: str,
    container: AppContainer = Depends(get_container),
) -> FileResponse:
    root = container.repo.job_dir(job_id).resolve()
    if not root.exists():
        raise HTTPException(status_code=404, detail=f"任务工作区不存在: {job_id}")
    target = (root / relpath).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(status_code=404, detail=f"产物文件不存在或路径非法: {relpath}")

    media_type = _EXTRA_MIMES.get(target.suffix.lower()) or mimetypes.guess_type(str(target))[0]
    # Starlette FileResponse natively supports HTTP Range headers for audio scrubbing
    return FileResponse(
        path=Path(target),
        media_type=media_type or "application/octet-stream",
        filename=target.name,
    )
