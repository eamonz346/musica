"""FastAPI application entrypoint for Musica Orchestrator v2.0."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from musica.adapters.base import BaseAdapter, PipelineError
from musica.api import artifacts, jobs, review, system
from musica.api.deps import build_container
from musica.config import Settings, get_settings
from musica.domain.enums import ErrorCode

_ERROR_HTTP_MAP: dict[ErrorCode, int] = {
    ErrorCode.INVALID_AUDIO: 400,
    ErrorCode.INVALID_REVIEW_POLICY: 422,
    ErrorCode.AI_PROVIDER_UNCONFIGURED: 400,
    ErrorCode.AI_ARRANGEMENT_INVALID: 422,
    ErrorCode.VERSION_NOT_FOUND: 404,
    ErrorCode.INVALID_STATE: 409,
    ErrorCode.PATCH_APPLY_FAILED: 422,
    ErrorCode.ENGINE_NOT_INSTALLED: 503,
}


def create_app(
    settings: Settings | None = None,
    *,
    adapter_overrides: dict[int, BaseAdapter] | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def _lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        app_instance.state.container.shutdown_event.clear()
        try:
            yield
        finally:
            app_instance.state.container.shutdown_event.set()

    app = FastAPI(
        title=cfg.app_name,
        version="2.0.0",
        description="Open-source commercial-safe AI music transcription & v2.0 stylized multi-version remake pipeline",
        lifespan=_lifespan,
    )
    app.state.container = build_container(cfg, adapter_overrides=adapter_overrides)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(PipelineError)
    async def pipeline_error_handler(_request: Request, exc: PipelineError) -> JSONResponse:
        status_code = _ERROR_HTTP_MAP.get(exc.code, 500)
        return JSONResponse(
            status_code=status_code,
            content={"error_code": exc.code.value, "detail": exc.message},
        )

    app.include_router(system.router)
    app.include_router(jobs.router)
    app.include_router(review.router)
    app.include_router(artifacts.router)
    return app


app = create_app()
