"""Additional API contract tests: invalid audio, XOR policy rejection, capabilities, and cancel/retry."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from conftest import build_test_adapters

from musica.config import Settings
from musica.domain.enums import JobStatus
from musica.main import create_app


@pytest.mark.asyncio
async def test_api_rejects_illegal_dual_ai_policy_and_bad_audio(tmp_path: Path) -> None:
    settings = Settings(MUSICA_DATA_DIR=tmp_path / "data")
    app = create_app(settings, adapter_overrides=build_test_adapters())
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Capabilities endpoint works cleanly
        cap = await client.get("/api/v1/system/capabilities")
        assert cap.status_code == 200
        body = cap.json()
        assert len(body["adapters"]) == 7

        # 2. Dual-AI illegal policy rejected with 422
        bad_policy = await client.post(
            "/api/v1/jobs",
            files={"file": ("test.wav", b"RIFF0000WAVE", "audio/wav")},
            data={"config_json": json.dumps({"review_policy": "gemini_plus_gpt63a"})},
        )
        assert bad_policy.status_code == 422

        # 3. Unsupported file format rejected with 400
        bad_ext = await client.post(
            "/api/v1/jobs",
            files={"file": ("evil.exe", b"MZ...", "application/octet-stream")},
            data={"config_json": json.dumps({"review_policy": "human_only"})},
        )
        assert bad_ext.status_code == 400
        assert bad_ext.json()["error_code"] == "ERR_INVALID_AUDIO"


@pytest.mark.asyncio
async def test_api_cancel_and_breakpoint_retry(tmp_path: Path) -> None:
    settings = Settings(MUSICA_DATA_DIR=tmp_path / "data")
    app = create_app(settings, adapter_overrides=build_test_adapters())
    orch = app.state.container.orchestrator
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/jobs",
            files={"file": ("track.wav", b"RIFF0000WAVE", "audio/wav")},
            data={"config_json": json.dumps({"review_policy": "human_only"})},
        )
        assert resp.status_code == 201
        job_id = resp.json()["job_id"]
        await orch.wait_until_idle(job_id)

        # Cancel while paused in REVIEW_HUMAN_PENDING
        c_resp = await client.post(f"/api/v1/jobs/{job_id}/cancel")
        assert c_resp.status_code == 200
        assert c_resp.json()["status"] == JobStatus.CANCELLED.value

        # Breakpoint retry from Stage 4
        r_resp = await client.post(f"/api/v1/jobs/{job_id}/retry?from_stage=4")
        assert r_resp.status_code == 200
        manifest = await orch.wait_until_idle(job_id)
        assert manifest.status == JobStatus.REVIEW_HUMAN_PENDING
