"""End-to-end API & 7-stage state machine tests (including v2.0 multi-version remake & Max Retry = 2)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from conftest import build_test_adapters

from musica.config import Settings
from musica.domain.enums import JobStatus, ReviewPolicy
from musica.main import create_app


def _make_wav_bytes(duration: float = 2.0) -> bytes:
    sr = 44100
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    wave = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, np.stack([wave, wave], axis=1), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_e2e_single_ai_fail_patch_retry_then_pass(tmp_path: Path) -> None:
    """Tests: Stage 1-4 -> Gemini Round 0 FAIL -> ScorePatch -> Round 1 PASS -> Parallel Stage 6 & 7 v1."""
    settings = Settings(
        MUSICA_DATA_DIR=tmp_path / "data",
        GEMINI_BASE_URL="https://gemini.mock.local",
        GEMINI_API_KEY="test-key",
        GEMINI_MODEL="gemini-2.5-pro",
    )
    app = create_app(settings, adapter_overrides=build_test_adapters(ai_fail_until_round=1))
    orch = app.state.container.orchestrator
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/jobs",
            files={"file": ("demo.wav", _make_wav_bytes(), "audio/wav")},
            data={"config_json": json.dumps({"review_policy": ReviewPolicy.AI_GEMINI_ONLY.value})},
        )
        assert resp.status_code == 201
        job_id = resp.json()["job_id"]

        manifest = await orch.wait_until_idle(job_id)
        assert manifest.status == JobStatus.COMPLETED
        assert manifest.retry_round == 1
        assert len(manifest.ai_reports) == 2
        assert manifest.ai_reports[0].verdict.value == "FAIL"
        assert manifest.ai_reports[1].verdict.value == "PASS"
        assert "musicxml" in manifest.exports
        assert "midi" in manifest.exports
        assert "ustx" not in manifest.exports
        assert manifest.remake_output_relpath is not None

        versions_resp = await client.get(f"/api/v1/jobs/{job_id}/remake/versions")
        assert versions_resp.status_code == 200
        assert len(versions_resp.json()) == 1

        xml_resp = await client.get(f"/api/v1/jobs/{job_id}/artifacts/{manifest.exports['musicxml']}")
        assert xml_resp.status_code == 200
        assert b"<score-partwise" in xml_resp.content

        traversal = await client.get(f"/api/v1/jobs/{job_id}/artifacts/../../musica.db")
        assert traversal.status_code == 404


@pytest.mark.asyncio
async def test_e2e_gpt63a_then_human_patch_pass_and_multi_version_remake(tmp_path: Path) -> None:
    """Tests: 3-choose-2 (gpt6.3a + Human) -> Human PATCH -> Round 1 -> Human PASS -> Create v2 Remake Version."""
    settings = Settings(
        MUSICA_DATA_DIR=tmp_path / "data",
        GPT63A_BASE_URL="https://gpt.mock.local/v1",
        GPT63A_API_KEY="test-key",
        GPT63A_MODEL="gpt-4o",
    )
    app = create_app(settings, adapter_overrides=build_test_adapters(ai_fail_until_round=1))
    orch = app.state.container.orchestrator
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/jobs",
            files={"file": ("song.wav", _make_wav_bytes(), "audio/wav")},
            data={"config_json": json.dumps({"review_policy": ReviewPolicy.GPT63A_THEN_HUMAN.value})},
        )
        assert resp.status_code == 201
        job_id = resp.json()["job_id"]

        manifest = await orch.wait_until_idle(job_id)
        assert manifest.status == JobStatus.REVIEW_HUMAN_PENDING
        assert len(manifest.ai_reports) == 1
        assert manifest.ai_reports[0].provider == "gpt63a"

        pkg_resp = await client.get(f"/api/v1/jobs/{job_id}/review")
        assert pkg_resp.status_code == 200
        pkg = pkg_resp.json()
        first_note = pkg["note_index"]["notes"][0]

        patch_resp = await client.post(
            f"/api/v1/jobs/{job_id}/review/submit",
            json={
                "action": "PATCH",
                "summary": "人工微调音高并采纳 gpt6.3a 建议",
                "apply_ai_suggestions": True,
                "operations": [
                    {
                        "op": "update_note",
                        "track_id": first_note["track_id"],
                        "note_id": first_note["note_id"],
                        "pitch_midi": first_note["pitch_midi"] + 2,
                    }
                ],
            },
        )
        assert patch_resp.status_code == 200

        manifest = await orch.wait_until_idle(job_id)
        assert manifest.status == JobStatus.REVIEW_HUMAN_PENDING
        assert manifest.retry_round == 1

        pass_resp = await client.post(
            f"/api/v1/jobs/{job_id}/review/submit",
            json={"action": "PASS", "summary": "听感与指法确认通过"},
        )
        assert pass_resp.status_code == 200
        manifest = await orch.wait_until_idle(job_id)
        assert manifest.status == JobStatus.COMPLETED

        # Create a second style remake version (WAV) without regressing job COMPLETED status
        v1_list = (await client.get(f"/api/v1/jobs/{job_id}/remake/versions")).json()
        assert len(v1_list) == 1
        v2_plan = v1_list[0]["arrangement_plan"]
        v2_plan["output_format"] = "wav"
        v2_plan["transpose_semitones"] = -2

        v2_resp = await client.post(
            f"/api/v1/jobs/{job_id}/remake/versions",
            json={
                "version_name": "v2 · 降两度抒情版",
                "timbre_mode": "manual",
                "arrangement_plan": v2_plan,
                "auto_render": True,
            },
        )
        assert v2_resp.status_code == 201
        manifest = await orch.wait_until_idle(job_id)
        assert manifest.status == JobStatus.COMPLETED
        assert manifest.remake_output_relpath is not None
        assert manifest.remake_output_relpath.endswith(".wav")
        all_versions = (await client.get(f"/api/v1/jobs/{job_id}/remake/versions")).json()
        assert len(all_versions) == 2


@pytest.mark.asyncio
async def test_e2e_max_retry_exhausted_falls_back_to_human(tmp_path: Path) -> None:
    settings = Settings(
        MUSICA_DATA_DIR=tmp_path / "data",
        GEMINI_BASE_URL="https://gemini.mock.local",
        GEMINI_API_KEY="test-key",
        GEMINI_MODEL="gemini-2.5-pro",
    )
    app = create_app(settings, adapter_overrides=build_test_adapters(ai_fail_until_round=99))
    orch = app.state.container.orchestrator
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/jobs",
            files={"file": ("hard.wav", _make_wav_bytes(), "audio/wav")},
            data={"config_json": json.dumps({"review_policy": ReviewPolicy.AI_GEMINI_ONLY.value})},
        )
        assert resp.status_code == 201
        job_id = resp.json()["job_id"]
        manifest = await orch.wait_until_idle(job_id)
        assert manifest.retry_round == 2
        assert manifest.status == JobStatus.REVIEW_HUMAN_PENDING
        assert any("Max Retry=2" in w for w in manifest.warnings)
