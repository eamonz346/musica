"""Tests for v2.0 TimbreCatalog (RVC/Seed-VC/SFZ/GM128), 4-style humanizer, AI whitelist arranger, and multi-version DB."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pretty_midi
import pytest
from conftest import build_test_adapters, write_sine_wav
from fastapi.testclient import TestClient

from musica.adapters.base import PipelineError
from musica.adapters.s7_ai_arranger import generate_ai_arrangement_plan
from musica.adapters.s7_remake import HybridRemakeAdapter, _split_midi_by_track
from musica.ai_providers import AIProviderStore, AIProviderUpdateRequest
from musica.config import Settings
from musica.domain.enums import (
    ErrorCode,
    HumanizeStyle,
    ReverbPreset,
    ReviewPolicy,
    SynthBackend,
    TimbreMode,
    TrackRoute,
)
from musica.domain.humanize import humanize_instrument
from musica.domain.models import TrackArrangementEntry
from musica.domain.patch import NoteIndex, TrackIndexInfo
from musica.main import create_app
from musica.timbre_service import (
    apply_gm_programs_to_midi,
    build_timbre_catalog,
    default_studio_sfz_by_track,
    ensure_reverb_ir_wav,
    find_sfizz_bin,
    find_soundfonts,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _make_settings(tmp_path: Path) -> Settings:
    root = _repo_root()
    return Settings(
        MUSICA_DATA_DIR=tmp_path / "data",
        MUSICA_WORKERS_DIR=root / "workers",
        MUSICA_SOUNDFONT_DIR=root / "assets/soundfonts",
        MUSICA_SFZ_DIR=root / "assets/sfz",
        MUSICA_RVC_MODELS_DIR=root / "assets/rvc_models",
        MUSICA_VC_REFERENCES_DIR=root / "assets/vc_references",
    )


def test_v2_timbre_catalog_contains_gm128_sfz_and_vc_references(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    cat = build_timbre_catalog(settings)

    assert len(cat.gm_instruments) == 128
    assert cat.gm_instruments[0].name_en == "Acoustic Grand Piano"
    assert len(cat.drum_kits) >= 8
    assert len(cat.vc_references) >= 3
    ref_ids = {r.id for r in cat.vc_references}
    assert "cc0_soprano_clear" in ref_ids
    assert "cc0_baritone_warm" in ref_ids

    sf_ids = [sf.id for sf in cat.soundfonts]
    assert len(sf_ids) == len(set(sf_ids))
    assert "musescore_general" in sf_ids

    backends = {b.id: b for b in cat.synth_backends}
    assert set(backends.keys()) == {SynthBackend.SFIZZ, SynthBackend.SURGE_XT, SynthBackend.DEXED}
    if find_sfizz_bin(settings):
        assert backends[SynthBackend.SFIZZ].available is True
        assert len(backends[SynthBackend.SFIZZ].presets) >= 4
        sfz_defaults = default_studio_sfz_by_track(settings)
        assert "piano" in sfz_defaults
        assert "drums" in sfz_defaults


def test_four_humanize_styles_transpose_and_reverb_irs(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    for preset in (
        ReverbPreset.ROOM,
        ReverbPreset.PLATE,
        ReverbPreset.HALL,
        ReverbPreset.LOFI_AMBIENT,
    ):
        ir = ensure_reverb_ir_wav(settings, preset)
        assert ir is not None and ir.exists() and ir.stat().st_size > 4096

    inst = pretty_midi.Instrument(program=0, is_drum=False, name="piano")
    # Beat 0.0 and off-beat 8th note at 0.25s (120 BPM -> beat=0.5s -> off-beat 8th is 0.25s)
    inst.notes.append(pretty_midi.Note(velocity=90, pitch=60, start=0.0, end=0.20))
    inst.notes.append(pretty_midi.Note(velocity=90, pitch=64, start=0.25, end=0.45))

    straight = humanize_instrument(
        inst,
        track_id="piano",
        bpm=120.0,
        gm_program=0,
        is_drum=False,
        style=HumanizeStyle.TIGHT_GROOVE,
        transpose_semitones=2,
        bpm_scale=1.0,
    )
    swung = humanize_instrument(
        inst,
        track_id="piano",
        bpm=120.0,
        gm_program=0,
        is_drum=False,
        style=HumanizeStyle.LOFI_SWING,
        transpose_semitones=2,
        bpm_scale=1.0,
    )
    assert straight.notes[0].pitch == 62
    assert swung.notes[1].start > straight.notes[1].start + 0.02  # Swing delayed off-beat 8th!
    assert any(cc.number == 64 for cc in swung.control_changes)

    # Faster tempo scale (1.25x) compresses timeline by 1 / 1.25 = 0.8
    faster = humanize_instrument(
        inst,
        track_id="piano",
        bpm=120.0,
        gm_program=0,
        is_drum=False,
        bpm_scale=1.25,
    )
    assert faster.notes[1].start < 0.23


def test_split_midi_and_sync_gm_programs(tmp_path: Path) -> None:
    mid_path = tmp_path / "multi.mid"
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst_p = pretty_midi.Instrument(program=0, is_drum=False, name="piano")
    inst_p.notes.append(pretty_midi.Note(velocity=85, pitch=60, start=0.0, end=0.5))
    inst_d = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    inst_d.notes.append(pretty_midi.Note(velocity=100, pitch=36, start=0.0, end=0.25))
    pm.instruments.extend([inst_p, inst_d])
    pm.write(str(mid_path))

    plan_tracks = {
        "piano": TrackArrangementEntry(
            track_id="piano", route=TrackRoute.FLUIDSYNTH, gm_program=24, is_drum=False
        ),
        "drums": TrackArrangementEntry(
            track_id="drums", route=TrackRoute.FLUIDSYNTH, gm_program=25, is_drum=True
        ),
    }
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    split = _split_midi_by_track(
        mid_path, split_dir, plan_tracks, transpose_semitones=3, bpm_scale=1.0
    )

    p_mid = pretty_midi.PrettyMIDI(str(split["piano"]))
    d_mid = pretty_midi.PrettyMIDI(str(split["drums"]))
    assert p_mid.instruments[0].program == 24
    assert p_mid.instruments[0].notes[0].pitch == 63  # Transposed +3
    assert d_mid.instruments[0].program == 25
    assert d_mid.instruments[0].notes[0].pitch == 36  # Drum pitch NEVER transposed!

    changed = apply_gm_programs_to_midi(mid_path, {"piano": 40, "drums": 16})
    assert changed is True


@pytest.mark.asyncio
async def test_ai_arranger_whitelist_self_repair_and_zero_template_fallback(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    ai_store = AIProviderStore(settings.db_path)
    ai_store.upsert(
        "gpt63a",
        AIProviderUpdateRequest(
            base_url="https://api.example.com/v1",
            api_key="sk-test-12345678",
            model="gpt-4o",
        ),
        settings,
    )
    cat = build_timbre_catalog(settings)
    # Force seed_vc_available True for catalog whitelist unit test
    cat.seed_vc_available = True
    valid_sfz = cat.synth_backends[0].presets[0].id
    valid_ref = cat.vc_references[0].id

    ni = NoteIndex(
        round=0,
        bpm=110.0,
        duration_sec=4.0,
        tracks=[
            TrackIndexInfo(track_id="vocals", name="Vocals", gm_program=73, note_count=4),
            TrackIndexInfo(track_id="piano", name="Piano", gm_program=0, note_count=6),
        ],
    )

    bad_resp = json.dumps(
        {
            "version_name": "幻觉音色版",
            "vocal_engine": "seed_vc",
            "vocal_model_or_ref": "non_existent_singer_999",
            "transpose_semitones": 0,
            "bpm_scale": 1.0,
            "humanize_style": "lofi_swing",
            "tracks": [
                {"track_id": "vocals", "route": "vocal_seed_vc", "vocal_model_or_ref": "non_existent_singer_999"},
                {"track_id": "piano", "route": "synth_engine", "synth_backend": "sfizz", "synth_preset": "fake/hallucinated.sfz"},
            ],
        }
    )
    good_resp = json.dumps(
        {
            "version_name": "修复后合规版",
            "rationale": "采用真实预置参考干声与录音室 SFZ",
            "vocal_engine": "seed_vc",
            "vocal_model_or_ref": valid_ref,
            "transpose_semitones": 2,
            "bpm_scale": 0.95,
            "humanize_style": "lofi_swing",
            "tracks": [
                {
                    "track_id": "vocals",
                    "route": "vocal_seed_vc",
                    "vocal_model_or_ref": valid_ref,
                    "reverb_preset": "plate",
                    "reverb_mix": 0.25,
                    "eq_preset": "vocal_presence",
                },
                {
                    "track_id": "piano",
                    "route": "synth_engine",
                    "synth_backend": "sfizz",
                    "synth_preset": valid_sfz,
                    "pan": -0.2,
                    "reverb_preset": "room",
                    "reverb_mix": 0.2,
                    "eq_preset": "piano_carve_vocal",
                },
            ],
        }
    )

    # 1. First attempt hallucinates IDs -> self-repair retry succeeds with valid whitelist IDs!
    with patch(
        "musica.adapters.s7_ai_arranger._query_single_llm",
        new=AsyncMock(side_effect=[bad_resp, good_resp]),
    ) as mocked_llm:
        plan = await generate_ai_arrangement_plan(
            settings=settings,
            ai_store=ai_store,
            ai_provider="gpt63a",
            style_prompt="Lo-fi 女声",
            note_index=ni,
            stem_relpaths={"vocals": "02_stems/vocals.wav"},
            catalog=cat,
            timbre_mode=TimbreMode.AI_AUTO,
        )
        assert mocked_llm.call_count == 2
        assert plan.version_name == "修复后合规版"
        assert plan.transpose_semitones == 2
        assert plan.tracks[1].synth_preset == valid_sfz

    # 2. Both attempts fail whitelist -> raises ERR_AI_ARRANGEMENT_INVALID (NO local static template fallback!)
    with (
        patch(
            "musica.adapters.s7_ai_arranger._query_single_llm",
            new=AsyncMock(side_effect=[bad_resp, bad_resp]),
        ),
        pytest.raises(PipelineError) as exc_info,
    ):
        await generate_ai_arrangement_plan(
            settings=settings,
            ai_store=ai_store,
            ai_provider="gpt63a",
            style_prompt="Lo-fi",
            note_index=ni,
            stem_relpaths={"vocals": "02_stems/vocals.wav"},
            catalog=cat,
        )
    assert exc_info.value.code == ErrorCode.AI_ARRANGEMENT_INVALID


def test_multi_version_remake_api_and_vc_reference_upload(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    settings.vc_references_dir = tmp_path / "vc_refs"
    settings.vc_references_dir.mkdir(parents=True, exist_ok=True)
    write_sine_wav(settings.vc_references_dir / "cc0_soprano_clear.wav", 440.0, duration_sec=6.0)

    adapters = build_test_adapters()
    if shutil.which("ffmpeg") and shutil.which("fluidsynth") and find_soundfonts(settings):
        adapters[7] = HybridRemakeAdapter()
    app = create_app(settings=settings, adapter_overrides=adapters)
    sample_wav = tmp_path / "input.wav"
    write_sine_wav(sample_wav, 440.0, duration_sec=3.0)

    with TestClient(app) as client:
        # 1. Upload custom 5~15s Seed-VC reference WAV
        ref_upload_wav = tmp_path / "my_ref.wav"
        write_sine_wav(ref_upload_wav, 330.0, duration_sec=6.5)
        with ref_upload_wav.open("rb") as fh:
            up_res = client.post(
                "/api/v1/system/timbres/vc-references",
                files={"file": ("my_singer.wav", fh, "audio/wav")},
                data={"label": "自录清亮参考"},
            )
        assert up_res.status_code == 201
        uploaded_ref_id = up_res.json()["id"]
        assert uploaded_ref_id.startswith("user_")

        # Seed-VC reference sample audition works directly
        aud_vc = client.post(
            "/api/v1/system/timbres/audition-sample",
            json={"route": "vocal_seed_vc", "vocal_model_or_ref": uploaded_ref_id},
        )
        assert aud_vc.status_code == 200
        assert client.get(aud_vc.json()["audio_url"]).status_code == 200

        # 2. Create job (instrument_lead for fast deterministic API test; real Seed-VC is tested in test_real_audio_stages) -> PASS -> auto-creates v1 in remake_versions!
        with sample_wav.open("rb") as fh:
            create_resp = client.post(
                "/api/v1/jobs",
                files={"file": ("demo.wav", fh, "audio/wav")},
                data={
                    "config_json": json.dumps(
                        {
                            "review_policy": ReviewPolicy.HUMAN_ONLY.value,
                            "remake": {"vocal_engine": "instrument_lead"},
                        }
                    )
                },
            )
        assert create_resp.status_code == 201
        job_id = create_resp.json()["job_id"]

        deadline = time.time() + 15.0
        while time.time() < deadline:
            if client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "REVIEW_HUMAN_PENDING":
                break
            time.sleep(0.1)

        sub = client.post(
            f"/api/v1/jobs/{job_id}/review/submit",
            json={"action": "PASS", "summary": "ok"},
        )
        assert sub.status_code == 200
        deadline = time.time() + 25.0
        while time.time() < deadline:
            if client.get(f"/api/v1/jobs/{job_id}").json()["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.15)

        final_job = client.get(f"/api/v1/jobs/{job_id}").json()
        assert final_job["status"] == "COMPLETED"

        # 3. Verify v1 exists in GET /remake/versions
        v_list = client.get(f"/api/v1/jobs/{job_id}/remake/versions").json()
        assert len(v_list) == 1
        assert v_list[0]["status"] == "COMPLETED"
        v1_id = v_list[0]["version_id"]
        assert f"v_{v1_id}" in (v_list[0]["output_relpath"] or "")

        # 4. Create v2 with transpose=+4, bpm_scale=1.10, lofi_swing, hall reverb while job stays COMPLETED!
        v2_plan = v_list[0]["arrangement_plan"]
        v2_plan["version_name"] = "v2 · 升调摇摆版"
        v2_plan["transpose_semitones"] = 4
        v2_plan["bpm_scale"] = 1.10
        v2_plan["humanize_style"] = "lofi_swing"
        v2_plan["output_format"] = "wav"

        create_v2 = client.post(
            f"/api/v1/jobs/{job_id}/remake/versions",
            json={
                "version_name": "v2 · 升调摇摆版",
                "timbre_mode": "manual",
                "arrangement_plan": v2_plan,
                "auto_render": True,
            },
        )
        assert create_v2.status_code == 201
        v2_id = create_v2.json()["version_id"]

        # Parent job MUST remain COMPLETED while v2 renders and finishes!
        assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "COMPLETED"
        deadline = time.time() + 25.0
        while time.time() < deadline:
            cur_versions = client.get(f"/api/v1/jobs/{job_id}/remake/versions").json()
            v2_rec = next(v for v in cur_versions if v["version_id"] == v2_id)
            if v2_rec["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.15)

        cur_versions = client.get(f"/api/v1/jobs/{job_id}/remake/versions").json()
        assert len(cur_versions) == 2
        v2_rec = next(v for v in cur_versions if v["version_id"] == v2_id)
        assert v2_rec["status"] == "COMPLETED"
        assert v2_rec["output_relpath"].endswith(".wav")

        # 5. Delete v2 and confirm disk folder 07_remake/v_{v2_id} is removed while v1 remains intact
        v2_dir = app.state.container.repo.remake_version_dir(job_id, v2_id)
        assert v2_dir.exists()
        del_res = client.delete(f"/api/v1/jobs/{job_id}/remake/versions/{v2_id}")
        assert del_res.status_code == 200
        assert not v2_dir.exists()
        after_del = client.get(f"/api/v1/jobs/{job_id}/remake/versions").json()
        assert len(after_del) == 1
        assert after_del[0]["version_id"] == v1_id
