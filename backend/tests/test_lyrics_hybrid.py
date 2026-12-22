"""Unit & integration tests for hybrid lyrics (ASR primary + soft reference lyrics)."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from conftest import build_test_adapters, write_demo_midi

from musica.adapters.base import AdapterResult, BaseAdapter, StageContext
from musica.adapters.s4_theory import _write_midi_and_musicxml, apply_score_patch
from musica.adapters.s5_ai_review import _compact_note_summary
from musica.adapters.s6_export import ScoreExportAdapter, _note_index_to_jianpu_text, _note_index_to_lrc
from musica.config import Settings
from musica.domain.enums import ExportFormat, IsolationMode, JobStatus, ReviewPolicy, ReviewVerdict
from musica.domain.lyrics import (
    LyricToken,
    align_lyrics_to_notes,
    build_whisper_hotwords,
    build_whisper_initial_prompt,
    parse_reference_lyrics,
    reconcile_asr_with_reference,
    split_asr_words_to_tokens,
)
from musica.domain.models import AdapterHealth, ReviewPackage
from musica.domain.patch import NoteEntry, NoteIndex, ScorePatch, TrackIndexInfo, UpdateNoteOp
from musica.main import create_app


def _tok(text: str, start: float, end: float) -> LyricToken:
    return LyricToken(text=text, start_sec=start, end_sec=end, confidence=0.82, source="asr")


def test_parse_reference_lyrics_strips_metadata_credits_and_expands_lrc() -> None:
    raw = """
[ti:青花瓷]
[ar:周杰伦]
作词：方文山
作曲：周杰伦
[Verse 1]
[00:10.00][01:20.50]天青色等烟雨
[00:14.20]Hello world don't stop
"""
    lines = parse_reference_lyrics(raw)
    assert len(lines) == 3
    assert lines[0].start_sec == 10.0
    assert lines[0].tokens == ["天", "青", "色", "等", "烟", "雨"]
    assert lines[1].start_sec == 14.2
    assert lines[1].tokens == ["Hello", "world", "don't", "stop"]
    assert lines[2].start_sec == 80.5
    assert lines[2].tokens == ["天", "青", "色", "等", "烟", "雨"]

    prompt = build_whisper_initial_prompt(raw)
    assert prompt is not None
    assert "天青色等烟雨" in prompt
    assert "作词" not in prompt


def test_reconcile_excerpt_and_flanked_correction_keeps_asr_structure() -> None:
    """User pastes full lyrics; audio only sings chorus + ad-lib -> only matched spans are refined."""
    full_ref = """
[Verse 1]
素胚勾勒出青花笔锋浓转淡
瓶身描绘的牡丹一如你初妆

[Chorus]
天青色等烟雨 而我在等你
炊烟袅袅升起 隔江千万里
"""
    # Audio only sings "天[错]色等烟雨" + unscripted English ad-lib "yeah oh"
    asr = [
        _tok("天", 1.0, 1.4),
        _tok("清", 1.4, 1.8),  # homophone / single flanked error
        _tok("色", 1.8, 2.2),
        _tok("等", 2.2, 2.6),
        _tok("烟", 2.6, 3.0),
        _tok("雨", 3.0, 3.4),
        # Silence gap > 1.0s -> separate ad-lib phrase
        _tok("yeah", 5.0, 5.4),
        _tok("oh", 5.4, 5.8),
    ]
    reconciled, matched, ratio, warnings = reconcile_asr_with_reference(asr, full_ref)
    assert len(reconciled) == len(asr)
    # Exact ASR timestamps preserved!
    assert [t.start_sec for t in reconciled] == [t.start_sec for t in asr]
    # Chorus line corrected using soft reference ("清" -> "青")
    assert [t.text for t in reconciled[:6]] == ["天", "青", "色", "等", "烟", "雨"]
    assert all(t.source == "asr+ref" for t in reconciled[:6])
    # Unmatched ad-lib untouched (never overwritten by reference text!)
    assert [t.text for t in reconciled[6:]] == ["yeah", "oh"]
    assert all(t.source == "asr" for t in reconciled[6:])
    assert matched == 6
    assert ratio == 0.75
    assert warnings == []


def test_reconcile_ignores_completely_wrong_reference_lyrics() -> None:
    """If user pastes lyrics from a completely different song, ASR output stays 100% intact."""
    wrong_ref = "Yesterday all my troubles seemed so far away"
    asr = [
        _tok("月", 0.5, 0.9),
        _tok("亮", 0.9, 1.3),
        _tok("代", 1.3, 1.7),
        _tok("表", 1.7, 2.1),
        _tok("我", 2.1, 2.5),
        _tok("的", 2.5, 2.9),
        _tok("心", 2.9, 3.3),
    ]
    reconciled, matched, ratio, warnings = reconcile_asr_with_reference(asr, wrong_ref)
    assert [t.text for t in reconciled] == [t.text for t in asr]
    assert matched == 0
    assert ratio == 0.0
    assert any("匹配度较低" in w for w in warnings)


def test_reconcile_chinese_homophones_with_pypinyin() -> None:
    """Multiple consecutive Chinese homophone & singing aspiration errors are fixed via pinyin alignment."""
    ref = "天青色等烟雨 时间怎么偷 谁在用琵琶弹奏 荒烟蔓草的年头"
    asr = [
        _tok("天", 0.0, 0.4),
        _tok("清", 0.4, 0.8),  # qing == qing
        _tok("瑟", 0.8, 1.2),  # se == se
        _tok("等", 1.2, 1.6),
        _tok("烟", 1.6, 2.0),
        _tok("语", 2.0, 2.4),  # yu == yu
        _tok("时", 4.0, 4.4),
        _tok("间", 4.4, 4.8),
        _tok("怎", 4.8, 5.2),
        _tok("么", 5.2, 5.6),
        _tok("抖", 5.6, 6.0),  # dou ~ tou (d/t aspiration confusion)
        _tok("谁", 7.5, 7.9),
        _tok("在", 7.9, 8.3),
        _tok("用", 8.3, 8.7),
        _tok("琵", 8.7, 9.1),
        _tok("的", 9.1, 9.5),  # 2-token bridge
        _tok("盘", 9.5, 9.9),  # pan ~ tan
        _tok("奏", 9.9, 10.3),
        _tok("红", 12.0, 12.4),  # edge-anchored hong ~ huang
        _tok("烟", 12.4, 12.8),
        _tok("蔓", 12.8, 13.2),
        _tok("草", 13.2, 13.6),
        _tok("的", 13.6, 14.0),
        _tok("年", 14.0, 14.4),
        _tok("头", 14.4, 14.8),
    ]
    reconciled, matched, ratio, warnings = reconcile_asr_with_reference(asr, ref)
    assert "".join(t.text for t in reconciled) == "天青色等烟雨时间怎么偷谁在用琵琶弹奏荒烟蔓草的年头"
    assert matched == len(asr)
    assert ratio == 1.0
    assert warnings == []


def test_full_score_lilypond_engraving_standards() -> None:
    """Verify professional Full Score engraving: PianoStaff, bass_8, 2-voice drums without +, R1, marks."""
    from musica.domain.lilypond_engraver import build_full_score_lilypond, build_leadsheet_lilypond
    from musica.domain.patch import ChordEntry

    ni = NoteIndex(
        round=0,
        bpm=74.0,
        time_signature="4/4",
        key_fifths=1,
        key_mode="major",
        engraving_profile="clean",
        duration_sec=8.0,
        tracks=[
            TrackIndexInfo(track_id="vocals", name="Vocals", gm_program=52, note_count=3),
            TrackIndexInfo(track_id="piano", name="Piano", gm_program=0, note_count=2),
            TrackIndexInfo(track_id="bass", name="Bass", gm_program=33, note_count=1),
            TrackIndexInfo(track_id="drums", name="Drums", gm_program=0, is_drum=True, note_count=2),
        ],
        notes=[
            # Bar 1 empty -> centered R1; Bar 2 vocals enter with melisma
            NoteEntry(note_id="v1", track_id="vocals", measure=2, beat=0.0, start_sec=3.243, duration_sec=0.81, pitch_midi=59, lyric="一"),
            NoteEntry(note_id="v2", track_id="vocals", measure=2, beat=1.0, start_sec=4.054, duration_sec=0.81, pitch_midi=62, lyric=None),
            NoteEntry(note_id="v3", track_id="vocals", measure=2, beat=2.0, start_sec=4.865, duration_sec=0.81, pitch_midi=64, lyric="盏"),
            NoteEntry(note_id="p_rh", track_id="piano", measure=2, beat=0.0, start_sec=3.243, duration_sec=1.62, pitch_midi=67),
            NoteEntry(note_id="p_lh", track_id="piano", measure=2, beat=0.0, start_sec=3.243, duration_sec=1.62, pitch_midi=43),
            NoteEntry(note_id="b1", track_id="bass", measure=2, beat=0.0, start_sec=3.243, duration_sec=1.62, pitch_midi=31),
            NoteEntry(note_id="d_hh", track_id="drums", measure=2, beat=0.0, start_sec=3.243, duration_sec=0.405, pitch_midi=42, is_drum=True),
            NoteEntry(note_id="d_bd", track_id="drums", measure=2, beat=0.0, start_sec=3.243, duration_sec=0.405, pitch_midi=36, is_drum=True),
        ],
        chords=[ChordEntry(measure=1, beat=0.0, symbol="G"), ChordEntry(measure=2, beat=0.0, symbol="G")],
    )
    full_ly = build_full_score_lilypond(ni, title="Test Band Score")
    assert "\\new PianoStaff" in full_ly
    assert "\\new StaffGroup" in full_ly
    assert '\\clef "bass_8"' in full_ly
    assert "\\voiceOne" in full_ly and "\\voiceTwo" in full_ly
    assert "hhc" not in full_ly
    assert "hh8" in full_ly or "hh4" in full_ly
    assert "R1" in full_ly
    assert "\\mark \\markup" in full_ly
    assert "__" in full_ly  # melisma extender on "一"

    ls_ly = build_leadsheet_lilypond(ni, title="Test Lead Sheet")
    assert "R1" in ls_ly
    assert "\\mark \\markup" in ls_ly
    assert "__" in ls_ly


def test_reconcile_english_fuzzy_spelling_correction() -> None:
    ref = "Shine bright like a diamond tonight"
    asr = [
        _tok("shyne", 0.2, 0.6),
        _tok("bright", 0.6, 1.0),
        _tok("like", 1.0, 1.3),
        _tok("a", 1.3, 1.5),
        _tok("diamnd", 1.5, 2.0),
        _tok("tonight", 2.0, 2.5),
    ]
    reconciled, matched, ratio, _ = reconcile_asr_with_reference(asr, ref)
    assert [t.text for t in reconciled] == ["Shine", "bright", "like", "a", "diamond", "tonight"]
    assert matched == 6
    assert ratio == 1.0


def test_align_lyrics_patch_musicxml_midi_jianpu_and_lilypond(tmp_path: Path) -> None:
    """Full Stage 4 -> Patch -> MusicXML/MIDI/Jianpu/LRC + real LilyPond PDF verification."""
    ni = NoteIndex(
        round=0,
        bpm=120.0,
        time_signature="4/4",
        key_fifths=0,
        key_mode="major",
        duration_sec=4.0,
        tracks=[
            TrackIndexInfo(track_id="vocals", name="Vocals", gm_program=52, note_count=5),
        ],
        notes=[
            NoteEntry(note_id="vocals_m1_n01", track_id="vocals", measure=1, beat=0.0, start_sec=0.0, duration_sec=0.5, pitch_midi=60),
            NoteEntry(note_id="vocals_m1_n02", track_id="vocals", measure=1, beat=1.0, start_sec=0.5, duration_sec=0.5, pitch_midi=62),
            # Melisma / instrumental note at beat 2 with no token
            NoteEntry(note_id="vocals_m1_n03", track_id="vocals", measure=1, beat=2.0, start_sec=1.0, duration_sec=0.5, pitch_midi=64),
            NoteEntry(note_id="vocals_m1_n04", track_id="vocals", measure=1, beat=3.0, start_sec=1.5, duration_sec=0.5, pitch_midi=67),
            NoteEntry(note_id="vocals_m2_n01", track_id="vocals", measure=2, beat=0.0, start_sec=2.0, duration_sec=0.5, pitch_midi=69),
        ],
    )
    tokens = split_asr_words_to_tokens(
        [
            {"word": "天青", "start": 0.02, "end": 0.96, "probability": 0.9},
            {"word": "don't", "start": 1.52, "end": 1.95, "probability": 0.88},
            {"word": "stop", "start": 2.02, "end": 2.45, "probability": 0.91},
        ]
    )
    ni, aligned_count = align_lyrics_to_notes(ni, tokens)
    assert aligned_count == 4
    assert [n.lyric for n in ni.notes] == ["天", "青", None, "don't", "stop"]

    # Patch: shift pitch on note 1 (must preserve lyric!), edit note 2 lyric, clear note 5 lyric
    patch = ScorePatch(
        source="human",
        round=0,
        verdict=ReviewVerdict.FAIL,
        operations=[
            UpdateNoteOp(track_id="vocals", note_id="vocals_m1_n01", pitch_midi=61),
            UpdateNoteOp(track_id="vocals", note_id="vocals_m1_n02", lyric="晴"),
            UpdateNoteOp(track_id="vocals", note_id="vocals_m2_n01", clear_lyric=True),
        ],
    )
    ni2 = apply_score_patch(ni, patch, new_round=1)
    assert [n.lyric for n in ni2.notes] == ["天", "晴", None, "don't", None]
    assert ni2.notes[0].pitch_midi == 61

    # Write MusicXML + MIDI and assert lyrics exist in both!
    out_mid = tmp_path / "out.mid"
    out_xml = tmp_path / "out.musicxml"
    _write_midi_and_musicxml(ni2, out_mid, out_xml, infer_key=False)
    xml_text = out_xml.read_text(encoding="utf-8")
    assert "<lyric" in xml_text
    assert "<text>天</text>" in xml_text
    assert "<text>晴</text>" in xml_text
    assert "<text>don't</text>" in xml_text

    pm = pretty_midi.PrettyMIDI(str(out_mid))
    decoded_midi_lyrics = [lyr.text.encode("latin-1").decode("utf-8") for lyr in pm.lyrics]
    assert decoded_midi_lyrics == ["天", "晴", "don't"]

    # Check Jianpu source & LRC output
    jp_text = _note_index_to_jianpu_text(ni2)
    assert "L: 天 晴 \"\" \"don't\" \"\"" in jp_text
    lrc = _note_index_to_lrc(ni2)
    assert lrc is not None
    assert "天晴 don't" in lrc

    # If jianpu-ly and lilypond are installed locally, verify real PDF engraving succeeds
    jly = shutil.which("jianpu-ly") or shutil.which("jianpu-ly.py")
    lp = shutil.which("lilypond")
    if jly and lp:
        jp_file = tmp_path / "score_jianpu.txt"
        jp_file.write_text(jp_text, encoding="utf-8")
        r1 = subprocess.run([sys.executable, jly, str(jp_file)], capture_output=True, text=True)
        assert r1.returncode == 0, r1.stderr
        ly_file = tmp_path / "score_jianpu.ly"
        ly_file.write_text(r1.stdout, encoding="utf-8")
        r2 = subprocess.run(
            [lp, "--pdf", "-o", str(tmp_path / "score_jianpu"), str(ly_file)],
            capture_output=True,
            text=True,
        )
        assert r2.returncode == 0, r2.stderr
        assert (tmp_path / "score_jianpu.pdf").exists()
        assert (tmp_path / "score_jianpu.pdf").stat().st_size > 1000
        # Verify JSON serialization round-trip of NoteIndex with lyrics
        assert json.loads(ni2.model_dump_json())["notes"][0]["lyric"] == "天"


class _StubStage3WithVocalASR(BaseAdapter):
    name, stage, license_spdx, isolation_mode = "stub_s3_lyrics", 3, "MIT", IsolationMode.IN_PROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        return AdapterHealth(name=self.name, stage=3, available=True, license_spdx="MIT", isolation_mode=self.isolation_mode)

    async def execute(self, ctx: StageContext) -> AdapterResult:
        out_dir = ctx.job_dir / "03_transcription"
        out_dir.mkdir(parents=True, exist_ok=True)
        vocals_mid = out_dir / "vocals.mid"
        write_demo_midi(
            vocals_mid,
            "vocals",
            [
                (60, 0.0, 0.5, 84),
                (62, 0.5, 1.0, 84),
                (64, 1.0, 1.5, 84),
                (67, 1.5, 2.0, 84),
            ],
            program=52,
        )
        asr_json = out_dir / "lyrics_asr.json"
        asr_json.write_text(
            json.dumps(
                {
                    "language": "zh",
                    "model": "small",
                    "raw_text": "天清色等",
                    "tokens": [
                        {"text": "天", "start_sec": 0.02, "end_sec": 0.45, "confidence": 0.9, "source": "asr"},
                        {"text": "清", "start_sec": 0.52, "end_sec": 0.95, "confidence": 0.72, "source": "asr"},
                        {"text": "色", "start_sec": 1.02, "end_sec": 1.45, "confidence": 0.91, "source": "asr"},
                        {"text": "等", "start_sec": 1.52, "end_sec": 1.95, "confidence": 0.88, "source": "asr"},
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        metrics_path = out_dir / "transcription_metrics.json"
        metrics_path.write_text(
            json.dumps({"vocals": {"note_count": 4, "avg_confidence": 0.85}}), encoding="utf-8"
        )
        return AdapterResult(
            artifacts={
                "vocals": ctx.relpath(vocals_mid),
                "lyrics_asr": ctx.relpath(asr_json),
                "transcription_metrics": ctx.relpath(metrics_path),
            }
        )


@pytest.mark.asyncio
async def test_e2e_api_hybrid_lyrics_soft_reference_and_human_edit(tmp_path: Path) -> None:
    """Full API flow: upload audio + soft reference lyrics -> Stage 4 hybrid align -> Human lyric edit -> Stage 6 export."""
    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    wave = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, np.stack([wave, wave], axis=1), sr, format="WAV", subtype="PCM_16")

    adapters = build_test_adapters()
    adapters[3] = _StubStage3WithVocalASR()
    adapters[6] = ScoreExportAdapter()

    settings = Settings(MUSICA_DATA_DIR=tmp_path / "data")
    app = create_app(settings, adapter_overrides=adapters)
    orch = app.state.container.orchestrator
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/jobs",
            files={"file": ("vocal_demo.wav", buf.getvalue(), "audio/wav")},
            data={
                "config_json": json.dumps(
                    {
                        "review_policy": ReviewPolicy.HUMAN_ONLY.value,
                        "export_formats": [ExportFormat.MUSICXML.value, ExportFormat.MIDI.value],
                        "lyrics": {
                            "enabled": True,
                            "language": "zh",
                            "reference_lyrics": "[Verse 1]\n素胚勾勒\n[Chorus]\n天青色等烟雨",
                        },
                        "remake": {"enabled": False},
                    }
                )
            },
        )
        assert resp.status_code == 201
        job_id = resp.json()["job_id"]

        manifest = await orch.wait_until_idle(job_id)
        assert manifest.status == JobStatus.REVIEW_HUMAN_PENDING

        pkg_resp = await client.get(f"/api/v1/jobs/{job_id}/review")
        assert pkg_resp.status_code == 200
        pkg = pkg_resp.json()
        summary = pkg["lyrics_summary"]
        assert summary["mode"] == "hybrid_ref"
        assert summary["reference_provided"] is True
        assert summary["aligned_note_count"] == 4
        # Soft reference corrected "清" -> "青" without forcing unsung "素胚勾勒" or "烟雨"
        vocal_lyrics = [n["lyric"] for n in pkg["note_index"]["notes"] if n["track_id"] == "vocals"]
        assert vocal_lyrics == ["天", "青", "色", "等"]

        # Human edits 4th note lyric from "等" -> "雨" via PATCH
        fourth_note = [n for n in pkg["note_index"]["notes"] if n["track_id"] == "vocals"][3]
        patch_resp = await client.post(
            f"/api/v1/jobs/{job_id}/review/submit",
            json={
                "action": "PATCH",
                "summary": "微调歌词",
                "operations": [
                    {
                        "op": "update_note",
                        "track_id": "vocals",
                        "note_id": fourth_note["note_id"],
                        "lyric": "雨",
                    }
                ],
            },
        )
        assert patch_resp.status_code == 200
        manifest = await orch.wait_until_idle(job_id)
        assert manifest.status == JobStatus.REVIEW_HUMAN_PENDING
        assert manifest.retry_round == 1

        # Human approves PASS -> Stage 6 exports MusicXML + Jianpu + LRC
        pass_resp = await client.post(
            f"/api/v1/jobs/{job_id}/review/submit",
            json={"action": "PASS", "summary": "确认带歌词曲谱"},
        )
        assert pass_resp.status_code == 200
        manifest = await orch.wait_until_idle(job_id)
        assert manifest.status == JobStatus.COMPLETED
        assert "lyrics_lrc" in manifest.exports
        assert "musicxml" in manifest.exports

        xml_resp = await client.get(f"/api/v1/jobs/{job_id}/artifacts/{manifest.exports['musicxml']}")
        assert "<text>天</text>" in xml_resp.text
        assert "<text>青</text>" in xml_resp.text
        assert "<text>雨</text>" in xml_resp.text

        lrc_resp = await client.get(f"/api/v1/jobs/{job_id}/artifacts/{manifest.exports['lyrics_lrc']}")
        assert "天青色雨" in lrc_resp.text


@pytest.mark.asyncio
async def test_re_engrave_profile_switch_and_external_musicxml_import(tmp_path: Path) -> None:
    """Verify ballad BPM guard, clean<->detailed re-engraving, LilyPond SVG renders, and MusicXML import."""
    from musica.domain.engraver import normalize_ballad_bpm

    # Slow ballad detected at double-time 148 BPM -> halved cleanly to 74 BPM
    slow_notes = [(i * 0.62, i * 0.62 + 0.55, 62 + (i % 5), 82) for i in range(20)]
    fixed_bpm, changed = normalize_ballad_bpm(148.0, slow_notes)
    assert changed is True
    assert fixed_bpm == 74.0

    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    wave = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, np.stack([wave, wave], axis=1), sr, format="WAV", subtype="PCM_16")

    adapters = build_test_adapters()
    adapters[3] = _StubStage3WithVocalASR()

    settings = Settings(MUSICA_DATA_DIR=tmp_path / "data")
    app = create_app(settings, adapter_overrides=adapters)
    orch = app.state.container.orchestrator
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/jobs",
            files={"file": ("ballad.wav", buf.getvalue(), "audio/wav")},
            data={
                "config_json": json.dumps(
                    {
                        "review_policy": ReviewPolicy.HUMAN_ONLY.value,
                        "engraving_profile": "clean",
                        "lyrics": {"enabled": True, "reference_lyrics": "天青色等烟雨"},
                        "remake": {"enabled": False},
                    }
                )
            },
        )
        assert resp.status_code == 201
        job_id = resp.json()["job_id"]
        await orch.wait_until_idle(job_id)

        pkg = (await client.get(f"/api/v1/jobs/{job_id}/review")).json()
        assert pkg["score_renders"] is not None
        if pkg["score_renders"]["lilypond_available"]:
            assert len(pkg["score_renders"]["leadsheet_svgs"]) >= 1
            assert len(pkg["score_renders"]["jianpu_svgs"]) >= 1

        # Instant re-engrave switching to detailed + batch lyric edit
        first_note = pkg["note_index"]["notes"][0]
        re_resp = await client.post(
            f"/api/v1/jobs/{job_id}/score/re-engrave",
            json={
                "engraving_profile": "detailed",
                "summary": "切精细谱并改字",
                "operations": [
                    {
                        "op": "update_note",
                        "track_id": first_note["track_id"],
                        "note_id": first_note["note_id"],
                        "lyric": "月",
                        "clear_lyric": False,
                    }
                ],
            },
        )
        assert re_resp.status_code == 200
        updated_pkg = re_resp.json()
        assert updated_pkg["note_index"]["engraving_profile"] == "detailed"
        assert updated_pkg["note_index"]["notes"][0]["lyric"] == "月"

        # Round-trip external MusicXML import
        xml_bytes = (
            await client.get(f"/api/v1/jobs/{job_id}/artifacts/{updated_pkg['musicxml_relpath']}")
        ).content
        imp_resp = await client.post(
            f"/api/v1/jobs/{job_id}/score/import-score",
            files={"file": ("edited.musicxml", xml_bytes, "application/xml")},
        )
        assert imp_resp.status_code == 200
        assert imp_resp.json()["note_index"]["notes"][0]["lyric"] == "月"


def test_build_whisper_hotwords_compact_and_language_safe() -> None:
    """Hotwords must stay concise (<=36 chars), avoid fragmented prompt parroting, and stay language-safe."""
    ref = "\n".join(
        [
            "一盏离愁 孤单伫立在窗口",
            "我在门后 假装你人还没走",
            "谁在用琵琶弹奏 一曲东风破",
        ]
    )
    hw = build_whisper_hotwords(ref, song_title="东风破_V2_母带")
    assert hw == "东风破"

    hw_no_title = build_whisper_hotwords(ref, song_title="01")
    assert hw_no_title is not None
    assert len(hw_no_title) <= 36
    assert "一盏离愁" in hw_no_title

    en_none = build_whisper_hotwords(None, song_title="track_01", language="en")
    assert en_none == "track 01"
    en_empty = build_whisper_hotwords(None, song_title="01", language="en")
    assert en_empty is None


def test_reconcile_edge_boundary_and_polyphonic_pinyin_recovery() -> None:
    """Boundary mismatches inside a matched ReferenceLine & polyphonic Mandarin chars must be fixed."""
    ref = "\n".join(
        [
            "一壶漂泊 浪迹天涯难入喉",
            "你走之后 酒暖回忆思念瘦",
            "谁在用琵琶弹奏 一曲东风破",
            "篱笆外的古道我牵着你走过",
        ]
    )

    def _make_phrase(chars: str, t0: float) -> list[LyricToken]:
        return [_tok(ch, t0 + i * 0.3, t0 + (i + 1) * 0.3) for i, ch in enumerate(chars)]

    asr = (
        _make_phrase("迷惑漂泊浪迹天涯难如何", 10.0)
        + _make_phrase("披走之后就暖回一丝年寿", 20.0)
        + _make_phrase("随在拥皮把弹走一曲动风波", 30.0)
        + _make_phrase("笔把外的孤岛我牵着你走过", 40.0)
    )
    reconciled, matched, ratio, warnings = reconcile_asr_with_reference(asr, ref)
    assert "".join(t.text for t in reconciled) == (
        "一壶漂泊浪迹天涯难入喉"
        "你走之后酒暖回忆思念瘦"
        "谁在用琵琶弹奏一曲东风破"
        "篱笆外的古道我牵着你走过"
    )
    assert matched == len(asr)
    assert ratio == 1.0
    assert warnings == []


def test_align_lyrics_wide_phrase_initial_token_not_dropped() -> None:
    """Wide phrase-initial Whisper tokens that absorbed leading silence must still align to vocal notes."""
    ni = NoteIndex(
        round=0,
        bpm=74.0,
        time_signature="4/4",
        duration_sec=32.0,
        tracks=[TrackIndexInfo(track_id="vocals", name="Vocals", gm_program=52, note_count=3)],
        notes=[
            NoteEntry(note_id="vocals_m9_n01", track_id="vocals", measure=9, beat=1.0, start_sec=27.0, duration_sec=0.4, pitch_midi=62),
            NoteEntry(note_id="vocals_m9_n02", track_id="vocals", measure=9, beat=1.5, start_sec=27.4, duration_sec=0.4, pitch_midi=64),
            NoteEntry(note_id="vocals_m9_n03", track_id="vocals", measure=9, beat=2.0, start_sec=27.8, duration_sec=0.4, pitch_midi=62),
        ],
    )
    # Token '旧' absorbed 1.2s leading breath/silence -> start_sec=25.79, end_sec=27.37
    tokens = [
        _tok("旧", 25.79, 27.37),
        _tok("地", 27.37, 27.75),
        _tok("如", 27.75, 28.15),
    ]
    ni_out, count = align_lyrics_to_notes(ni, tokens)
    assert count == 3
    assert [n.lyric for n in ni_out.notes] == ["旧", "地", "如"]


def test_ai_review_compact_summary_includes_all_tracks_and_full_vocal_lyrics() -> None:
    """AI reviewer prompt must never starve vocals/piano/drums behind 240+ bass notes."""
    notes: list[NoteEntry] = []
    # 300 bass notes sorted first alphabetically (the exact regression from de5478b37013!)
    for i in range(300):
        notes.append(
            NoteEntry(
                note_id=f"bass_m{(i // 4) + 1}_n{(i % 4) + 1:02d}",
                track_id="bass",
                measure=(i // 4) + 1,
                beat=float(i % 4),
                start_sec=i * 0.5,
                duration_sec=0.4,
                pitch_midi=40,
            )
        )
    for i in range(30):
        notes.append(
            NoteEntry(
                note_id=f"piano_m{i + 1}_n01",
                track_id="piano",
                measure=i + 1,
                beat=0.0,
                start_sec=i * 1.0,
                duration_sec=0.5,
                pitch_midi=60,
            )
        )
    sample_lyrics = list("一盞离愁孤单主力在窗口动风波")
    for i, ch in enumerate(sample_lyrics):
        notes.append(
            NoteEntry(
                note_id=f"vocals_m{i + 2}_n01",
                track_id="vocals",
                measure=i + 2,
                beat=0.0,
                start_sec=14.0 + i * 0.4,
                duration_sec=0.35,
                pitch_midi=67,
                lyric=ch,
            )
        )

    ni = NoteIndex(
        round=0,
        bpm=74.0,
        time_signature="4/4",
        duration_sec=160.0,
        tracks=[
            TrackIndexInfo(track_id="bass", name="Bass", gm_program=33, note_count=300),
            TrackIndexInfo(track_id="piano", name="Piano", gm_program=0, note_count=30),
            TrackIndexInfo(track_id="vocals", name="Vocals", gm_program=52, note_count=len(sample_lyrics)),
        ],
        notes=notes,
    )
    pkg = ReviewPackage(
        job_id="test_ai_ctx",
        round=0,
        review_policy=ReviewPolicy.AI_GPT63A_ONLY,
        musicxml_relpath="score.musicxml",
        midi_relpath="score.mid",
        piano_roll_relpath="roll.png",
        normalized_audio_relpath="norm.wav",
        note_index=ni,
    )

    summary = json.loads(
        _compact_note_summary(pkg, title="东风破", reference_lyrics="一盏离愁 孤单伫立在窗口")
    )
    sampled_tracks = {n["track_id"] for n in summary["notes_sample"]}
    assert sampled_tracks == {"bass", "piano", "vocals"}
    assert summary["title"] == "东风破"
    assert "一盏离愁" in summary["reference_lyrics"]
    assert len(summary["vocal_lyrics"]) == len(sample_lyrics)
    assert summary["vocal_lyrics"][0]["note_id"] == "vocals_m2_n01"
    assert "".join(v["lyric"] for v in summary["vocal_lyrics"]) == "一盞离愁孤单主力在窗口动风波"


def test_ml_lyrics_trim_word_silence_tightens_leading_pause() -> None:
    """Verify RMS silence trimming strips leading silence from stretched Whisper word timestamps."""
    worker_path = Path(__file__).resolve().parents[2] / "workers/ml_lyrics/run.py"
    if not worker_path.exists():
        pytest.skip("ml_lyrics worker not found")
    # Load helper safely without requiring faster_whisper in backend venv
    source = worker_path.read_text(encoding="utf-8")
    ns: dict[str, object] = {"np": np, "Any": object}
    # Extract _trim_word_silence function body cleanly
    fn_start = source.index("def _trim_word_silence(")
    fn_end = source.index("\n\ndef _split_word(")
    exec(source[fn_start:fn_end], ns)
    trim_fn = ns["_trim_word_silence"]
    assert callable(trim_fn)

    sr = 16000
    audio = np.zeros(sr * 3, dtype=np.float32)
    # Previous phrase tail at 0.1..0.25s, then silence gap 0.25..1.4s, then actual syllable 1.4..1.8s
    t_tail = np.linspace(0, 0.15, int(sr * 0.15), endpoint=False)
    audio[int(sr * 0.1) : int(sr * 0.25)] = (0.12 * np.sin(2 * np.pi * 220 * t_tail)).astype(np.float32)
    t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False)
    audio[int(sr * 1.4) : int(sr * 1.8)] = (0.25 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)

    t0, t1 = trim_fn(audio, 0.1, 1.8, 1)
    assert 1.30 <= t0 <= 1.45
    assert 1.75 <= t1 <= 1.81



