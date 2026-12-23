"""Test-only adapter stubs used strictly inside pytest to exercise orchestration without GPU weights."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pretty_midi
import soundfile as sf

from musica.adapters.base import AdapterResult, BaseAdapter, StageContext
from musica.adapters.s4_theory import TheoryPostProcessAdapter
from musica.adapters.s6_export import _note_index_to_jianpu_text
from musica.config import Settings
from musica.domain.enums import IsolationMode, ReviewVerdict
from musica.domain.models import (
    AdapterHealth,
    BeatGrid,
    PhraseSlice,
    RemakeArrangementPlan,
)
from musica.domain.patch import AIReviewReport, NoteIndex, ScorePatch, UpdateNoteOp
from musica.orchestrator.router import RemakeRouter


def write_sine_wav(path: Path, freq: float, duration_sec: float = 2.0, sr: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    wave = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), np.stack([wave, wave], axis=1), sr, subtype="PCM_16")


def write_demo_midi(
    path: Path,
    track_name: str,
    notes: list[tuple[int, float, float, int]],
    program: int = 0,
    is_drum: bool = False,
) -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=program, is_drum=is_drum, name=track_name)
    for pitch, start, end, vel in notes:
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))
    pm.instruments.append(inst)
    pm.write(str(path))


class StubStage1(BaseAdapter):
    name, stage, license_spdx, isolation_mode = "stub_s1", 1, "MIT", IsolationMode.IN_PROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        return AdapterHealth(
            name=self.name,
            stage=1,
            available=True,
            license_spdx="MIT",
            isolation_mode=self.isolation_mode,
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        out_dir = ctx.job_dir / "01_preprocess"
        out_dir.mkdir(parents=True, exist_ok=True)
        norm = out_dir / "normalized_44k.wav"
        write_sine_wav(norm, 261.63)
        bg = BeatGrid(
            bpm=120.0,
            duration_sec=2.0,
            phrases=[PhraseSlice(slice_id="slice_001", start_sec=0.0, end_sec=2.0)],
        )
        bg_path = out_dir / "beat_grid.json"
        bg_path.write_text(bg.model_dump_json(indent=2), encoding="utf-8")
        return AdapterResult(
            artifacts={"normalized_audio": ctx.relpath(norm), "beat_grid": ctx.relpath(bg_path)}
        )


class StubStage2(BaseAdapter):
    name, stage, license_spdx, isolation_mode = "stub_s2", 2, "MIT", IsolationMode.IN_PROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        return AdapterHealth(
            name=self.name,
            stage=2,
            available=True,
            license_spdx="MIT",
            isolation_mode=self.isolation_mode,
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        out_dir = ctx.job_dir / "02_stems"
        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts: dict[str, str] = {}
        for name, freq in (("vocals", 523.25), ("other", 261.63), ("bass", 130.81), ("drums", 90.0)):
            wav = out_dir / f"{name}.wav"
            write_sine_wav(wav, freq)
            artifacts[name] = ctx.relpath(wav)
        meta = out_dir / "stems_meta.json"
        meta.write_text("{}", encoding="utf-8")
        artifacts["stems_meta"] = ctx.relpath(meta)
        return AdapterResult(artifacts=artifacts)


class StubStage3(BaseAdapter):
    name, stage, license_spdx, isolation_mode = "stub_s3", 3, "MIT", IsolationMode.IN_PROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        return AdapterHealth(
            name=self.name,
            stage=3,
            available=True,
            license_spdx="MIT",
            isolation_mode=self.isolation_mode,
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        out_dir = ctx.job_dir / "03_transcription"
        out_dir.mkdir(parents=True, exist_ok=True)
        piano_mid = out_dir / "piano.mid"
        bass_mid = out_dir / "bass.mid"
        write_demo_midi(
            piano_mid, "piano", [(60, 0.0, 0.5, 84), (64, 0.5, 1.0, 82), (67, 1.0, 1.5, 86)]
        )
        write_demo_midi(bass_mid, "bass", [(48, 0.0, 1.0, 80), (43, 1.0, 2.0, 78)], program=33)
        metrics = {
            "piano": {"note_count": 3, "avg_confidence": 0.92},
            "bass": {"note_count": 2, "avg_confidence": 0.86},
        }
        mp = out_dir / "transcription_metrics.json"
        mp.write_text(json.dumps(metrics), encoding="utf-8")
        return AdapterResult(
            artifacts={
                "piano": ctx.relpath(piano_mid),
                "bass": ctx.relpath(bass_mid),
                "transcription_metrics": ctx.relpath(mp),
            }
        )


class StubStage5AI(BaseAdapter):
    name, stage, license_spdx, isolation_mode = "stub_s5", 5, "MIT", IsolationMode.IN_PROCESS

    def __init__(self, fail_until_round: int = 1) -> None:
        self.fail_until_round = fail_until_round

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        return AdapterHealth(
            name=self.name,
            stage=5,
            available=True,
            license_spdx="MIT",
            isolation_mode=self.isolation_mode,
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        provider = cast(Literal["gemini", "gpt63a"], str(ctx.extra.get("provider", "gemini")))
        round_num = int(ctx.extra.get("round", ctx.round))
        ni = NoteIndex.model_validate(
            json.loads(
                (ctx.job_dir / f"04_score_draft/round_{round_num}/note_index.json").read_text(
                    encoding="utf-8"
                )
            )
        )
        if round_num < self.fail_until_round and ni.notes:
            n0 = ni.notes[0]
            patch = ScorePatch(
                source=cast(Literal["ai_gemini", "ai_gpt63a"], f"ai_{provider}"),
                round=round_num,
                verdict=ReviewVerdict.FAIL,
                summary="Test AI patch",
                flagged_measures=[1],
                operations=[UpdateNoteOp(track_id=n0.track_id, note_id=n0.note_id, velocity=95)],
            )
            report = AIReviewReport(
                provider=provider,
                model=f"test-{provider}",
                round=round_num,
                verdict=ReviewVerdict.FAIL,
                summary=patch.summary,
                flagged_measures=[1],
                suggested_patch=patch,
            )
        else:
            report = AIReviewReport(
                provider=provider,
                model=f"test-{provider}",
                round=round_num,
                verdict=ReviewVerdict.PASS,
                summary="Test AI pass",
            )
        out_dir = ctx.job_dir / f"05_review/round_{round_num}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "ai_report.json"
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return AdapterResult(artifacts={"ai_report": ctx.relpath(out_path)})


class StubStage6(BaseAdapter):
    name, stage, license_spdx, isolation_mode = "stub_s6", 6, "MIT", IsolationMode.IN_PROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        return AdapterHealth(
            name=self.name,
            stage=6,
            available=True,
            license_spdx="MIT",
            isolation_mode=self.isolation_mode,
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        draft_dir = ctx.job_dir / f"04_score_draft/round_{ctx.manifest.retry_round}"
        out_dir = ctx.job_dir / "06_exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        final_xml = out_dir / "final_score.musicxml"
        final_midi = out_dir / "final_multitrack.mid"
        shutil.copy2(draft_dir / "score_draft.musicxml", final_xml)
        shutil.copy2(draft_dir / "cleaned_multitrack.mid", final_midi)
        ni = NoteIndex.model_validate(
            json.loads((draft_dir / "note_index.json").read_text(encoding="utf-8"))
        )
        jp = out_dir / "score_jianpu.txt"
        jp.write_text(_note_index_to_jianpu_text(ni), encoding="utf-8")
        return AdapterResult(
            artifacts={
                "musicxml": ctx.relpath(final_xml),
                "midi": ctx.relpath(final_midi),
                "jianpu_source": ctx.relpath(jp),
            }
        )


class StubStage7(BaseAdapter):
    name, stage, license_spdx, isolation_mode = "stub_s7", 7, "MIT", IsolationMode.IN_PROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        return AdapterHealth(
            name=self.name,
            stage=7,
            available=True,
            license_spdx="MIT",
            isolation_mode=self.isolation_mode,
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        version_id = str(ctx.extra.get("version_id") or uuid.uuid4().hex[:10])
        draft_dir = ctx.job_dir / f"04_score_draft/round_{ctx.manifest.retry_round}"
        version_dir = ctx.job_dir / "07_remake" / f"v_{version_id}"
        version_dir.mkdir(parents=True, exist_ok=True)
        plan_path = version_dir / "arrangement_plan.json"
        supplied = ctx.extra.get("arrangement_plan")
        if isinstance(supplied, RemakeArrangementPlan):
            plan = supplied
        elif plan_path.exists():
            plan = RemakeArrangementPlan.model_validate(
                json.loads(plan_path.read_text(encoding="utf-8"))
            )
        else:
            ni = NoteIndex.model_validate(
                json.loads((draft_dir / "note_index.json").read_text(encoding="utf-8"))
            )
            stems = {k: v for k, v in ctx.manifest.stages["2"].artifacts.items() if k != "stems_meta"}
            plan = RemakeRouter.build_plan(
                config=ctx.manifest.config,
                note_index=ni,
                stem_relpaths=stems,
                available_synths=set(),
                track_timbres=ctx.manifest.track_timbres,
            )
        plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        out_audio = version_dir / f"final_remake.{plan.output_format.value}"
        tmp_wav = version_dir / "_stub.wav"
        write_sine_wav(tmp_wav, 329.63)
        shutil.copy2(tmp_wav, out_audio)
        tmp_wav.unlink(missing_ok=True)
        return AdapterResult(
            artifacts={
                "version_id": version_id,
                "arrangement_plan": ctx.relpath(plan_path),
                "remake_audio": ctx.relpath(out_audio),
            },
            metrics={"measured_lufs": -14.0, "version_id": version_id},
        )


def build_test_adapters(ai_fail_until_round: int = 1) -> dict[int, BaseAdapter]:
    return {
        1: StubStage1(),
        2: StubStage2(),
        3: StubStage3(),
        4: TheoryPostProcessAdapter(),
        5: StubStage5AI(fail_until_round=ai_fail_until_round),
        6: StubStage6(),
        7: StubStage7(),
    }
