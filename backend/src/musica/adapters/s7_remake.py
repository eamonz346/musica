"""Stage 7 Adapter: v2.0 Multi-Version Stylized Remake (100% Score Resynthesis + RVC/Seed-VC + Pan/FIR Reverb/-14 LUFS)."""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import pretty_midi
import pyloudnorm as pyln
import soundfile as sf

from musica.adapters.base import AdapterResult, BaseAdapter, PipelineError, StageContext
from musica.config import Settings
from musica.domain.enums import (
    ErrorCode,
    HumanizeStyle,
    IsolationMode,
    RemakeOutputFormat,
    TrackRoute,
)
from musica.domain.models import (
    AdapterHealth,
    RemakeArrangementPlan,
    TrackArrangementEntry,
)
from musica.domain.patch import NoteIndex
from musica.orchestrator.router import RemakeRouter
from musica.timbre_service import (
    apply_gm_programs_to_midi,
    default_studio_sfz_by_track,
    detect_available_synths,
    discover_rvc_models,
    discover_vc_references,
    find_rvc_worker,
    find_seedvc_worker,
    find_sfizz_bin,
    find_soundfonts,
    mix_styled_tracks_ffmpeg,
    render_midi_track_wav,
    render_vocal_conversion_wav,
    transform_stem_tempo_and_pitch,
    write_single_track_midi,
)

__all__ = [
    "HybridRemakeAdapter",
    "apply_gm_programs_to_midi",
    "detect_available_synths",
    "find_sfizz_bin",
    "find_soundfonts",
]


def _split_midi_by_track(
    final_midi: Path,
    out_dir: Path,
    plan_tracks: dict[str, TrackArrangementEntry] | None = None,
    *,
    humanize_style: HumanizeStyle = HumanizeStyle.NATURAL,
    transpose_semitones: int = 0,
    bpm_scale: float = 1.0,
    score_bpm: float | None = None,
) -> dict[str, Path]:
    pm = pretty_midi.PrettyMIDI(str(final_midi))
    bpm = score_bpm or 0.0
    if bpm <= 0:
        try:
            bpm = float(pm.estimate_tempo()) if pm.instruments else 120.0
        except ValueError:
            bpm = 120.0
    if not np.isfinite(bpm) or bpm < 35 or bpm > 260:
        bpm = 120.0

    result: dict[str, Path] = {}
    for idx, inst in enumerate(pm.instruments):
        tid = (inst.name or f"track_{idx}").strip().lower()
        entry = plan_tracks.get(tid) if plan_tracks else None
        gm_program = entry.gm_program if entry is not None else inst.program
        is_drum = entry.is_drum if entry is not None else inst.is_drum
        dst = out_dir / f"{tid}.mid"
        write_single_track_midi(
            inst,
            dst,
            bpm=bpm,
            gm_program=gm_program,
            is_drum=is_drum,
            humanize=True,
            preset_hint=(entry.synth_preset or "") if entry is not None else "",
            humanize_style=humanize_style,
            transpose_semitones=transpose_semitones,
            bpm_scale=bpm_scale,
        )
        result[tid] = dst
    return result


def _measure_lufs_sync(audio_path: Path) -> float:
    data, rate = sf.read(str(audio_path), dtype="float64")
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    if len(data) < rate * 0.4:
        return -14.0
    meter = pyln.Meter(rate)
    lufs = float(meter.integrated_loudness(data))
    return round(lufs, 2) if np.isfinite(lufs) else -14.0


class HybridRemakeAdapter(BaseAdapter):
    """Stage 7 v2.0 Stylized Remake: RVC v2 / Seed-VC + sfizz / FluidSynth / GPL VST3 + Pan/FIR Reverb/-14 LUFS."""

    name = "stylized_remake_mixer_v2"
    stage = 7
    license_spdx = (
        "Apache-2.0 (Seed-VC) + MIT (RVC v2/MuseScore_General/pyloudnorm) + "
        "BSD-2 (sfizz) + LGPL-2.1 (FluidSynth/FFmpeg CLI) + GPL-3.0 (isolated VST3 worker)"
    )
    isolation_mode = IsolationMode.CLI_SUBPROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        ffmpeg_ok = shutil.which("ffmpeg") is not None
        fs_ok = shutil.which("fluidsynth") is not None or settings.gpl_worker_url is not None
        sfs = find_soundfonts(settings)
        synths = detect_available_synths(settings)
        seedvc_ok = find_seedvc_worker(settings) is not None or settings.ml_worker_url is not None
        rvc_ok = find_rvc_worker(settings) is not None or settings.ml_worker_url is not None
        detail = (
            f"ffmpeg={ffmpeg_ok}, fluidsynth={fs_ok}, seed_vc={seedvc_ok}, rvc_v2={rvc_ok}, "
            f"soundfonts={list(sfs.keys())}, synths={[s.value for s in synths]}"
        )
        return AdapterHealth(
            name=self.name,
            stage=self.stage,
            available=ffmpeg_ok,
            license_spdx=self.license_spdx,
            isolation_mode=(
                IsolationMode.REMOTE_HTTP_WORKER
                if settings.gpl_worker_url
                else IsolationMode.CLI_SUBPROCESS
            ),
            detail=detail,
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise PipelineError(ErrorCode.ENGINE_NOT_INSTALLED, "未找到 ffmpeg，无法执行风格化混音")

        version_id = str(ctx.extra.get("version_id") or uuid.uuid4().hex[:10])
        round_num = ctx.manifest.retry_round
        draft_dir = ctx.job_dir / f"04_score_draft/round_{round_num}"

        # v2.0 Iron Rule: Always drive instruments from the verified & patched score MIDI!
        final_midi = ctx.job_dir / "06_exports/final_multitrack.mid"
        if not final_midi.exists():
            final_midi = draft_dir / "cleaned_multitrack.mid"
        if not final_midi.exists():
            raise PipelineError(ErrorCode.INVALID_STATE, "未找到校验后的乐谱 MIDI 文件")

        version_dir = ctx.job_dir / "07_remake" / f"v_{version_id}"
        stems_out_dir = version_dir / "rendered_stems"
        midi_split_dir = version_dir / "track_midis"
        stems_out_dir.mkdir(parents=True, exist_ok=True)
        midi_split_dir.mkdir(parents=True, exist_ok=True)

        ni_path = draft_dir / "note_index.json"
        ni = (
            NoteIndex.model_validate(json.loads(ni_path.read_text(encoding="utf-8")))
            if ni_path.exists()
            else None
        )

        stem_relpaths = {
            k: v
            for k, v in ctx.manifest.stages["2"].artifacts.items()
            if k != "stems_meta" and v.endswith(".wav")
        }
        if ctx.manifest.custom_vocal_relpath:
            stem_relpaths["vocals"] = ctx.manifest.custom_vocal_relpath

        plan_path = version_dir / "arrangement_plan.json"
        supplied_plan = ctx.extra.get("arrangement_plan")
        if isinstance(supplied_plan, RemakeArrangementPlan):
            plan = supplied_plan.model_copy(deep=True)
        elif plan_path.exists():
            plan = RemakeArrangementPlan.model_validate(
                json.loads(plan_path.read_text(encoding="utf-8"))
            )
        else:
            assert ni is not None
            rvc_models = discover_rvc_models(ctx.settings)
            vc_refs = discover_vc_references(ctx.settings)
            plan = RemakeRouter.build_plan(
                config=ctx.manifest.config,
                note_index=ni,
                stem_relpaths=stem_relpaths,
                available_synths=detect_available_synths(ctx.settings),
                track_timbres=ctx.manifest.track_timbres,
                preferred_sfz_by_track=default_studio_sfz_by_track(ctx.settings),
                default_rvc_model=rvc_models[0].id if rvc_models else None,
                default_vc_ref=vc_refs[0].id if vc_refs else None,
            )

        plan_by_id = {entry.track_id.lower(): entry for entry in plan.tracks}
        track_midis = await asyncio.to_thread(
            _split_midi_by_track,
            final_midi,
            midi_split_dir,
            plan_by_id,
            humanize_style=plan.humanize_style,
            transpose_semitones=plan.transpose_semitones,
            bpm_scale=plan.bpm_scale,
            score_bpm=ni.bpm if ni else None,
        )

        warnings: list[str] = []
        active_mix_inputs: list[tuple[Path, TrackArrangementEntry]] = []

        for entry in plan.tracks:
            if entry.muted:
                continue
            tid = entry.track_id.lower()
            midi_file = track_midis.get(tid)
            if midi_file:
                entry.midi_relpath = ctx.relpath(midi_file)

            rendered_path: Path | None = None

            # 1. Singing Voice Conversion (Seed-VC / RVC v2)
            if entry.route in (TrackRoute.VOCAL_SEED_VC, TrackRoute.VOCAL_RVC):
                v_rel = (
                    ctx.manifest.custom_vocal_relpath
                    if tid == "vocals" and ctx.manifest.custom_vocal_relpath
                    else (entry.source_stem_relpath or stem_relpaths.get("vocals"))
                )
                if v_rel and ctx.abspath(v_rel).exists():
                    target = stems_out_dir / f"{tid}_{entry.route.value}.wav"
                    ok, _, warn = await render_vocal_conversion_wav(
                        settings=ctx.settings,
                        runner=ctx.runner,
                        job_id=ctx.job_id,
                        route=entry.route,
                        source_vocal_wav=ctx.abspath(v_rel),
                        out_wav=target,
                        vocal_model_or_ref=entry.vocal_model_or_ref,
                        transpose_semitones=plan.transpose_semitones,
                        bpm_scale=plan.bpm_scale,
                        vc_params=entry.vc_params,
                        log_path=ctx.job_dir / f"logs/s7_{version_id}_vc_{tid}.log",
                    )
                    if ok and target.exists():
                        rendered_path = target
                    else:
                        warnings.append(
                            warn or f"{tid} 换声引擎未就绪，已自动改用器乐主奏渲染旋律"
                        )
                        if midi_file:
                            entry.route = TrackRoute.FLUIDSYNTH
                            entry.gm_program = entry.gm_program or 73
                        elif ctx.abspath(v_rel).exists():
                            entry.route = TrackRoute.MANUAL_ORIGINAL

            # 2. Explicit Manual Keep Original Stem / Uploaded Dry Vocal
            if rendered_path is None and (
                entry.route == TrackRoute.MANUAL_ORIGINAL or entry.keep_original_stem
            ):
                stem_rel = (
                    ctx.manifest.custom_vocal_relpath
                    if tid == "vocals" and ctx.manifest.custom_vocal_relpath
                    else (entry.source_stem_relpath or stem_relpaths.get(tid))
                )
                if stem_rel and ctx.abspath(stem_rel).exists():
                    target = stems_out_dir / f"{tid}_manual_stem.wav"
                    rendered_path = await transform_stem_tempo_and_pitch(
                        ctx.runner,
                        src_wav=ctx.abspath(stem_rel),
                        out_wav=target,
                        job_id=ctx.job_id,
                        bpm_scale=plan.bpm_scale,
                        semitones=0 if entry.is_drum else plan.transpose_semitones,
                        log_path=ctx.job_dir / f"logs/s7_{version_id}_stretch_{tid}.log",
                    )

            # 3. 100% Score-driven Instrument Synthesis (sfizz SFZ / Surge XT / Dexed / FluidSynth GM)
            if (
                rendered_path is None
                and midi_file
                and entry.route in (TrackRoute.SYNTH_ENGINE, TrackRoute.FLUIDSYNTH)
            ):
                target = stems_out_dir / f"{tid}_{entry.route.value}.wav"
                ok, _, warn = await render_midi_track_wav(
                    settings=ctx.settings,
                    runner=ctx.runner,
                    job_id=ctx.job_id,
                    route=entry.route,
                    midi_path=midi_file,
                    out_wav=target,
                    soundfont_id=entry.soundfont_id,
                    synth_backend=entry.synth_backend,
                    synth_preset=entry.synth_preset,
                    log_path=ctx.job_dir / f"logs/s7_{version_id}_synth_{tid}.log",
                )
                if warn:
                    warnings.append(f"{tid}: {warn}")
                if ok and target.exists():
                    rendered_path = target

            if rendered_path and rendered_path.exists():
                entry.rendered_relpath = ctx.relpath(rendered_path)
                active_mix_inputs.append((rendered_path, entry))

        # Safety net if host has neither sfizz nor FluidSynth installed (e.g. minimal CI container)
        if not active_mix_inputs:
            norm_rel = ctx.manifest.stages["1"].artifacts["normalized_audio"]
            stretched_master = stems_out_dir / "master_safety.wav"
            out_m = await transform_stem_tempo_and_pitch(
                ctx.runner,
                src_wav=ctx.abspath(norm_rel),
                out_wav=stretched_master,
                job_id=ctx.job_id,
                bpm_scale=plan.bpm_scale,
                semitones=plan.transpose_semitones,
            )
            active_mix_inputs.append(
                (
                    out_m,
                    TrackArrangementEntry(
                        track_id="master_safety",
                        route=TrackRoute.MANUAL_ORIGINAL,
                        reason="未检测到本地合成器，执行响度标准化保底输出",
                    ),
                )
            )
            warnings.append("本机未安装合成器二进制，已使用变速/移调保底输出")

        plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        exported_midi = ctx.job_dir / "06_exports/final_multitrack.mid"
        if exported_midi.exists():
            prog_map = {t.track_id.lower(): t.gm_program for t in plan.tracks}
            await asyncio.to_thread(apply_gm_programs_to_midi, exported_midi, prog_map)

        norm_rel = ctx.manifest.stages["1"].artifacts["normalized_audio"]
        norm_info = sf.info(str(ctx.abspath(norm_rel)))
        scaled_dur = float(norm_info.duration) / max(0.85, min(1.25, plan.bpm_scale))
        max_out_sec = round(scaled_dur + 2.2, 3)

        premix_wav = version_dir / "_premix.wav"
        await mix_styled_tracks_ffmpeg(
            settings=ctx.settings,
            runner=ctx.runner,
            ffmpeg_bin=ffmpeg_bin,
            job_id=ctx.job_id,
            mix_inputs=active_mix_inputs,
            out_wav=premix_wav,
            max_out_sec=max_out_sec,
            target_lufs=plan.target_lufs,
            log_path=ctx.job_dir / f"logs/s7_{version_id}_ffmpeg_mix.log",
        )

        ext = plan.output_format.value
        final_out = version_dir / f"final_remake.{ext}"
        if plan.output_format == RemakeOutputFormat.WAV:
            codec_args = ["-c:a", "pcm_s24le"]
        elif plan.output_format == RemakeOutputFormat.FLAC:
            codec_args = ["-c:a", "flac", "-compression_level", "5"]
        else:
            codec_args = ["-c:a", "libmp3lame", "-b:a", "320k"]

        await ctx.runner.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(premix_wav),
                *codec_args,
                str(final_out),
            ],
            job_id=ctx.job_id,
            log_path=ctx.job_dir / f"logs/s7_{version_id}_ffmpeg_encode.log",
        )

        measured_lufs = await asyncio.to_thread(_measure_lufs_sync, premix_wav)
        premix_wav.unlink(missing_ok=True)

        return AdapterResult(
            success=True,
            artifacts={
                "version_id": version_id,
                "arrangement_plan": ctx.relpath(plan_path),
                "remake_audio": ctx.relpath(final_out),
            },
            metrics={
                "version_id": version_id,
                "target_lufs": plan.target_lufs,
                "measured_lufs": measured_lufs,
                "active_tracks": len(active_mix_inputs),
                "output_format": ext,
                "transpose_semitones": plan.transpose_semitones,
                "bpm_scale": plan.bpm_scale,
                "humanize_style": plan.humanize_style.value,
            },
            warnings=warnings,
        )
