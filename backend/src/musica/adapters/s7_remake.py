"""Stage 7 Adapter: Hybrid Remake (FluidSynth / sfizz / GPL Synth Worker / Original Stem Fallback + -14 LUFS Mix)."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import httpx
import numpy as np
import pretty_midi
import pyloudnorm as pyln
import soundfile as sf

from musica.adapters.base import AdapterResult, BaseAdapter, PipelineError, StageContext
from musica.config import Settings
from musica.domain.enums import (
    ErrorCode,
    IsolationMode,
    RemakeOutputFormat,
    SynthBackend,
    TrackRoute,
)
from musica.domain.models import AdapterHealth, TrackRemakeEntry, TrackRemakePlan
from musica.domain.patch import NoteIndex
from musica.orchestrator.router import RemakeRouter

_EQ_FILTERS: dict[str, str] = {
    "flat": "anull",
    "vocal_presence": "highpass=f=85,equalizer=f=3200:t=q:w=1.2:g=2.5",
    "piano_carve_vocal": "highpass=f=60,equalizer=f=2800:t=q:w=1.4:g=-2.5",
    "bass_tight": "highpass=f=35,lowpass=f=320,equalizer=f=90:t=q:w=1.0:g=2.0",
    "drums_punch": "highpass=f=40,equalizer=f=100:t=q:w=1.2:g=1.5,equalizer=f=8000:t=q:w=1.0:g=1.5",
    "guitar_mid": "highpass=f=90,equalizer=f=1200:t=q:w=1.2:g=1.5",
    "synth_clean": "highpass=f=100,equalizer=f=2500:t=q:w=1.2:g=-1.5",
    "background_glue": "highpass=f=120,lowpass=f=12000",
}


def find_soundfonts(settings: Settings) -> dict[str, Path]:
    """Discover commercially safe SoundFonts (.sf2) from configured & standard paths."""
    found: dict[str, Path] = {}
    search_dirs = [
        settings.soundfont_dir.resolve(),
        Path("/usr/share/sounds/sf2"),
        Path("/usr/share/soundfonts"),
        Path("/opt/musica/soundfonts"),
    ]
    for sdir in search_dirs:
        if not sdir.exists():
            continue
        for sf2 in sorted(sdir.glob("*.sf2")):
            key = sf2.stem.lower().replace("-", "_").replace(" ", "_")
            found.setdefault(key, sf2)
            if "musescore" in key:
                found.setdefault("musescore_general", sf2)
            if "generaluser" in key:
                found.setdefault("generaluser_gs", sf2)
    return found


def detect_available_synths(settings: Settings) -> set[SynthBackend]:
    avail: set[SynthBackend] = set()
    if shutil.which("sfizz_render"):
        avail.add(SynthBackend.SFIZZ)
    if settings.gpl_worker_url:
        avail.update({SynthBackend.SURGE_XT, SynthBackend.DEXED, SynthBackend.SFIZZ})
    else:
        gpl_py = settings.workers_dir.resolve() / "gpl_synth_worker/.venv/bin/python"
        if gpl_py.exists() and settings.vst3_dir.exists():
            if any(settings.vst3_dir.glob("*Surge*.vst3")):
                avail.add(SynthBackend.SURGE_XT)
            if any(settings.vst3_dir.glob("*Dexed*.vst3")):
                avail.add(SynthBackend.DEXED)
    return avail


def _split_midi_by_track(final_midi: Path, out_dir: Path) -> dict[str, Path]:
    pm = pretty_midi.PrettyMIDI(str(final_midi))
    bpm = float(pm.estimate_tempo()) if pm.instruments else 120.0
    if not np.isfinite(bpm) or bpm < 40 or bpm > 240:
        bpm = 120.0
    result: dict[str, Path] = {}
    for idx, inst in enumerate(pm.instruments):
        tid = (inst.name or f"track_{idx}").strip().lower()
        single = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        single.instruments.append(inst)
        dst = out_dir / f"{tid}.mid"
        single.write(str(dst))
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
    """Stage 7 Hybrid Remake: FluidSynth / sfizz / GPL VST3 Worker / Demucs Fallback + FFmpeg -14 LUFS Mix."""

    name = "hybrid_remake_mixer"
    stage = 7
    license_spdx = "LGPL-2.1 (FluidSynth/FFmpeg CLI) + MIT (MuseScore_General/pyloudnorm) + BSD-2 (sfizz) + GPL-3.0 (isolated VST3 worker)"
    isolation_mode = IsolationMode.CLI_SUBPROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        ffmpeg_ok = shutil.which("ffmpeg") is not None
        fs_ok = shutil.which("fluidsynth") is not None or settings.gpl_worker_url is not None
        sfs = find_soundfonts(settings)
        synths = detect_available_synths(settings)
        detail = (
            f"ffmpeg={ffmpeg_ok}, fluidsynth={fs_ok}, "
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

    async def _render_track_fluidsynth(
        self,
        ctx: StageContext,
        entry: TrackRemakeEntry,
        midi_path: Path,
        out_wav: Path,
    ) -> bool:
        if ctx.settings.gpl_worker_url:
            async with httpx.AsyncClient(timeout=ctx.settings.subprocess_timeout_sec) as client:
                resp = await client.post(
                    f"{ctx.settings.gpl_worker_url.rstrip('/')}/render-fluidsynth",
                    json={
                        "job_id": ctx.job_id,
                        "midi_path": str(midi_path),
                        "output_wav": str(out_wav),
                        "soundfont_id": entry.soundfont_id,
                        "sample_rate": 44100,
                    },
                )
            return resp.status_code == 200 and out_wav.exists()

        fs_bin = shutil.which("fluidsynth")
        sfs = find_soundfonts(ctx.settings)
        sf_path = sfs.get(entry.soundfont_id) or next(iter(sfs.values()), None)
        if not fs_bin or not sf_path:
            return False

        await ctx.runner.run(
            [
                fs_bin,
                "-ni",
                "-r",
                "44100",
                "-g",
                "0.8",
                "-F",
                str(out_wav),
                str(sf_path),
                str(midi_path),
            ],
            job_id=ctx.job_id,
            log_path=ctx.job_dir / f"logs/s7_fluidsynth_{entry.track_id}.log",
        )
        return out_wav.exists()

    async def _render_track_synth(
        self,
        ctx: StageContext,
        entry: TrackRemakeEntry,
        midi_path: Path,
        out_wav: Path,
    ) -> bool:
        backend = entry.synth_backend or SynthBackend.SFIZZ
        if backend == SynthBackend.SFIZZ and shutil.which("sfizz_render"):
            sfz_files = list(ctx.settings.sfz_dir.resolve().glob("*.sfz"))
            if sfz_files:
                await ctx.runner.run(
                    [
                        shutil.which("sfizz_render") or "sfizz_render",
                        "--sfz",
                        str(sfz_files[0]),
                        "--midi",
                        str(midi_path),
                        "--wav",
                        str(out_wav),
                        "--sample-rate",
                        "44100",
                    ],
                    job_id=ctx.job_id,
                    log_path=ctx.job_dir / f"logs/s7_sfizz_{entry.track_id}.log",
                )
                return out_wav.exists()

        if ctx.settings.gpl_worker_url:
            async with httpx.AsyncClient(timeout=ctx.settings.subprocess_timeout_sec) as client:
                resp = await client.post(
                    f"{ctx.settings.gpl_worker_url.rstrip('/')}/render-synth",
                    json={
                        "job_id": ctx.job_id,
                        "backend": backend.value,
                        "midi_path": str(midi_path),
                        "output_wav": str(out_wav),
                        "sample_rate": 44100,
                    },
                )
            return resp.status_code == 200 and out_wav.exists()

        gpl_py = (ctx.settings.workers_dir / "gpl_synth_worker/.venv/bin/python").resolve()
        gpl_script = (ctx.settings.workers_dir / "gpl_synth_worker/run.py").resolve()
        if gpl_py.exists() and gpl_script.exists():
            spec_file = out_wav.with_suffix(".spec.json")
            spec_file.write_text(
                json.dumps(
                    {
                        "backend": backend.value,
                        "midi_path": str(midi_path),
                        "output_wav": str(out_wav),
                        "vst3_dir": str(ctx.settings.vst3_dir),
                        "sample_rate": 44100,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            try:
                await ctx.runner.run(
                    [str(gpl_py), str(gpl_script), "--spec", str(spec_file)],
                    job_id=ctx.job_id,
                    log_path=ctx.job_dir / f"logs/s7_gpl_synth_{entry.track_id}.log",
                )
                return out_wav.exists()
            except Exception:
                return False
        return False

    async def execute(self, ctx: StageContext) -> AdapterResult:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise PipelineError(ErrorCode.ENGINE_NOT_INSTALLED, "未找到 ffmpeg，无法执行自动混音")

        round_num = ctx.manifest.retry_round
        draft_dir = ctx.job_dir / f"04_score_draft/round_{round_num}"
        # Prefer expressive timing-locked performance MIDI for Stage 7 so synths lock tightly to Demucs vocals
        final_midi = draft_dir / "performance_multitrack.mid"
        if not final_midi.exists():
            final_midi = ctx.job_dir / "06_exports/final_multitrack.mid"
        if not final_midi.exists():
            final_midi = draft_dir / "cleaned_multitrack.mid"

        remake_dir = ctx.job_dir / "07_remake"
        stems_out_dir = remake_dir / "rendered_stems"
        midi_split_dir = remake_dir / "track_midis"
        stems_out_dir.mkdir(parents=True, exist_ok=True)
        midi_split_dir.mkdir(parents=True, exist_ok=True)

        plan_path = remake_dir / "remake_plan.json"
        if ctx.extra.get("use_existing_plan") and plan_path.exists():
            plan = TrackRemakePlan.model_validate(json.loads(plan_path.read_text(encoding="utf-8")))
        else:
            ni = NoteIndex.model_validate(
                json.loads((draft_dir / "note_index.json").read_text(encoding="utf-8"))
            )
            stem_relpaths = {
                k: v
                for k, v in ctx.manifest.stages["2"].artifacts.items()
                if k != "stems_meta" and v.endswith(".wav")
            }
            plan = RemakeRouter.build_plan(
                config=ctx.manifest.config,
                note_index=ni,
                stem_relpaths=stem_relpaths,
                available_synths=detect_available_synths(ctx.settings),
            )

        track_midis = await asyncio.to_thread(_split_midi_by_track, final_midi, midi_split_dir)
        warnings: list[str] = []
        active_mix_inputs: list[tuple[Path, TrackRemakeEntry]] = []

        for entry in plan.tracks:
            if entry.muted:
                continue
            midi_file = track_midis.get(entry.track_id)
            if midi_file:
                entry.midi_relpath = ctx.relpath(midi_file)

            rendered_path: Path | None = None
            if entry.route == TrackRoute.SYNTH_ENGINE and midi_file:
                target = stems_out_dir / f"{entry.track_id}_synth.wav"
                ok = await self._render_track_synth(ctx, entry, midi_file, target)
                if ok:
                    rendered_path = target
                else:
                    warnings.append(f"{entry.track_id} 合成器引擎不可用，自动降级至 FluidSynth")
                    entry.route = TrackRoute.FLUIDSYNTH

            if entry.route == TrackRoute.FLUIDSYNTH and midi_file:
                target = stems_out_dir / f"{entry.track_id}_fluidsynth.wav"
                ok = await self._render_track_fluidsynth(ctx, entry, midi_file, target)
                if ok:
                    rendered_path = target
                elif entry.source_stem_relpath:
                    warnings.append(
                        f"{entry.track_id} FluidSynth/音色库不可用，自动回退至 Demucs 原音频分轨"
                    )
                    entry.route = TrackRoute.ORIGINAL_STEM_FALLBACK

            if entry.route == TrackRoute.ORIGINAL_STEM_FALLBACK and entry.source_stem_relpath:
                src_stem = ctx.abspath(entry.source_stem_relpath)
                if src_stem.exists():
                    target = stems_out_dir / f"{entry.track_id}_fallback.wav"
                    shutil.copy2(src_stem, target)
                    rendered_path = target

            if rendered_path and rendered_path.exists():
                entry.rendered_relpath = ctx.relpath(rendered_path)
                active_mix_inputs.append((rendered_path, entry))

        # Ultimate fallback if zero stems rendered (e.g. muted all or missing SoundFont & stems)
        if not active_mix_inputs:
            norm_path = ctx.abspath(ctx.manifest.stages["1"].artifacts["normalized_audio"])
            active_mix_inputs.append(
                (
                    norm_path,
                    TrackRemakeEntry(
                        track_id="master_fallback",
                        route=TrackRoute.ORIGINAL_STEM_FALLBACK,
                        reason="无活跃渲染轨，回退至预处理原音频",
                    ),
                )
            )
            warnings.append("未能渲染任何合成或分轨音频，已回退至原音频进行响度标准化")

        # Save finalized plan
        plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

        # Mix all active tracks with FFmpeg: exact stem-matched RMS level, EQ carving, glue compressor, -14 LUFS loudnorm,
        # and exact alignment to original song duration (avoiding 20s+ reverb silence tails)
        norm_rel = ctx.manifest.stages["1"].artifacts["normalized_audio"]
        norm_info = sf.info(str(ctx.abspath(norm_rel)))
        max_out_sec = round(float(norm_info.duration) + 1.5, 3)

        premix_wav = remake_dir / "_premix.wav"
        cmd: list[str] = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
        filter_parts: list[str] = []
        mix_labels: list[str] = []
        used_fallback_sources: set[str] = set()
        dedup_inputs: list[tuple[Path, TrackRemakeEntry]] = []
        for wav_path, entry in active_mix_inputs:
            # Never mix the exact same Demucs fallback stem file twice
            if entry.route == TrackRoute.ORIGINAL_STEM_FALLBACK and entry.source_stem_relpath:
                if entry.source_stem_relpath in used_fallback_sources:
                    continue
                used_fallback_sources.add(entry.source_stem_relpath)
            dedup_inputs.append((wav_path, entry))

        for i, (wav_path, entry) in enumerate(dedup_inputs):
            cmd.extend(["-i", str(wav_path)])
            eq = _EQ_FILTERS.get(entry.eq_preset, "anull")
            # Auto-match synthesized FluidSynth track loudness to its original Demucs stem RMS so balance matches original mix
            auto_gain_db = 0.0
            if entry.route != TrackRoute.ORIGINAL_STEM_FALLBACK and entry.source_stem_relpath:
                src_p = ctx.abspath(entry.source_stem_relpath)
                if src_p.exists():
                    y_ren, _ = sf.read(str(wav_path), dtype="float32")
                    y_src, _ = sf.read(str(src_p), dtype="float32")
                    rms_ren = float(np.sqrt(np.mean(y_ren**2))) if len(y_ren) else 0.0
                    rms_src = float(np.sqrt(np.mean(y_src**2))) if len(y_src) else 0.0
                    if rms_ren > 1e-6 and rms_src > 1e-6:
                        auto_gain_db = max(-10.0, min(8.0, float(20.0 * np.log10(rms_src / rms_ren))))
            total_gain = round(entry.gain_db + auto_gain_db, 2)
            label = f"[t{i}]"
            filter_parts.append(
                f"[{i}:a]aresample=44100,aformat=channel_layouts=stereo,atrim=0:{max_out_sec},"
                f"{eq},volume={total_gain}dB{label}"
            )
            mix_labels.append(label)

        n_inputs = len(mix_labels)
        if n_inputs == 1:
            filter_parts.append(
                f"{mix_labels[0]}acompressor=threshold=-18dB:ratio=2.5:attack=15:release=180,"
                f"loudnorm=I={plan.target_lufs}:TP=-1.0:LRA=11[out]"
            )
        else:
            joined = "".join(mix_labels)
            filter_parts.append(
                f"{joined}amix=inputs={n_inputs}:duration=longest:dropout_transition=0:normalize=0,"
                f"acompressor=threshold=-18dB:ratio=2.5:attack=15:release=180,"
                f"loudnorm=I={plan.target_lufs}:TP=-1.0:LRA=11[out]"
            )

        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[out]",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s24le",
                str(premix_wav),
            ]
        )
        await ctx.runner.run(
            cmd,
            job_id=ctx.job_id,
            log_path=ctx.job_dir / "logs/s7_ffmpeg_mix.log",
        )

        # Encode requested final delivery format (WAV / FLAC / MP3)
        ext = plan.output_format.value
        final_out = remake_dir / f"final_remake.{ext}"
        codec_args: list[str]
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
            log_path=ctx.job_dir / "logs/s7_ffmpeg_encode.log",
        )

        measured_lufs = await asyncio.to_thread(_measure_lufs_sync, premix_wav)
        premix_wav.unlink(missing_ok=True)

        return AdapterResult(
            success=True,
            artifacts={
                "remake_plan": ctx.relpath(plan_path),
                "remake_audio": ctx.relpath(final_out),
            },
            metrics={
                "target_lufs": plan.target_lufs,
                "measured_lufs": measured_lufs,
                "active_tracks": len(active_mix_inputs),
                "output_format": ext,
            },
            warnings=warnings,
        )
