"""Stage 3 Adapter: Directed per-stem transcription (ByteDance Piano / Basic Pitch / MR-MT3 / Omnizart)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import httpx
import pretty_midi

from musica.adapters.base import AdapterResult, BaseAdapter, PipelineError, StageContext
from musica.config import Settings
from musica.domain.enums import ErrorCode, IsolationMode
from musica.domain.lyrics import build_whisper_hotwords, build_whisper_initial_prompt
from musica.domain.models import AdapterHealth


def _worker_script(settings: Settings, worker_name: str) -> tuple[Path, Path] | None:
    wdir = (settings.workers_dir / worker_name).resolve()
    py = wdir / ".venv/bin/python"
    script = wdir / "run.py"
    if py.exists() and script.exists():
        return py, script
    return None


def _midi_quick_metrics(midi_path: Path, default_conf: float) -> dict[str, Any]:
    try:
        pm = pretty_midi.PrettyMIDI(str(midi_path))
        notes = [n for inst in pm.instruments for n in inst.notes]
        if not notes:
            return {"note_count": 0, "avg_confidence": 0.0}
        # Estimate confidence heuristically from velocity stability & non-micro duration ratio
        valid = sum(1 for n in notes if (n.end - n.start) >= 0.04 and n.velocity >= 20)
        ratio = valid / len(notes)
        conf = round(min(0.98, max(0.35, default_conf * (0.65 + 0.35 * ratio))), 3)
        return {"note_count": len(notes), "avg_confidence": conf}
    except Exception:
        return {"note_count": 0, "avg_confidence": 0.0}


class TranscriptionAdapter(BaseAdapter):
    """Routes each Demucs stem to its specialized open-source transcription engine."""

    name = "directed_stem_transcription"
    stage = 3
    license_spdx = "MIT (ByteDance/MR-MT3/Omnizart/faster-whisper) + CC BY 4.0 (Piano weights) + Apache-2.0 (Basic Pitch)"
    isolation_mode = IsolationMode.ISOLATED_VENV

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        if settings.ml_worker_url:
            return AdapterHealth(
                name=self.name,
                stage=self.stage,
                available=True,
                license_spdx=self.license_spdx,
                isolation_mode=IsolationMode.REMOTE_HTTP_WORKER,
                detail=f"Remote ML worker: {settings.ml_worker_url}",
            )
        found: list[str] = []
        for w in ("ml_piano", "ml_basicpitch", "ml_mt3", "ml_lyrics"):
            if _worker_script(settings, w):
                found.append(w)
        if shutil.which("basic-pitch"):
            found.append("basic-pitch-cli")
        return AdapterHealth(
            name=self.name,
            stage=self.stage,
            available=bool(found),
            license_spdx=self.license_spdx,
            isolation_mode=self.isolation_mode,
            detail=", ".join(found) if found else "No transcription workers installed",
        )

    async def _run_local_worker(
        self,
        ctx: StageContext,
        worker_name: str,
        stem_path: Path,
        out_midi: Path,
        extra_args: dict[str, Any] | None = None,
    ) -> bool:
        pair = _worker_script(ctx.settings, worker_name)
        if pair is None:
            return False
        py, script = pair
        spec_file = out_midi.with_suffix(".spec.json")
        spec_file.write_text(
            json.dumps(
                {
                    "input_audio": str(stem_path),
                    "output_midi": str(out_midi),
                    **(extra_args or {}),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        await ctx.runner.run(
            [str(py), str(script), "--spec", str(spec_file)],
            job_id=ctx.job_id,
            log_path=ctx.job_dir / f"logs/s3_{worker_name}_{stem_path.stem}.log",
            use_gpu=True,
        )
        return out_midi.exists()

    async def _run_basic_pitch_cli(
        self, ctx: StageContext, stem_path: Path, out_midi: Path
    ) -> bool:
        bp_bin = shutil.which("basic-pitch")
        if bp_bin is None:
            return False
        tmp_dir = out_midi.parent / f"_bp_{stem_path.stem}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        await ctx.runner.run(
            [bp_bin, str(tmp_dir), str(stem_path)],
            job_id=ctx.job_id,
            log_path=ctx.job_dir / f"logs/s3_basicpitch_{stem_path.stem}.log",
            use_gpu=True,
        )
        generated = list(tmp_dir.glob("*.mid"))
        if generated:
            shutil.move(str(generated[0]), str(out_midi))
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return out_midi.exists()

    async def _run_lyrics_worker(
        self,
        ctx: StageContext,
        vocals_path: Path,
        out_json: Path,
    ) -> bool:
        pair = _worker_script(ctx.settings, "ml_lyrics")
        if pair is None:
            return False
        py, script = pair
        lyrics_cfg = ctx.manifest.config.lyrics
        song_title = Path(ctx.manifest.filename).stem
        hotwords = build_whisper_hotwords(
            lyrics_cfg.reference_lyrics,
            song_title=song_title,
            language=lyrics_cfg.language,
        )
        spec_file = out_json.with_suffix(".spec.json")
        spec_file.write_text(
            json.dumps(
                {
                    "input_audio": str(vocals_path),
                    "output_json": str(out_json),
                    "model": ctx.settings.whisper_model,
                    "device": ctx.settings.whisper_device,
                    "language": lyrics_cfg.language,
                    "initial_prompt": None if hotwords else build_whisper_initial_prompt(lyrics_cfg.reference_lyrics),
                    "hotwords": hotwords,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        await ctx.runner.run(
            [str(py), str(script), "--spec", str(spec_file)],
            job_id=ctx.job_id,
            log_path=ctx.job_dir / "logs/s3_ml_lyrics_vocals.log",
            use_gpu=True,
        )
        return out_json.exists()

    async def execute(self, ctx: StageContext) -> AdapterResult:
        stems = ctx.manifest.stages["2"].artifacts
        out_dir = ctx.job_dir / "03_transcription"
        out_dir.mkdir(parents=True, exist_ok=True)
        lyrics_cfg = ctx.manifest.config.lyrics

        # Remote ML worker container handles all engines cleanly over HTTP
        if ctx.settings.ml_worker_url:
            stem_abs = {
                k: str(ctx.abspath(v))
                for k, v in stems.items()
                if k != "stems_meta" and v.endswith(".wav")
            }
            async with httpx.AsyncClient(timeout=ctx.settings.subprocess_timeout_sec) as client:
                resp = await client.post(
                    f"{ctx.settings.ml_worker_url.rstrip('/')}/transcribe",
                    json={
                        "job_id": ctx.job_id,
                        "stems": stem_abs,
                        "output_dir": str(out_dir),
                        "multitrack_engine": ctx.manifest.config.multitrack_engine.value,
                        "lyrics_enabled": lyrics_cfg.enabled,
                        "lyrics_language": lyrics_cfg.language,
                        "lyrics_initial_prompt": build_whisper_initial_prompt(
                            lyrics_cfg.reference_lyrics
                        ),
                        "lyrics_hotwords": build_whisper_hotwords(
                            lyrics_cfg.reference_lyrics,
                            song_title=Path(ctx.manifest.filename).stem,
                            language=lyrics_cfg.language,
                        ),
                        "whisper_model": ctx.settings.whisper_model,
                    },
                )
            if resp.status_code != 200:
                raise PipelineError(
                    ErrorCode.ENGINE_FAILED, f"ML Worker 转录失败: {resp.text[:400]}"
                )
            payload = resp.json()
            artifacts = {k: ctx.relpath(Path(v)) for k, v in payload["midis"].items()}
            if payload.get("lyrics_asr") and Path(payload["lyrics_asr"]).exists():
                artifacts["lyrics_asr"] = ctx.relpath(Path(payload["lyrics_asr"]))
            metrics_path = out_dir / "transcription_metrics.json"
            metrics_path.write_text(
                json.dumps(payload.get("metrics", {}), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            artifacts["transcription_metrics"] = ctx.relpath(metrics_path)
            return AdapterResult(
                success=True,
                artifacts=artifacts,
                metrics=payload.get("metrics", {}),
                warnings=payload.get("warnings", []),
            )

        # Local isolated venv workers with graceful degradation
        local_artifacts: dict[str, str] = {}
        track_metrics: dict[str, Any] = {}
        warnings: list[str] = []

        # 1. Piano -> ByteDance Piano (high confidence ONLY when Demucs 6-Stem provides dedicated piano.wav;
        #    in 4-Stem mode, other.wav mixes strings/brass/synths/piano, so mark lower synthesizability confidence
        #    so Stage 7 preserves rich orchestral/non-piano original stem instead of overwriting it with GM piano)
        has_dedicated_piano = "piano" in stems
        piano_stem = stems.get("piano") or stems.get("other")
        if piano_stem:
            piano_mid = out_dir / "piano.mid"
            ran = await self._run_local_worker(
                ctx, "ml_piano", ctx.abspath(piano_stem), piano_mid
            )
            if not ran:
                ran = await self._run_local_worker(
                    ctx, "ml_basicpitch", ctx.abspath(piano_stem), piano_mid
                ) or await self._run_basic_pitch_cli(ctx, ctx.abspath(piano_stem), piano_mid)
                if ran:
                    warnings.append("ByteDance Piano Worker 未安装，钢琴轨已自动降级至 Basic Pitch")
            if ran:
                local_artifacts["piano"] = ctx.relpath(piano_mid)
                piano_conf = 0.90 if has_dedicated_piano else 0.52
                track_metrics["piano"] = _midi_quick_metrics(piano_mid, piano_conf)

        # 2. Vocals / Bass / Guitar -> Basic Pitch
        for stem_key, base_conf in (("vocals", 0.72), ("bass", 0.80), ("guitar", 0.55)):
            if stem_key not in stems:
                continue
            out_mid = out_dir / f"{stem_key}.mid"
            ran = await self._run_local_worker(
                ctx, "ml_basicpitch", ctx.abspath(stems[stem_key]), out_mid
            ) or await self._run_basic_pitch_cli(ctx, ctx.abspath(stems[stem_key]), out_mid)
            if ran:
                local_artifacts[stem_key] = ctx.relpath(out_mid)
                track_metrics[stem_key] = _midi_quick_metrics(out_mid, base_conf)

        # 3. Drums & Multi-instrument -> MR-MT3 / Omnizart
        #    Avoid duplicating 4-Stem other.wav twice (already transcribed as piano.mid above);
        #    for drums, when neural MR-MT3/Omnizart CLI is absent, onset-fallback reports low confidence (0.48)
        #    so Stage 7 keeps realistic original drum timbre (brushes/jazz kits) while Stage 6 still gets drum notation.
        mt_engine = ctx.manifest.config.multitrack_engine.value
        has_neural_mt = bool(shutil.which("mr-mt3") or shutil.which("omnizart"))
        mt_targets: list[tuple[str, bool, float]] = [("drums", True, 0.84 if has_neural_mt else 0.48)]
        if has_dedicated_piano and "other" in stems:
            mt_targets.append(("other", False, 0.45))

        for stem_key, is_drum, base_conf in mt_targets:
            if stem_key not in stems or stem_key in local_artifacts:
                continue
            out_mid = out_dir / f"{stem_key}.mid"
            try:
                ran = await self._run_local_worker(
                    ctx,
                    "ml_mt3",
                    ctx.abspath(stems[stem_key]),
                    out_mid,
                    extra_args={"engine": mt_engine, "is_drum": is_drum},
                )
            except PipelineError:
                ran = False
            if not ran and not is_drum:
                ran = await self._run_local_worker(
                    ctx, "ml_basicpitch", ctx.abspath(stems[stem_key]), out_mid
                ) or await self._run_basic_pitch_cli(ctx, ctx.abspath(stems[stem_key]), out_mid)
                if ran:
                    warnings.append(
                        f"{stem_key} 轨未检测到 {mt_engine} 独立模型，已自动降级至 Spotify Basic Pitch"
                    )
            if ran:
                local_artifacts[stem_key] = ctx.relpath(out_mid)
                track_metrics[stem_key] = _midi_quick_metrics(out_mid, base_conf)
            else:
                warnings.append(f"{stem_key} 轨转录引擎 ({mt_engine}) 不可用，阶段 7 将自动回退原分轨")

        if not local_artifacts:
            raise PipelineError(
                ErrorCode.ENGINE_NOT_INSTALLED,
                "阶段 3 未检测到任何可用转录 Worker，请运行 scripts/setup_workers.sh 或使用 Docker 部署",
            )

        # 4. Vocal ASR Lyrics (faster-whisper, MIT) -> soft-reference guided in Stage 4
        if lyrics_cfg.enabled and "vocals" in stems:
            lyrics_out = out_dir / "lyrics_asr.json"
            try:
                ran_lyrics = await self._run_lyrics_worker(
                    ctx, ctx.abspath(stems["vocals"]), lyrics_out
                )
                if ran_lyrics:
                    local_artifacts["lyrics_asr"] = ctx.relpath(lyrics_out)
                else:
                    warnings.append(
                        "未检测到 ml_lyrics (faster-whisper) 语音识别 Worker，将跳过自动歌词识别（可运行 scripts/setup_workers.sh 安装）"
                    )
            except Exception as exc:
                warnings.append(f"人声歌词自动识别失败（不影响音符扒谱）: {exc}")

        metrics_path = out_dir / "transcription_metrics.json"
        metrics_path.write_text(
            json.dumps(track_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        local_artifacts["transcription_metrics"] = ctx.relpath(metrics_path)
        return AdapterResult(
            success=True,
            artifacts=local_artifacts,
            metrics={"tracks": track_metrics},
            warnings=warnings,
        )
