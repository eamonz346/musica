"""Stage 1 Adapter: FFmpeg audio normalization + librosa BPM/beat-grid & phrase slicing."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from musica.adapters.base import AdapterResult, BaseAdapter, PipelineError, StageContext
from musica.config import Settings
from musica.domain.enums import ErrorCode, IsolationMode
from musica.domain.models import AdapterHealth, BeatGrid, PhraseSlice


def _analyze_beats_sync(wav_path: Path) -> BeatGrid:
    y, sr = sf.read(str(wav_path), dtype="float32")
    y_mono = np.mean(y, axis=1) if y.ndim > 1 else y
    duration = float(len(y_mono) / sr) if sr > 0 else 0.0

    if duration < 0.5 or float(np.max(np.abs(y_mono))) < 1e-6:
        return BeatGrid(
            bpm=120.0,
            duration_sec=duration,
            sample_rate=int(sr),
            beats_sec=[],
            downbeats_sec=[],
            phrases=[PhraseSlice(slice_id="slice_001", start_sec=0.0, end_sec=max(duration, 0.5))],
        )

    tempo, beat_frames = librosa.beat.beat_track(y=y_mono, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    if not np.isfinite(bpm) or bpm < 40.0 or bpm > 240.0:
        bpm = 120.0
    beats_sec = [round(float(t), 4) for t in librosa.frames_to_time(beat_frames, sr=sr)]
    downbeats_sec = beats_sec[::4]

    # Segment into ~12-16s phrase slices aligned to downbeats when available
    phrases: list[PhraseSlice] = []
    if len(downbeats_sec) >= 2:
        chunk_start = 0.0
        idx = 1
        for db in downbeats_sec[1:]:
            if db - chunk_start >= 12.0:
                phrases.append(
                    PhraseSlice(
                        slice_id=f"slice_{idx:03d}",
                        start_sec=round(chunk_start, 3),
                        end_sec=round(min(db, duration), 3),
                    )
                )
                chunk_start = db
                idx += 1
        if duration - chunk_start >= 0.5 or not phrases:
            phrases.append(
                PhraseSlice(
                    slice_id=f"slice_{idx:03d}",
                    start_sec=round(chunk_start, 3),
                    end_sec=round(duration, 3),
                )
            )
    else:
        step = 15.0
        cur = 0.0
        idx = 1
        while cur < duration:
            end = min(duration, cur + step)
            phrases.append(
                PhraseSlice(
                    slice_id=f"slice_{idx:03d}",
                    start_sec=round(cur, 3),
                    end_sec=round(end, 3),
                )
            )
            cur = end
            idx += 1

    return BeatGrid(
        bpm=round(bpm, 2),
        duration_sec=round(duration, 3),
        sample_rate=int(sr),
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        phrases=phrases,
    )


class PreprocessAdapter(BaseAdapter):
    name = "ffmpeg_librosa_preprocess"
    stage = 1
    license_spdx = "LGPL-2.1 (CLI) + ISC (librosa)"
    isolation_mode = IsolationMode.CLI_SUBPROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        ffmpeg_bin = shutil.which("ffmpeg")
        return AdapterHealth(
            name=self.name,
            stage=self.stage,
            available=ffmpeg_bin is not None,
            license_spdx=self.license_spdx,
            isolation_mode=self.isolation_mode,
            detail=ffmpeg_bin or "ffmpeg binary not found in PATH",
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise PipelineError(ErrorCode.ENGINE_NOT_INSTALLED, "未找到 ffmpeg 可执行文件")

        input_dir = ctx.job_dir / "00_input"
        inputs = sorted(input_dir.glob("original.*"))
        if not inputs:
            raise PipelineError(ErrorCode.INVALID_AUDIO, "00_input/ 下缺少原始音频文件")
        src = inputs[0]

        out_dir = ctx.job_dir / "01_preprocess"
        out_dir.mkdir(parents=True, exist_ok=True)
        norm_wav = out_dir / "normalized_44k.wav"

        # Resample to 44.1kHz stereo 24-bit PCM with mild EBU R128 loudness pre-normalization
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
            str(norm_wav),
        ]
        await ctx.runner.run(
            cmd,
            job_id=ctx.job_id,
            log_path=ctx.job_dir / "logs/s1_ffmpeg_preprocess.log",
        )

        beat_grid = await asyncio.to_thread(_analyze_beats_sync, norm_wav)
        beat_path = out_dir / "beat_grid.json"
        beat_path.write_text(beat_grid.model_dump_json(indent=2), encoding="utf-8")

        return AdapterResult(
            success=True,
            artifacts={
                "normalized_audio": ctx.relpath(norm_wav),
                "beat_grid": ctx.relpath(beat_path),
            },
            metrics={
                "bpm": beat_grid.bpm,
                "duration_sec": beat_grid.duration_sec,
                "phrase_count": len(beat_grid.phrases),
            },
        )
