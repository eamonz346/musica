"""Real audio engine smoke test: real FFmpeg Stage 1 + real music21 Stage 4 + real v2.0 Stage 7 (Pan/FIR Reverb/-14 LUFS)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import StubStage2, StubStage3

from musica.adapters.base import StageContext
from musica.adapters.s1_preprocess import PreprocessAdapter
from musica.adapters.s4_theory import TheoryPostProcessAdapter
from musica.adapters.s7_remake import HybridRemakeAdapter
from musica.config import Settings
from musica.domain.enums import HumanizeStyle, JobStatus, RemakeOutputFormat
from musica.domain.models import JobConfig, JobManifest, RemakeConfig, StageRecord
from musica.orchestrator.runner import SubprocessRunner


@pytest.mark.asyncio
async def test_real_ffmpeg_librosa_music21_v2_styled_mix_chain(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    root = Path(__file__).resolve().parents[2]
    settings = Settings(
        MUSICA_DATA_DIR=tmp_path / "data",
        MUSICA_WORKERS_DIR=root / "workers",
        MUSICA_SOUNDFONT_DIR=root / "assets/soundfonts",
        MUSICA_SFZ_DIR=root / "assets/sfz",
        MUSICA_VC_REFERENCES_DIR=root / "assets/vc_references",
    )
    job_dir = tmp_path / "data/jobs/real_smoke"
    (job_dir / "00_input").mkdir(parents=True)

    sr = 48000
    t = np.linspace(0, 4.0, sr * 4, endpoint=False)
    wave = (
        0.18 * np.sin(2 * np.pi * 261.63 * t)
        + 0.14 * np.sin(2 * np.pi * 329.63 * t)
        + 0.12 * np.sin(2 * np.pi * 392.00 * t)
    ).astype(np.float32)
    sf.write(str(job_dir / "00_input/original.wav"), np.stack([wave, wave], axis=1), sr)

    manifest = JobManifest(
        job_id="real_smoke",
        filename="chord_48k.wav",
        status=JobStatus.PREPROCESSING,
        config=JobConfig(
            remake=RemakeConfig(
                output_format=RemakeOutputFormat.FLAC,
                target_lufs=-14.0,
                transpose_semitones=2,
                bpm_scale=1.05,
                humanize_style=HumanizeStyle.LOFI_SWING,
            )
        ),
        stages={str(i): StageRecord(stage=i, name=f"Stage {i}") for i in range(1, 8)},
    )
    runner = SubprocessRunner()

    ctx1 = StageContext("real_smoke", job_dir, manifest, settings, runner)
    r1 = await PreprocessAdapter().execute(ctx1)
    assert r1.success
    manifest.stages["1"].artifacts.update(r1.artifacts)
    norm_wav = job_dir / r1.artifacts["normalized_audio"]
    assert norm_wav.exists()
    _, norm_sr = sf.read(str(norm_wav))
    assert norm_sr == 44100

    r2 = await StubStage2().execute(ctx1)
    manifest.stages["2"].artifacts.update(r2.artifacts)
    r3 = await StubStage3().execute(ctx1)
    manifest.stages["3"].artifacts.update(r3.artifacts)

    r4 = await TheoryPostProcessAdapter().execute(ctx1)
    assert r4.success
    manifest.stages["4"].artifacts.update(r4.artifacts)
    assert (job_dir / r4.artifacts["score_draft_xml"]).exists()

    ctx7 = StageContext(
        "real_smoke",
        job_dir,
        manifest,
        settings,
        runner,
        extra={"version_id": "v1smoke"},
    )
    r7 = await HybridRemakeAdapter().execute(ctx7)
    assert r7.success
    out_flac = job_dir / r7.artifacts["remake_audio"]
    assert out_flac.exists()
    assert "v_v1smoke" in r7.artifacts["remake_audio"]
    assert out_flac.suffix == ".flac"
    assert abs(float(r7.metrics["measured_lufs"]) - (-14.0)) <= 2.5
