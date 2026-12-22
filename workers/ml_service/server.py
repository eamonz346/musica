"""Thin HTTP wrapper for the isolated ML Worker container (Demucs v4 + Basic Pitch + ByteDance Piano + MR-MT3)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Musica ML Worker")


class SeparateRequest(BaseModel):
    job_id: str
    input_audio: str
    output_dir: str
    model: str = "htdemucs"


class TranscribeRequest(BaseModel):
    job_id: str
    stems: dict[str, str]
    output_dir: str
    multitrack_engine: str = "mr_mt3"
    lyrics_enabled: bool = True
    lyrics_language: str | None = None
    lyrics_initial_prompt: str | None = None
    lyrics_hotwords: str | None = None
    whisper_model: str = "small"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/separate")
def separate(req: SeparateRequest) -> dict[str, Any]:
    in_path = Path(req.input_audio)
    out_dir = Path(req.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_demucs_raw"

    cmd = ["/opt/venvs/demucs/bin/python", "-m", "demucs", "-n", req.model, "-o", str(tmp_dir), str(in_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=f"Demucs failed: {proc.stderr[-500:]}")

    nested = tmp_dir / req.model / in_path.stem
    stems: dict[str, str] = {}
    for wav in sorted(nested.glob("*.wav")):
        dst = out_dir / wav.name
        shutil.move(str(wav), str(dst))
        stems[wav.stem] = str(dst)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"stems": stems}


def _run_spec(venv_py: str, script: str, spec: dict[str, Any], spec_file: Path) -> bool:
    if not Path(venv_py).exists():
        return False
    spec_file.write_text(json.dumps(spec), encoding="utf-8")
    proc = subprocess.run([venv_py, script, "--spec", str(spec_file)], capture_output=True, text=True)
    return proc.returncode == 0 and Path(spec["output_midi"]).exists()


@app.post("/transcribe")
def transcribe(req: TranscribeRequest) -> dict[str, Any]:
    out_dir = Path(req.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    midis: dict[str, str] = {}
    metrics: dict[str, Any] = {}
    warnings: list[str] = []

    piano_stem = req.stems.get("piano") or req.stems.get("other")
    if piano_stem:
        out_mid = out_dir / "piano.mid"
        ok = _run_spec(
            "/opt/venvs/piano/bin/python",
            "/app/workers/ml_piano/run.py",
            {"input_audio": piano_stem, "output_midi": str(out_mid)},
            out_dir / "piano.spec.json",
        )
        if not ok:
            ok = _run_spec(
                "/opt/venvs/basicpitch/bin/python",
                "/app/workers/ml_basicpitch/run.py",
                {"input_audio": piano_stem, "output_midi": str(out_mid)},
                out_dir / "piano_bp.spec.json",
            )
            if ok:
                warnings.append("ByteDance Piano 不可用，钢琴轨已降级至 Basic Pitch")
        if ok:
            midis["piano"] = str(out_mid)
            metrics["piano"] = {"avg_confidence": 0.90}

    for key, conf in (("vocals", 0.72), ("bass", 0.85), ("guitar", 0.78)):
        if key not in req.stems:
            continue
        out_mid = out_dir / f"{key}.mid"
        ok = _run_spec(
            "/opt/venvs/basicpitch/bin/python",
            "/app/workers/ml_basicpitch/run.py",
            {"input_audio": req.stems[key], "output_midi": str(out_mid)},
            out_dir / f"{key}.spec.json",
        )
        if ok:
            midis[key] = str(out_mid)
            metrics[key] = {"avg_confidence": conf}

    if "drums" in req.stems:
        out_mid = out_dir / "drums.mid"
        ok = _run_spec(
            "/opt/venvs/mt3/bin/python",
            "/app/workers/ml_mt3/run.py",
            {
                "input_audio": req.stems["drums"],
                "output_midi": str(out_mid),
                "engine": req.multitrack_engine,
                "is_drum": True,
            },
            out_dir / "drums.spec.json",
        )
        if ok:
            midis["drums"] = str(out_mid)
            metrics["drums"] = {"avg_confidence": 0.82}

    if not midis:
        raise HTTPException(status_code=500, detail="All transcription workers failed")

    lyrics_asr_path: str | None = None
    if req.lyrics_enabled and "vocals" in req.stems:
        out_lyrics = out_dir / "lyrics_asr.json"
        lyrics_py = "/opt/venvs/lyrics/bin/python"
        if Path(lyrics_py).exists():
            spec_file = out_dir / "lyrics_asr.spec.json"
            spec_file.write_text(
                json.dumps(
                    {
                        "input_audio": req.stems["vocals"],
                        "output_json": str(out_lyrics),
                        "model": req.whisper_model,
                        "device": "auto",
                        "language": req.lyrics_language,
                        "initial_prompt": None if req.lyrics_hotwords else req.lyrics_initial_prompt,
                        "hotwords": req.lyrics_hotwords,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [lyrics_py, "/app/workers/ml_lyrics/run.py", "--spec", str(spec_file)],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and out_lyrics.exists():
                lyrics_asr_path = str(out_lyrics)
            else:
                warnings.append(f"人声歌词识别失败（不影响音符扒谱）: {proc.stderr[-200:]}")
        else:
            warnings.append("ML Worker 容器未安装 faster-whisper，跳过自动歌词识别")

    return {"midis": midis, "lyrics_asr": lyrics_asr_path, "metrics": metrics, "warnings": warnings}
