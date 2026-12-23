"""STRICTLY ISOLATED GPL/LGPL HTTP Worker (FluidSynth + MuseScore + LilyPond/jianpu-ly + sfizz + VST3)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Musica GPL Score & Synth Worker")


class ScoreExportRequest(BaseModel):
    job_id: str
    musicxml_path: str
    jianpu_txt_path: str
    output_dir: str
    formats: list[str]


class FluidSynthRequest(BaseModel):
    job_id: str
    midi_path: str
    output_wav: str
    soundfont_id: str = "musescore_general"
    sample_rate: int = 44100


class SynthRequest(BaseModel):
    job_id: str
    backend: str
    midi_path: str
    output_wav: str
    synth_preset: str | None = None
    sample_rate: int = 44100


def _find_sf2(sf_id: str) -> Path | None:
    for d in (Path("/opt/musica/soundfonts"), Path("/usr/share/sounds/sf2"), Path("/usr/share/soundfonts")):
        if not d.exists():
            continue
        for p in sorted(d.glob("*.sf2")):
            if sf_id.lower() in p.stem.lower():
                return p
        all_sf2 = sorted(d.glob("*.sf2"))
        if all_sf2:
            return all_sf2[0]
    return None


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "fluidsynth": shutil.which("fluidsynth") is not None,
        "musescore": any(shutil.which(c) for c in ("mscore", "mscore3", "musescore", "musescore3", "musescore4")),
        "lilypond": shutil.which("lilypond") is not None,
        "sfizz_render": shutil.which("sfizz_render") is not None,
    }


@app.post("/export-score")
def export_score(req: ScoreExportRequest) -> dict[str, Any]:
    out_dir = Path(req.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    warnings: list[str] = []

    ms_bin = next((shutil.which(c) for c in ("mscore", "mscore3", "musescore", "musescore3", "musescore4") if shutil.which(c)), None)
    xvfb = shutil.which("xvfb-run")
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}

    staff_map = {
        "pdf": out_dir / "score_staff.pdf",
        "svg": out_dir / "score_staff.svg",
        "mscz": out_dir / "score_project.mscz",
    }
    for fmt, out_path in staff_map.items():
        if fmt not in req.formats:
            continue
        if not ms_bin:
            warnings.append("MuseScore binary missing in GPL worker")
            break
        cmd = [ms_bin, "-o", str(out_path), req.musicxml_path]
        if xvfb:
            cmd = [xvfb, "-a", *cmd]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode == 0:
            if out_path.exists():
                files[fmt] = str(out_path)
            elif fmt == "svg":
                svgs = sorted(out_dir.glob("score_staff*.svg"))
                if svgs:
                    files[fmt] = str(svgs[0])
        else:
            warnings.append(f"MuseScore {fmt} failed: {proc.stderr[-200:]}")

    wants_jp = "jianpu_pdf" in req.formats or "jianpu_svg" in req.formats
    lp_bin = shutil.which("lilypond")
    jly_bin = shutil.which("jianpu-ly") or shutil.which("jianpu-ly.py")
    if wants_jp and lp_bin and jly_bin:
        ly_path = out_dir / "score_jianpu.ly"
        jproc = subprocess.run([sys.executable, jly_bin, req.jianpu_txt_path], capture_output=True, text=True)
        if jproc.returncode == 0 and jproc.stdout.strip():
            ly_path.write_text(jproc.stdout, encoding="utf-8")
            if "jianpu_pdf" in req.formats:
                subprocess.run([lp_bin, "--pdf", "-o", str(out_dir / "score_jianpu"), str(ly_path)], capture_output=True)
                if (out_dir / "score_jianpu.pdf").exists():
                    files["jianpu_pdf"] = str(out_dir / "score_jianpu.pdf")
            if "jianpu_svg" in req.formats:
                subprocess.run([lp_bin, "-dbackend=svg", "-o", str(out_dir / "score_jianpu"), str(ly_path)], capture_output=True)
                svgs = sorted(out_dir.glob("score_jianpu*.svg"))
                if svgs:
                    files["jianpu_svg"] = str(svgs[0])
        else:
            warnings.append(f"jianpu-ly conversion warning: {jproc.stderr[-200:]}")

    return {"files": files, "warnings": warnings}


@app.post("/render-fluidsynth")
def render_fluidsynth(req: FluidSynthRequest) -> dict[str, str]:
    fs_bin = shutil.which("fluidsynth")
    sf2 = _find_sf2(req.soundfont_id)
    if not fs_bin or not sf2:
        raise HTTPException(status_code=503, detail="FluidSynth or SoundFont not available")
    out_wav = Path(req.output_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            fs_bin,
            "-ni",
            "-r",
            str(req.sample_rate),
            "-g",
            "0.8",
            "-o",
            "synth.reverb.room-size=0.3",
            "-o",
            "synth.reverb.level=0.22",
            "-o",
            "synth.chorus.active=no",
            "-F",
            str(out_wav),
            str(sf2),
            req.midi_path,
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not out_wav.exists():
        raise HTTPException(status_code=500, detail=f"FluidSynth failed: {proc.stderr[-300:]}")
    return {"output_wav": str(out_wav)}


@app.post("/render-synth")
def render_synth(req: SynthRequest) -> dict[str, str]:
    spec_file = Path(req.output_wav).with_suffix(".spec.json")
    spec_file.write_text(
        json.dumps(
            {
                "backend": req.backend,
                "midi_path": req.midi_path,
                "output_wav": req.output_wav,
                "vst3_dir": "/usr/lib/vst3",
                "synth_preset": req.synth_preset,
                "sample_rate": req.sample_rate,
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["/opt/venvs/gpl-synth/bin/python", "/app/workers/gpl_synth_worker/run.py", "--spec", str(spec_file)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not Path(req.output_wav).exists():
        raise HTTPException(status_code=503, detail=f"GPL Synth render failed: {proc.stderr[-300:]}")
    return {"output_wav": req.output_wav}
