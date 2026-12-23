"""Isolated non-invasive black-box wrapper for MIT-licensed IAHispano/Applio RVC v2 CLI."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def _upstream_dir() -> Path:
    return Path(__file__).resolve().parent / "_upstream" / "Applio"


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    return env


def _finalize_wav(src_wav: Path, out_wav: Path, *, formant_shift: float = 0.0) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.copy2(src_wav, out_wav)
        return

    filters = ["aresample=44100", "aformat=channel_layouts=stereo"]
    if abs(formant_shift) >= 0.05:
        scale = round(float(2.0 ** (formant_shift / 12.0)), 4)
        filters.insert(
            0,
            f"asetrate=44100*{scale},aresample=44100,rubberband=pitch={round(1.0 / scale, 4)}:formant=preserved",
        )

    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_wav),
            "-af",
            ",".join(filters),
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
            str(out_wav),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_wav),
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s24le",
                str(out_wav),
            ],
            check=True,
        )


def _warmup() -> None:
    """Download official RVC v2 prerequisites (ContentVec + RMVPE) via unmodified Applio CLI."""
    import torch

    upstream = _upstream_dir()
    core_py = upstream / "core.py"
    if not core_py.exists():
        raise RuntimeError(f"Applio upstream not found at {upstream}. Run setup_workers.sh.")
    print(f"==> RVC v2 worker ready (CUDA={torch.cuda.is_available()}). Downloading ContentVec + RMVPE...")
    subprocess.run(
        [
            sys.executable,
            str(core_py),
            "prerequisites",
            "--no-pretraineds-hifigan",
            "--models",
            "--no-exe",
        ],
        cwd=str(upstream),
        env=_clean_env(),
        check=True,
    )
    print("==> RVC v2 base models (ContentVec + RMVPE) cached & CLI verified!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, help="JSON conversion spec")
    parser.add_argument("--warmup", action="store_true", help="Pre-download base models & verify env")
    args = parser.parse_args()

    if args.warmup:
        _warmup()
        return

    if not args.spec:
        raise SystemExit("--spec is required unless --warmup is set")

    upstream = _upstream_dir()
    core_py = upstream / "core.py"
    if not core_py.exists():
        raise RuntimeError(f"Applio upstream not found at {upstream}. Run setup_workers.sh.")

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    source_wav = Path(spec["source_wav"]).resolve()
    pth_path = Path(spec["pth_path"]).resolve()
    index_raw = spec.get("index_path")
    index_path = str(Path(index_raw).resolve()) if index_raw else ""
    output_wav = Path(spec["output_wav"]).resolve()

    f0_up_key = int(spec.get("f0_up_key", 0))
    index_rate = max(0.0, min(1.0, float(spec.get("index_rate", 0.75))))
    protect = max(0.0, min(0.5, float(spec.get("protect", 0.33))))
    formant_shift = float(spec.get("formant_shift", 0.0))

    if not pth_path.exists():
        raise FileNotFoundError(f"RVC model .pth not found: {pth_path}")

    raw_tmp = output_wav.with_suffix(".rvc_raw.wav")
    raw_tmp.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(core_py),
        "infer",
        "--pitch",
        str(f0_up_key),
        "--index-rate",
        str(index_rate if index_path else 0.0),
        "--protect",
        str(protect),
        "--f0-method",
        "rmvpe",
        "--input-path",
        str(source_wav),
        "--output-path",
        str(raw_tmp),
        "--pth-path",
        str(pth_path),
        "--index-path",
        index_path,
        "--export-format",
        "WAV",
    ]

    try:
        proc = subprocess.run(
            cmd, cwd=str(upstream), env=_clean_env(), capture_output=True, text=True
        )
        if proc.returncode != 0 or not raw_tmp.exists():
            raise RuntimeError(
                f"RVC v2 inference failed (code {proc.returncode}): {proc.stderr[-500:] or proc.stdout[-500:]}"
            )
        _finalize_wav(raw_tmp, output_wav, formant_shift=formant_shift)
    finally:
        raw_tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
