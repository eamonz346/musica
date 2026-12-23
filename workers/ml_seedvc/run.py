"""Isolated non-invasive black-box wrapper for Plachtaa/seed-vc (Apache-2.0) singing voice conversion."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
# Avoid stale ~/.cache/huggingface/token causing 401 on public Seed-VC / BigVGAN repositories
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def _upstream_dir() -> Path:
    return Path(__file__).resolve().parent / "_upstream" / "seed-vc"


def _clean_env(upstream: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env.setdefault("HF_HUB_ETAG_TIMEOUT", "2")
    # If all checkpoints were already cached by setup_workers.sh, enable instant offline load if network is unreachable
    ckpt_dir = upstream / "checkpoints"
    if (ckpt_dir / "hf_cache").exists() and any(ckpt_dir.rglob("*DiT_seed_v2*f0_44k*.pth")):
        import socket

        try:
            socket.getaddrinfo("huggingface.co", 443)
        except OSError:
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def _apply_post_ffmpeg(
    src_wav: Path,
    out_wav: Path,
    *,
    formant_shift: float = 0.0,
) -> None:
    """Convert output to 44.1kHz stereo 24-bit WAV, optionally applying subtle formant shift."""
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
    """Run an end-to-end 4-step singing VC warmup via unmodified inference.py to fetch all weights & verify CUDA."""
    import soundfile as sf
    import torch

    upstream = _upstream_dir()
    infer_script = upstream / "inference.py"
    if not infer_script.exists():
        raise RuntimeError(f"Seed-VC upstream not found at {upstream}")

    use_fp16 = torch.cuda.is_available()
    print(f"==> Warming up Seed-VC singing pipeline (CUDA={use_fp16})...")
    with tempfile.TemporaryDirectory(prefix="seedvc_warmup_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        # Create a 2.0s 440Hz harmonic test tone so warmup completes in ~3 seconds after downloading weights
        sr = 44100
        import numpy as np

        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
        sig = (0.25 * np.sin(2.0 * np.pi * 330.0 * t) + 0.12 * np.sin(2.0 * np.pi * 660.0 * t)).astype(
            np.float32
        )
        src_w = tmp_p / "src.wav"
        ref_w = tmp_p / "ref.wav"
        sf.write(str(src_w), sig, sr)
        sf.write(str(ref_w), sig, sr)

        out_dir = tmp_p / "out"
        cmd = [
            sys.executable,
            str(infer_script),
            "--source",
            str(src_w),
            "--target",
            str(ref_w),
            "--output",
            str(out_dir),
            "--diffusion-steps",
            "4",
            "--f0-condition",
            "True",
            "--auto-f0-adjust",
            "False",
            "--semi-tone-shift",
            "0",
            "--fp16",
            "True" if use_fp16 else "False",
        ]
        proc = subprocess.run(cmd, cwd=str(upstream), env=_clean_env(upstream), text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Seed-VC warmup failed with exit code {proc.returncode}")
    print("==> Seed-VC checkpoints downloaded & live GPU/CPU singing inference verified!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, help="JSON conversion spec")
    parser.add_argument("--warmup", action="store_true", help="Pre-download HF checkpoints & smoke test")
    args = parser.parse_args()

    if args.warmup:
        _warmup()
        return

    if not args.spec:
        raise SystemExit("--spec is required unless --warmup is set")

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    source_wav = Path(spec["source_wav"]).resolve()
    target_ref_wav = Path(spec["target_ref_wav"]).resolve()
    output_wav = Path(spec["output_wav"]).resolve()
    semi_tone_shift = int(spec.get("semi_tone_shift", 0))
    diffusion_steps = max(4, min(50, int(spec.get("diffusion_steps", 25))))
    auto_f0_adjust = bool(spec.get("auto_f0_adjust", False))
    formant_shift = float(spec.get("formant_shift", 0.0))

    upstream = _upstream_dir()
    infer_script = upstream / "inference.py"
    if not infer_script.exists():
        raise RuntimeError(
            f"Seed-VC upstream repo not found at {upstream}. Run `bash scripts/setup_workers.sh`."
        )

    import torch

    use_fp16 = torch.cuda.is_available()
    eff_steps = diffusion_steps if use_fp16 else min(diffusion_steps, 6)

    with tempfile.TemporaryDirectory(prefix="seedvc_") as tmp_dir:
        cmd = [
            sys.executable,
            str(infer_script),
            "--source",
            str(source_wav),
            "--target",
            str(target_ref_wav),
            "--output",
            tmp_dir,
            "--diffusion-steps",
            str(eff_steps),
            "--length-adjust",
            "1.0",
            "--inference-cfg-rate",
            "0.7",
            "--f0-condition",
            "True",
            "--auto-f0-adjust",
            "True" if auto_f0_adjust else "False",
            "--semi-tone-shift",
            str(semi_tone_shift),
            "--fp16",
            "True" if use_fp16 else "False",
        ]
        proc = subprocess.run(
            cmd, cwd=str(upstream), env=_clean_env(upstream), capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Seed-VC inference failed (code {proc.returncode}): {proc.stderr[-600:] or proc.stdout[-600:]}"
            )
        produced = sorted(Path(tmp_dir).glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not produced:
            raise RuntimeError("Seed-VC finished without producing an output .wav file")
        _apply_post_ffmpeg(produced[0], output_wav, formant_shift=formant_shift)


if __name__ == "__main__":
    main()
