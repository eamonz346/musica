"""Isolated non-invasive wrapper for MR-MT3 / Omnizart (MIT) with onset-based drum fallback."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf


def _transcribe_drums_onset_fallback(audio_path: Path, output_midi: Path) -> None:
    """Clean permissive fallback (librosa onset band-split) if MR-MT3/Omnizart checkpoints aren't installed."""
    y, sr = sf.read(str(audio_path), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="drums")

    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, backtrack=False)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr)
    spec = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    max_env = max(float(np.max(onset_env)), 1e-6)

    for frame, t in zip(onset_frames, onset_times, strict=False):
        if frame >= spec.shape[1]:
            continue
        col = spec[:, frame]
        low_e = float(np.sum(col[freqs < 160]))
        mid_e = float(np.sum(col[(freqs >= 160) & (freqs < 2500)]))
        high_e = float(np.sum(col[freqs >= 2500]))
        if low_e >= mid_e and low_e >= high_e:
            pitch = 36  # Acoustic Bass Drum (GM)
        elif mid_e >= high_e:
            pitch = 38  # Acoustic Snare (GM)
        else:
            pitch = 42  # Closed Hi-Hat (GM)
        strength = float(onset_env[min(int(frame), len(onset_env) - 1)]) / max_env
        vel = max(35, min(110, int(35 + strength * 75)))
        drums.notes.append(
            pretty_midi.Note(velocity=vel, pitch=pitch, start=float(t), end=float(t) + 0.12)
        )
    pm.instruments.append(drums)
    output_midi.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(output_midi))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    audio_path = Path(spec["input_audio"])
    output_midi = Path(spec["output_midi"])
    engine = spec.get("engine", "mr_mt3")
    is_drum = bool(spec.get("is_drum", False))

    # 1. Prefer MR-MT3 CLI if installed
    mr_mt3_cli = shutil.which("mr-mt3")
    if engine == "mr_mt3" and mr_mt3_cli:
        subprocess.run(
            [mr_mt3_cli, "--input", str(audio_path), "--output", str(output_midi)],
            check=True,
        )
        return

    # 2. Prefer Omnizart CLI if installed
    omnizart_cli = shutil.which("omnizart")
    if omnizart_cli:
        mode = "drum" if is_drum else "music"
        tmp_dir = output_midi.parent / f"_omnizart_{audio_path.stem}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [omnizart_cli, mode, "transcribe", "-o", str(tmp_dir), str(audio_path)],
            check=True,
        )
        mids = list(tmp_dir.glob("*.mid"))
        if mids:
            shutil.move(str(mids[0]), str(output_midi))
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return

    # 3. Clean drum onset fallback so drums stem always yields usable GM drum MIDI
    if is_drum:
        _transcribe_drums_onset_fallback(audio_path, output_midi)
        return

    raise SystemExit("Neither MR-MT3 nor Omnizart CLI is installed in this worker.")


if __name__ == "__main__":
    main()
