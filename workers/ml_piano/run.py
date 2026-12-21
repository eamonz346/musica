"""Isolated non-invasive wrapper for ByteDance Piano Transcription (MIT + CC BY 4.0 weights)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Official PyTorch 2.6+ env var allowing legacy ByteDance CC BY 4.0 checkpoint load without modifying upstream code
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import librosa
import torch
from piano_transcription_inference import PianoTranscription, sample_rate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    audio_path = spec["input_audio"]
    output_midi = spec["output_midi"]
    checkpoint_path = spec.get("checkpoint_path")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    transcriptor = PianoTranscription(device=device, checkpoint_path=checkpoint_path)
    Path(output_midi).parent.mkdir(parents=True, exist_ok=True)
    transcriptor.transcribe(audio, output_midi)


if __name__ == "__main__":
    main()
