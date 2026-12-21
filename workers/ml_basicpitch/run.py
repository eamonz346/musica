"""Isolated non-invasive wrapper for Spotify Basic Pitch (Apache-2.0)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    _, midi_data, _ = predict(
        spec["input_audio"],
        ICASSP_2022_MODEL_PATH,
        onset_threshold=float(spec.get("onset_threshold", 0.5)),
        frame_threshold=float(spec.get("frame_threshold", 0.3)),
        minimum_note_length=float(spec.get("min_note_ms", 58.0)),
    )
    Path(spec["output_midi"]).parent.mkdir(parents=True, exist_ok=True)
    midi_data.write(spec["output_midi"])


if __name__ == "__main__":
    main()
