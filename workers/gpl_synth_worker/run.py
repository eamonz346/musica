"""STRICTLY ISOLATED GPL-3.0 Worker: Renders MIDI through Surge XT / Dexed VST3 via pedalboard.

Communicates exclusively via --spec JSON and output WAV file so the main Musica backend
remains 100% decoupled from GPL-3.0 code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from pedalboard import load_plugin


def _find_vst3(vst3_dir: Path, backend: str) -> Path:
    patterns = {
        "surge_xt": ("*Surge*XT*.vst3", "*Surge*.vst3"),
        "dexed": ("*Dexed*.vst3", "*dexed*.vst3"),
    }
    for pat in patterns.get(backend, ("*.vst3",)):
        matches = list(vst3_dir.rglob(pat))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No VST3 plugin found for {backend} under {vst3_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    backend = spec["backend"]
    midi_path = Path(spec["midi_path"])
    output_wav = Path(spec["output_wav"])
    vst3_dir = Path(spec.get("vst3_dir", "/usr/lib/vst3"))
    synth_preset = spec.get("synth_preset")
    sr = int(spec.get("sample_rate", 44100))

    plugin_path = _find_vst3(vst3_dir, backend)
    instrument = load_plugin(str(plugin_path))
    if synth_preset:
        preset_path = Path(str(synth_preset))
        if preset_path.exists() and preset_path.is_file():
            try:
                instrument.raw_state = preset_path.read_bytes()
            except Exception:
                # Some plugins reject foreign preset chunks; fall back gracefully to default patch
                pass

    mid = mido.MidiFile(str(midi_path))
    messages: list[mido.Message] = []
    elapsed = 0.0
    for msg in mid:
        elapsed += msg.time
        if not msg.is_meta:
            messages.append(msg.copy(time=elapsed))
    duration = max(1.0, elapsed + 1.5)

    audio = instrument(messages, duration=duration, sample_rate=sr)
    # pedalboard returns shape (channels, samples) -> transpose to (samples, channels)
    audio_out = np.asarray(audio, dtype=np.float32).T
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), audio_out, sr, subtype="PCM_24")


if __name__ == "__main__":
    main()
