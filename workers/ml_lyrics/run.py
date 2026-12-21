"""Isolated non-invasive wrapper for faster-whisper (MIT) vocal lyric transcription."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from faster_whisper import WhisperModel

_TOKEN_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*"
)
_HALLUCINATION_PHRASES = {
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subtitles by",
    "谢谢观看",
    "感谢观看",
    "请订阅",
    "字幕由",
    "中文字幕",
}


def _load_model(model_name: str, requested_device: str) -> WhisperModel:
    if requested_device in ("auto", "cuda"):
        try:
            return WhisperModel(model_name, device="cuda", compute_type="float16")
        except Exception:
            if requested_device == "cuda":
                try:
                    return WhisperModel(model_name, device="cuda", compute_type="int8")
                except Exception:
                    pass
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def _split_word(text: str, start: float, end: float, prob: float) -> list[dict[str, Any]]:
    sub = _TOKEN_RE.findall(text)
    if not sub:
        return []
    t0 = max(0.0, float(start))
    t1 = max(t0 + 0.04, float(end))
    step = (t1 - t0) / len(sub)
    conf = max(0.0, min(1.0, float(prob)))
    out: list[dict[str, Any]] = []
    for idx, tok in enumerate(sub):
        s0 = round(t0 + idx * step, 4)
        s1 = round(t0 + (idx + 1) * step, 4)
        out.append(
            {
                "text": tok,
                "start_sec": s0,
                "end_sec": max(s0 + 0.03, s1),
                "confidence": round(conf, 4),
                "source": "asr",
            }
        )
    return out


def _decode_audio_16k_mono(audio_path: str) -> np.ndarray:
    """Decode any audio file to 16kHz mono float32 PCM via ffmpeg, bypassing PyAV API breaks."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH; cannot decode vocal audio for Whisper")
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        audio_path,
        "-f",
        "f32le",
        "-ac",
        "1",
        "-acodec",
        "pcm_f32le",
        "-ar",
        "16000",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed: {proc.stderr.decode('utf-8', 'ignore')[-300:]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _transcribe_with_fallback(
    audio_16k: np.ndarray,
    *,
    model_name: str,
    device: str,
    language: str | None,
    initial_prompt: str | None,
) -> tuple[list[Any], Any]:
    """Run Whisper transcription on CUDA when available, cleanly falling back to CPU int8."""
    def _run_once(dev: str, compute: str) -> tuple[list[Any], Any]:
        model = WhisperModel(model_name, device=dev, compute_type=compute)
        seg_iter, info = model.transcribe(
            audio_16k,
            language=language,
            initial_prompt=initial_prompt,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            condition_on_previous_text=True,
            beam_size=5,
        )
        # Materialize generator inside try-block so lazy CUDA/cuBLAS errors trigger fallback cleanly
        return list(seg_iter), info

    if device in ("auto", "cuda"):
        try:
            return _run_once("cuda", "float16")
        except Exception:
            try:
                return _run_once("cuda", "int8")
            except Exception:
                if device == "cuda":
                    raise
    return _run_once("cpu", "int8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    audio_path = str(spec["input_audio"])
    out_json = Path(spec["output_json"])
    model_name = str(spec.get("model") or "small")
    device = str(spec.get("device") or "auto")
    language = spec.get("language") or None
    initial_prompt = spec.get("initial_prompt") or None

    audio_16k = _decode_audio_16k_mono(audio_path)
    segments, info = _transcribe_with_fallback(
        audio_16k,
        model_name=model_name,
        device=device,
        language=language,
        initial_prompt=initial_prompt,
    )

    tokens: list[dict[str, Any]] = []
    text_parts: list[str] = []

    for seg in segments:
        seg_text = (seg.text or "").strip()
        if not seg_text:
            continue
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        if no_speech > 0.78:
            continue
        norm_seg = seg_text.lower().strip(" .!?,。！？，")
        if no_speech > 0.35 and any(h in norm_seg for h in _HALLUCINATION_PHRASES):
            continue

        text_parts.append(seg_text)
        words = getattr(seg, "words", None) or []
        if words:
            for w in words:
                tokens.extend(
                    _split_word(
                        str(getattr(w, "word", "")),
                        float(getattr(w, "start", seg.start)),
                        float(getattr(w, "end", seg.end)),
                        float(getattr(w, "probability", 0.75)),
                    )
                )
        else:
            tokens.extend(_split_word(seg_text, float(seg.start), float(seg.end), 0.7))

    tokens.sort(key=lambda t: (t["start_sec"], t["end_sec"]))
    payload = {
        "language": getattr(info, "language", language),
        "model": model_name,
        "raw_text": " ".join(text_parts).strip(),
        "tokens": tokens,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
