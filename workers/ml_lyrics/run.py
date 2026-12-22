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
    "请不吝点赞",
    "订阅转发",
}


def _trim_word_silence(
    audio_16k: np.ndarray,
    start: float,
    end: float,
    sub_count: int,
) -> tuple[float, float]:
    """Tighten Whisper word spans that absorbed leading silence, previous-phrase decay, or interludes.

    Scans *backward* from the active vocal region near `end` and stops at the first silence gap
    (>= 220ms), so trailing reverb/breath from the preceding phrase cannot anchor `start` too early.
    """
    sr = 16000
    t0 = max(0.0, float(start))
    t1 = max(t0 + 0.04, float(end))
    min_span = max(0.06, sub_count * 0.06)
    max_natural_span = max(0.55, sub_count * 0.55)
    if (t1 - t0) <= max_natural_span or audio_16k.size == 0:
        return t0, t1

    i0 = max(0, min(len(audio_16k), int(t0 * sr)))
    i1 = max(i0, min(len(audio_16k), int(t1 * sr)))
    chunk = audio_16k[i0:i1]
    frame_len = 400  # 25ms
    hop = 160        # 10ms
    if len(chunk) < frame_len * 2:
        return t0, t1

    n_frames = 1 + (len(chunk) - frame_len) // hop
    frames = np.lib.stride_tricks.sliding_window_view(chunk, frame_len)[::hop][:n_frames]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak < 0.004:
        return t0, t1

    thresh = max(0.008, peak * 0.14)
    is_active = rms >= thresh
    active_idx = np.flatnonzero(is_active)
    if active_idx.size == 0:
        return t0, t1

    # Walk backward from the last active frame near `end` to isolate the word's own sung island
    last_frame = int(active_idx[-1])
    gap_limit_frames = 22  # 220ms silence separates previous phrase tail from new syllable onset
    island_start = last_frame
    silent_run = 0
    for f in range(last_frame - 1, -1, -1):
        if is_active[f]:
            island_start = f
            silent_run = 0
        else:
            silent_run += 1
            if silent_run >= gap_limit_frames:
                break

    first_sec = float(island_start) * (hop / sr)
    last_sec = float(last_frame) * (hop / sr) + (frame_len / sr)
    new_t0 = t0
    new_t1 = t1
    if first_sec > 0.12:
        cand_t0 = t0 + max(0.0, first_sec - 0.05)
        if t1 - cand_t0 >= min_span:
            new_t0 = cand_t0
    if (t1 - t0) - last_sec > 0.45:
        cand_t1 = min(t1, t0 + last_sec + 0.08)
        if cand_t1 - new_t0 >= min_span:
            new_t1 = cand_t1
    return round(new_t0, 4), round(new_t1, 4)


def _split_word(
    text: str,
    start: float,
    end: float,
    prob: float,
    audio_16k: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    sub = _TOKEN_RE.findall(text)
    if not sub:
        return []
    if audio_16k is not None:
        t0, t1 = _trim_word_silence(audio_16k, start, end, len(sub))
    else:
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
    hotwords: str | None = None,
) -> tuple[list[Any], Any]:
    """Run Whisper transcription on CUDA when available, cleanly falling back to CPU int8.

    Singing-tuned settings:
    - condition_on_previous_text=False prevents chorus/interlude repetition hallucinations.
    - hotwords (capped <= 120 chars) biases every 30s window consistently without exceeding
      Whisper's 448-token decoder context limit.
    - no_speech_threshold=0.95 & relaxed Silero VAD threshold=0.25 prevent dropping melodic
      singing verses whose speech probability looks low to a speech-trained classifier.
    """
    eff_hotwords = (hotwords or initial_prompt or "").strip()[:120] or None
    # Avoid passing both initial_prompt and hotwords together (can hit 448-position limit)
    eff_prompt = None if eff_hotwords else (initial_prompt or None)

    def _run_once(dev: str, compute: str) -> tuple[list[Any], Any]:
        model = WhisperModel(model_name, device=dev, compute_type=compute)
        seg_iter, info = model.transcribe(
            audio_16k,
            language=language,
            initial_prompt=eff_prompt,
            hotwords=eff_hotwords,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={
                "threshold": 0.25,
                "min_silence_duration_ms": 500,
                "speech_pad_ms": 200,
            },
            condition_on_previous_text=False,
            no_speech_threshold=0.95,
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
    hotwords = spec.get("hotwords") or None

    audio_16k = _decode_audio_16k_mono(audio_path)
    segments, info = _transcribe_with_fallback(
        audio_16k,
        model_name=model_name,
        device=device,
        language=language,
        initial_prompt=initial_prompt,
        hotwords=hotwords,
    )

    tokens: list[dict[str, Any]] = []
    text_parts: list[str] = []

    def _append_monotonic(new_toks: list[dict[str, Any]]) -> None:
        for tok in new_toks:
            if tokens and tok["start_sec"] < tokens[-1]["start_sec"]:
                tok["start_sec"] = round(tokens[-1]["start_sec"] + 0.01, 4)
                tok["end_sec"] = max(round(tok["start_sec"] + 0.03, 4), tok["end_sec"])
            tokens.append(tok)

    for seg in segments:
        seg_text = (seg.text or "").strip()
        if not seg_text:
            continue
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        # Singing vocals routinely score no_speech_prob 0.80..0.97 in Whisper; only drop extreme silence.
        if no_speech > 0.985:
            continue
        norm_seg = seg_text.lower().strip(" .!?,。！？，")
        if any(h in norm_seg for h in _HALLUCINATION_PHRASES) and (
            no_speech > 0.55 or len(norm_seg) <= 18
        ):
            continue

        text_parts.append(seg_text)
        words = getattr(seg, "words", None) or []
        if words:
            for w in words:
                _append_monotonic(
                    _split_word(
                        str(getattr(w, "word", "")),
                        float(getattr(w, "start", seg.start)),
                        float(getattr(w, "end", seg.end)),
                        float(getattr(w, "probability", 0.75)),
                        audio_16k=audio_16k,
                    )
                )
        else:
            _append_monotonic(
                _split_word(seg_text, float(seg.start), float(seg.end), 0.7, audio_16k=audio_16k)
            )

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
