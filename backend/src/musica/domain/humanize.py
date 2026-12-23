"""Non-destructive stylized MIDI performance humanizer, transposer, and tempo scaler for Stage 7."""

from __future__ import annotations

import hashlib
import math
import random

import pretty_midi

from musica.domain.enums import HumanizeStyle

_PIANO_KEYWORDS = ("piano", "keys", "rhodes", "epiano", "keyboard", "harp")
_MELODY_KEYWORDS = (
    "vocal",
    "flute",
    "erhu",
    "violin",
    "cello",
    "string",
    "sax",
    "lead",
    "pad",
    "other",
)
_BASS_KEYWORDS = ("bass",)
_GUITAR_KEYWORDS = ("guitar",)


def _track_role(track_id: str, is_drum: bool, gm_program: int, preset_hint: str) -> str:
    if is_drum:
        return "drums"
    combined = f"{track_id} {preset_hint}".lower()
    if any(k in combined for k in _PIANO_KEYWORDS) or (0 <= gm_program <= 7):
        return "piano"
    if any(k in combined for k in _BASS_KEYWORDS) or (32 <= gm_program <= 39):
        return "bass"
    if any(k in combined for k in _GUITAR_KEYWORDS) or (24 <= gm_program <= 31):
        return "guitar"
    if any(k in combined for k in _MELODY_KEYWORDS) or (40 <= gm_program <= 95):
        return "melody"
    return "generic"


def _clamp_transposed_pitch(pitch: int, shift: int) -> int:
    shifted = pitch + shift
    while shifted < 12:
        shifted += 12
    while shifted > 108:
        shifted -= 12
    return shifted


def humanize_instrument(
    inst: pretty_midi.Instrument,
    *,
    track_id: str,
    bpm: float,
    gm_program: int,
    is_drum: bool,
    preset_hint: str = "",
    style: HumanizeStyle = HumanizeStyle.NATURAL,
    transpose_semitones: int = 0,
    bpm_scale: float = 1.0,
) -> pretty_midi.Instrument:
    """Return a stylized, transposed, and tempo-scaled clone of an instrument for Stage 7 rendering.

    Supports 4 distinct musical performance profiles:
    - NATURAL: Balanced acoustic micro-timing, chord rolling, legato smoothing, half-bar CC64 pedal.
    - LOFI_SWING: Laid-back ~58% 8th-note swing delay, softer warm velocity ceiling, relaxed chord roll.
    - TIGHT_GROOVE: Crisp pocket timing, punchy downbeat/backbeat accents, tighter note gates.
    - EXPRESSIVE_BALLAD: Wide 4-bar dynamic phrasing, lush arpeggio chord roll, full-bar warm sustain.
    """
    eff_scale = max(0.85, min(1.25, float(bpm_scale if bpm_scale > 0 else 1.0)))
    inv_scale = 1.0 / eff_scale
    eff_bpm = max(35.0, min(260.0, (bpm if bpm > 0 else 120.0) * eff_scale))
    eff_shift = 0 if is_drum else max(-12, min(12, int(transpose_semitones)))

    role = _track_role(track_id, is_drum, gm_program, preset_hint)
    seed_bytes = hashlib.sha256(
        f"{track_id}:{gm_program}:{style.value}:{eff_shift}:{len(inst.notes)}".encode()
    ).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))

    beat_sec = 60.0 / eff_bpm
    measure_sec = beat_sec * 4.0

    cloned = pretty_midi.Instrument(
        program=max(0, min(127, int(gm_program))),
        is_drum=bool(is_drum),
        name=inst.name,
    )
    cloned.pitch_bends = [
        pretty_midi.PitchBend(pitch=pb.pitch, time=max(0.0, pb.time * inv_scale))
        for pb in inst.pitch_bends
    ]
    cloned.control_changes = [
        pretty_midi.ControlChange(number=cc.number, value=cc.value, time=max(0.0, cc.time * inv_scale))
        for cc in inst.control_changes
    ]

    if not inst.notes:
        return cloned

    # Scale note timeline & apply semitone transposition first
    scaled_notes = [
        pretty_midi.Note(
            velocity=n.velocity,
            pitch=int(n.pitch) if is_drum else _clamp_transposed_pitch(int(n.pitch), eff_shift),
            start=max(0.0, float(n.start) * inv_scale),
            end=max(0.04, float(n.end) * inv_scale),
        )
        for n in inst.notes
    ]
    scaled_notes.sort(key=lambda n: (n.start, n.pitch))

    # Style-specific parameters
    if style == HumanizeStyle.LOFI_SWING:
        max_jitter = 0.008 if role in ("drums", "bass") else 0.013
        vel_lo, vel_hi = (44, 92) if role == "piano" else (48, 98)
        roll_base = 0.010
        phrase_amp = 4.5
        swing_ratio = 0.085  # ~58.5% swing on off-beat 8ths
    elif style == HumanizeStyle.TIGHT_GROOVE:
        max_jitter = 0.0025 if role in ("drums", "bass") else 0.004
        vel_lo, vel_hi = (60, 110) if role == "piano" else (64, 118)
        roll_base = 0.003
        phrase_amp = 2.5
        swing_ratio = 0.0
    elif style == HumanizeStyle.EXPRESSIVE_BALLAD:
        max_jitter = 0.006 if role in ("drums", "bass") else 0.011
        vel_lo, vel_hi = (44, 106) if role == "piano" else (48, 112)
        roll_base = 0.012
        phrase_amp = 8.0
        swing_ratio = 0.0
    else:  # NATURAL
        max_jitter = 0.005 if role in ("drums", "bass") else 0.008
        vel_lo, vel_hi = (52, 102) if role == "piano" else (55, 112)
        roll_base = 0.005
        phrase_amp = 4.0
        swing_ratio = 0.0

    chords: list[list[pretty_midi.Note]] = []
    for n in scaled_notes:
        if chords and abs(n.start - chords[-1][0].start) <= 0.025:
            chords[-1].append(n)
        else:
            chords.append([n])

    processed: list[pretty_midi.Note] = []
    for chord in chords:
        chord.sort(key=lambda x: x.pitch)
        base_jitter = rng.uniform(-max_jitter, max_jitter)
        roll_step = roll_base if role in ("piano", "guitar") and len(chord) >= 2 else 0.0

        for idx, n in enumerate(chord):
            pos_in_bar = (n.start % measure_sec) / beat_sec
            beat_frac = pos_in_bar - math.floor(pos_in_bar)

            # Swing delay on off-beat 8th subdivisions (around beat_frac == 0.5)
            swing_offset = 0.0
            if swing_ratio > 0.0 and 0.40 <= beat_frac <= 0.60:
                swing_offset = swing_ratio * beat_sec

            accent = 0.0
            if pos_in_bar < 0.22:
                accent = 7.0 if style == HumanizeStyle.TIGHT_GROOVE else 5.0
            elif 1.85 <= pos_in_bar <= 2.22:
                accent = 4.5 if style == HumanizeStyle.TIGHT_GROOVE else 2.0
            elif beat_frac > 0.2:
                accent = -5.0 if style == HumanizeStyle.LOFI_SWING else -3.5

            phrase_wave = phrase_amp * math.sin(2.0 * math.pi * (n.start / (measure_sec * 4.0)))
            rand_vel = rng.uniform(-3.5, 3.5)

            voice_bias = 0.0
            if role == "piano" and len(chord) >= 3 and idx < len(chord) - 1:
                voice_bias = -5.5

            raw_vel = float(n.velocity)
            norm_vel = vel_lo + (raw_vel / 127.0) * (vel_hi - vel_lo)
            eff_vel = round(
                max(22, min(122, norm_vel + accent + phrase_wave + rand_vel + voice_bias))
            )

            s0 = max(0.0, float(n.start) + swing_offset + base_jitter + idx * roll_step)
            dur = max(0.05, float(n.end) - float(n.start))
            if style == HumanizeStyle.TIGHT_GROOVE and role in ("bass", "guitar"):
                dur = max(0.05, dur * 0.92)
            processed.append(
                pretty_midi.Note(
                    velocity=eff_vel,
                    pitch=int(n.pitch),
                    start=s0,
                    end=s0 + dur,
                )
            )

    # Legato extension for melodic/sustained instruments
    if role in ("melody", "piano", "bass", "guitar") and len(processed) >= 2:
        processed.sort(key=lambda n: (n.start, n.pitch))
        legato_mult = (
            1.35
            if style == HumanizeStyle.EXPRESSIVE_BALLAD
            else (0.65 if style == HumanizeStyle.TIGHT_GROOVE else 1.0)
        )
        if role == "melody":
            max_gap = min(0.55, beat_sec * 0.85 * legato_mult)
            overlap = 0.015 if style != HumanizeStyle.TIGHT_GROOVE else 0.0
        elif role == "piano":
            max_gap = min(0.78, beat_sec * 1.2 * legato_mult)
            overlap = 0.01 if style != HumanizeStyle.TIGHT_GROOVE else 0.0
        else:
            max_gap = min(0.32, beat_sec * 0.55 * legato_mult)
            overlap = 0.0

        for i in range(len(processed) - 1):
            cur = processed[i]
            next_start: float | None = None
            for j in range(i + 1, len(processed)):
                if processed[j].start > cur.start + 0.03:
                    next_start = processed[j].start
                    break
            if next_start is None:
                continue
            gap = next_start - cur.end
            if 0.0 < gap <= max_gap:
                cur.end = max(cur.end, next_start - 0.01 + overlap)
            elif role == "piano" and (cur.end - cur.start) < 0.25 and gap > 0.0:
                cur.end = min(next_start - 0.02, cur.start + 0.36 * legato_mult)

    # Prevent same-pitch overlap note-off cancellation
    last_by_pitch: dict[int, pretty_midi.Note] = {}
    for n in processed:
        prev = last_by_pitch.get(n.pitch)
        if prev is not None and prev.end > n.start - 0.012:
            prev.end = max(prev.start + 0.03, n.start - 0.012)
        last_by_pitch[n.pitch] = n

    cloned.notes = processed

    # Automatic CC64 sustain pedal for piano/keyboard tracks
    has_cc64 = any(cc.number == 64 for cc in cloned.control_changes)
    if role == "piano" and not has_cc64 and processed:
        beats_per_pedal = (
            4.0
            if style == HumanizeStyle.EXPRESSIVE_BALLAD
            else (1.0 if style == HumanizeStyle.TIGHT_GROOVE else 2.0)
        )
        pedal_span = beat_sec * beats_per_pedal
        first_t = processed[0].start
        last_t = max(n.end for n in processed)
        t = first_t
        while t < last_t:
            window_end = min(last_t + 0.4, t + pedal_span)
            if any(t - 0.05 <= n.start < window_end for n in processed):
                down_t = max(0.0, t + 0.01)
                up_t = max(down_t + 0.08, window_end - 0.035)
                cloned.control_changes.append(
                    pretty_midi.ControlChange(number=64, value=127, time=down_t)
                )
                cloned.control_changes.append(
                    pretty_midi.ControlChange(number=64, value=0, time=up_t)
                )
            t += pedal_span

    return cloned
