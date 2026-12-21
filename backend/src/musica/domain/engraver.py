"""Musical notation cleanup, ballad BPM guard, and automatic chord recognition.

Separates publication-grade sheet music readability from raw MIDI transcription
(Stage 7 Hybrid Remake continues using the untouched expressive performance MIDI).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import librosa
import numpy as np
from numpy.typing import NDArray

from musica.domain.patch import ChordEntry, NoteEntry, NoteIndex

# Clean musical durations in beats (never produce ugly 5/16ths or 7/16ths in clean mode)
_CLEAN_DUR_BEATS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
_DETAILED_DUR_BEATS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)

# Standard 6-piece GM drum kit mapping for clean percussion notation
_DRUM_KIT_MAP: list[tuple[set[int], int]] = [
    ({35, 36}, 36),                        # Kick
    ({37, 38, 39, 40}, 38),                # Snare / Side Stick
    ({42, 44}, 42),                        # Closed / Pedal Hi-Hat
    ({46}, 46),                            # Open Hi-Hat
    ({49, 51, 52, 53, 55, 57, 59}, 49),    # Crash / Ride Cymbal
    ({41, 43, 45, 47, 48, 50}, 45),        # Toms
]

_PC_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_PC_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Build 24 major/minor triad chroma templates (12 major, 12 minor)
_CHORD_TEMPLATES: list[tuple[int, bool, NDArray[np.float64]]] = []
for _root in range(12):
    _maj = np.zeros(12, dtype=np.float64)
    _maj[_root] = 1.0
    _maj[(_root + 4) % 12] = 0.85
    _maj[(_root + 7) % 12] = 0.90
    _maj /= np.linalg.norm(_maj)
    _CHORD_TEMPLATES.append((_root, False, _maj))

    _min = np.zeros(12, dtype=np.float64)
    _min[_root] = 1.0
    _min[(_root + 3) % 12] = 0.85
    _min[(_root + 7) % 12] = 0.90
    _min /= np.linalg.norm(_min)
    _CHORD_TEMPLATES.append((_root, True, _min))


def snap_drum_pitch(pitch: int) -> int:
    for group, target in _DRUM_KIT_MAP:
        if pitch in group:
            return target
    if pitch < 38:
        return 36
    if pitch < 42:
        return 38
    if pitch < 48:
        return 42
    return 49


def normalize_ballad_bpm(
    bpm: float,
    melodic_notes: list[tuple[float, float, int, int]],
    asr_onsets: list[float] | None = None,
) -> tuple[float, bool]:
    """Guard against librosa octave-doubling on slow ballads (e.g. 74 BPM detected as 148 BPM).

    Uses both deduplicated melodic pacing and (when available) ASR syllable cadence.
    Returns (adjusted_bpm, was_adjusted).
    """
    if bpm < 52.0:
        return round(bpm * 2.0, 2), True
    if bpm <= 132.0:
        return round(bpm, 2), False

    beat_sec = 60.0 / bpm

    # Strongest signal: vocal syllable rate from ASR.
    # In slow ballads doubled to ~145 BPM (beat ~0.41s), singers average ~1 syllable per beat (~0.40s+),
    # which musically corresponds to 1 syllable per eighth note at ~73 BPM!
    if asr_onsets and len(asr_onsets) >= 12:
        sorted_asr = sorted(asr_onsets)
        asr_iois = [
            sorted_asr[i + 1] - sorted_asr[i]
            for i in range(len(sorted_asr) - 1)
            if 0.08 <= (sorted_asr[i + 1] - sorted_asr[i]) <= 2.5
        ]
        if len(asr_iois) >= 8 and float(np.median(asr_iois)) >= beat_sec * 0.88:
            return round(bpm / 2.0, 2), True

    if len(melodic_notes) < 12:
        return round(bpm, 2), False

    sorted_notes = sorted(melodic_notes, key=lambda x: x[0])
    # Deduplicate overlapping polyphonic bleed/vibrato before measuring melodic pacing
    dedup_onsets: list[tuple[float, float]] = []
    for s, e, _p, v in sorted_notes:
        if (e - s) < 0.10 or v < 28:
            continue
        if dedup_onsets and (s - dedup_onsets[-1][0]) < 0.12:
            dedup_onsets[-1] = (dedup_onsets[-1][0], max(dedup_onsets[-1][1], e))
        else:
            dedup_onsets.append((s, e))

    if len(dedup_onsets) < 8:
        return round(bpm, 2), False

    durs = [e - s for s, e in dedup_onsets]
    iois = [
        dedup_onsets[i + 1][0] - dedup_onsets[i][0]
        for i in range(len(dedup_onsets) - 1)
        if 0.12 <= (dedup_onsets[i + 1][0] - dedup_onsets[i][0]) <= 3.5
    ]
    if not durs or not iois:
        return round(bpm, 2), False

    med_dur = float(np.median(durs))
    med_ioi = float(np.median(iois))
    if med_ioi >= beat_sec * 1.05 or med_dur >= beat_sec * 0.85:
        return round(bpm / 2.0, 2), True
    return round(bpm, 2), False


def _snap_duration_beats(
    beats: float,
    profile: Literal["clean", "detailed"],
    allow_sixteenth: bool = False,
) -> float:
    table = _DETAILED_DUR_BEATS if (profile == "detailed" or allow_sixteenth) else _CLEAN_DUR_BEATS
    clamped = max(table[0], min(4.0, beats))
    return min(table, key=lambda cand: abs(cand - clamped))


def _has_onset_between(onsets: list[float], t_a: float, t_b: float) -> bool:
    return any(t_a + 0.05 < t < t_b - 0.03 for t in onsets)


def _near_any_span(start: float, end: float, spans: list[tuple[float, float]], pad: float = 1.2) -> bool:
    return any(end >= s0 - pad and start <= s1 + pad for s0, s1 in spans)


def _clean_monophonic_notes(
    raw_notes: list[tuple[float, float, int, int]],
    *,
    beat_sec: float,
    profile: Literal["clean", "detailed"],
    prefer_lowest: bool = False,
    asr_spans: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float, int, int]]:
    """Clean raw polyphonic MIDI notes into a crisp, non-overlapping monophonic line."""
    if not raw_notes:
        return []

    min_dur = 0.09 if profile == "clean" else 0.055
    min_vel = 28 if profile == "clean" else 22
    filtered = [
        (s, e, p, v) for s, e, p, v in raw_notes if (e - s) >= min_dur and v >= min_vel
    ]
    if not filtered:
        filtered = list(raw_notes)

    # For vocal melody in clean mode, strip pure instrumental-intro/interlude bleed outside ASR spans
    if not prefer_lowest and profile == "clean" and asr_spans and len(asr_spans) >= 6:
        in_vocal = [x for x in filtered if _near_any_span(x[0], x[1], asr_spans, pad=1.1)]
        if in_vocal:
            filtered = in_vocal

    # For electric bass, clamp to realistic 4-string bass register (E1..G3) so bass_8 stays inside the staff
    if prefer_lowest:
        bass_max = 55 if profile == "clean" else 60
        bass_pruned = [x for x in filtered if 28 <= x[2] <= bass_max]
        if bass_pruned:
            filtered = bass_pruned

    # For vocal melody, strip extreme low & high instrumental bleed outliers
    if not prefer_lowest and len(filtered) >= 16:
        med_pitch = float(np.median([p for _, _, p, _ in filtered]))
        low_span = 11.0 if profile == "clean" else 14.0
        high_span = 11.0 if profile == "clean" else 15.0
        low_floor = med_pitch - low_span
        high_ceil = med_pitch + high_span
        pruned = [x for x in filtered if low_floor <= x[2] <= high_ceil]
        if pruned:
            filtered = pruned

    # Sort by onset; prefer stronger velocity / melodic pitch
    filtered.sort(key=lambda x: (x[0], -x[3], x[2] if prefer_lowest else -x[2]))

    # 1. Resolve overlapping simultaneous notes (bleed/overtones -> single melodic contour)
    mono: list[list[float]] = []  # [start, end, pitch, vel]
    for start, end, pitch, vel in filtered:
        if not mono:
            mono.append([start, end, float(pitch), float(vel)])
            continue

        prev = mono[-1]
        p_start, p_end, p_pitch, p_vel = prev
        # Nearly simultaneous onset -> pick the better melodic candidate
        if start - p_start <= 0.07:
            if prefer_lowest:
                take_new = pitch < p_pitch and vel >= p_vel * 0.72
            else:
                ref_pitch = mono[-2][2] if len(mono) >= 2 else p_pitch
                new_score = vel * min(1.2, (end - start) + 0.3) - abs(pitch - ref_pitch) * 1.4
                old_score = p_vel * min(1.2, (p_end - p_start) + 0.3) - abs(p_pitch - ref_pitch) * 1.4
                take_new = new_score > old_score
            if take_new:
                mono[-1] = [start, end, float(pitch), float(vel)]
            continue

        # Strictly enclosed harmonic ghost note inside a stronger sustained note -> discard
        if end <= p_end - 0.02 and vel < p_vel * 1.15 and abs(pitch - p_pitch) >= 5:
            continue

        # Trim previous note cleanly at new onset
        if p_end > start:
            if start - p_start < min_dur * 0.65 and vel > p_vel:
                mono[-1] = [start, end, float(pitch), float(vel)]
                continue
            prev[1] = start

        mono.append([start, end, float(pitch), float(vel)])

    # 1b. Strip isolated single-note harmonic bleed spikes (e.g. erhu/pipa jumping +9 semitones up and right back down)
    if not prefer_lowest and len(mono) >= 3:
        spike_thresh = 8.0 if profile == "clean" else 11.0
        cleaned_spikes: list[list[float]] = []
        for idx, cur in enumerate(mono):
            if 0 < idx < len(mono) - 1:
                prev_p = mono[idx - 1][2]
                next_p = mono[idx + 1][2]
                if (
                    cur[2] - prev_p >= spike_thresh
                    and cur[2] - next_p >= spike_thresh
                    and (cur[1] - cur[0]) < beat_sec * 1.2
                ):
                    continue
            cleaned_spikes.append(cur)
        if cleaned_spikes:
            mono = cleaned_spikes

    # 2. Merge vibrato / micro-retrigger splits on identical pitch
    #    NEVER merge across an ASR syllable onset so same-pitch lyrics (e.g. 单-伫, 假-装) stay distinct!
    asr_onsets = [s0 for s0, _ in (asr_spans or [])]
    merge_gap = 0.09 if profile == "clean" else 0.045
    merged: list[list[float]] = []
    for item in mono:
        can_merge = (
            merged
            and int(merged[-1][2]) == int(item[2])
            and (item[0] - merged[-1][1]) <= merge_gap
            and (item[1] - merged[-1][0]) <= beat_sec * 3.0
            and not _has_onset_between(asr_onsets, merged[-1][0], item[1])
        )
        if can_merge:
            merged[-1][1] = max(merged[-1][1], item[1])
            merged[-1][3] = max(merged[-1][3], item[3])
        else:
            merged.append(item)

    # 3. Quantize to clean rhythmic grid & guarantee zero overlaps.
    #    In slow ballads (beat_sec >= 0.63s, i.e. <= 95 BPM), 16th-note = ~0.20s is needed for natural syllables!
    allow_16th = (profile == "detailed") or (not prefer_lowest and beat_sec >= 0.63)
    grid_beats = 0.25 if allow_16th else 0.5
    grid_sec = beat_sec * grid_beats

    quantized: list[list[float]] = []
    for q_s_raw, q_e_raw, q_p_raw, q_v_raw in merged:
        q_start = max(0.0, round(q_s_raw / grid_sec) * grid_sec)
        dur_beats = _snap_duration_beats(
            (q_e_raw - q_s_raw) / beat_sec, profile, allow_sixteenth=allow_16th
        )
        q_dur = dur_beats * beat_sec
        if quantized and abs(q_start - quantized[-1][0]) < 1e-4:
            if q_v_raw > quantized[-1][3]:
                quantized[-1] = [q_start, q_dur, q_p_raw, q_v_raw]
            continue
        quantized.append([q_start, q_dur, q_p_raw, q_v_raw])

    # Clamp durations so note[i] never overlaps note[i+1], and fill tiny choppy 16th-note gaps
    # within the same sung phrase so the staff isn't littered with jittery r16 rests.
    out: list[tuple[float, float, int, int]] = []
    for idx, (q_start, q_dur, q_p, q_v) in enumerate(quantized):
        if idx + 1 < len(quantized):
            avail = quantized[idx + 1][0] - q_start
            if avail > 0 and q_dur > avail:
                snapped = (
                    _snap_duration_beats(avail / beat_sec, profile, allow_sixteenth=allow_16th)
                    * beat_sec
                )
                q_dur = min(avail, snapped) if snapped <= avail + 1e-4 else avail
            elif profile == "clean" and avail > q_dur:
                gap = avail - q_dur
                # Close tiny 1-step (16th-note) micro-rests into clean legato phrasing
                if gap <= grid_sec * 1.15 and avail <= beat_sec * 2.0:
                    snapped = (
                        _snap_duration_beats(avail / beat_sec, profile, allow_sixteenth=allow_16th)
                        * beat_sec
                    )
                    if snapped <= avail + 1e-4:
                        q_dur = snapped
        q_dur = max(grid_sec, round(q_dur, 4))
        out.append((round(q_start, 4), q_dur, int(q_p), int(q_v)))
    return out


def _clean_polyphonic_notes(
    raw_notes: list[tuple[float, float, int, int]],
    *,
    beat_sec: float,
    profile: Literal["clean", "detailed"],
) -> list[tuple[float, float, int, int]]:
    """Clean accompaniment (piano/guitar/other) into playable RH/LH chord-grouped notation."""
    if not raw_notes:
        return []

    min_dur = 0.10 if profile == "clean" else 0.05
    min_vel = 32 if profile == "clean" else 22
    min_pitch, max_pitch = (36, 84) if profile == "clean" else (33, 96)  # C2..C6 clean playable range
    grid_beats = 0.5 if profile == "clean" else 0.25
    grid_sec = beat_sec * grid_beats
    max_per_hand = 3 if profile == "clean" else 4

    by_onset: dict[float, list[tuple[float, int, int]]] = {}
    for start, end, pitch, vel in raw_notes:
        if (end - start) < min_dur or vel < min_vel:
            continue
        if not (min_pitch <= pitch <= max_pitch):
            continue
        q_start = round(max(0.0, round(start / grid_sec) * grid_sec), 4)
        q_dur = round(_snap_duration_beats((end - start) / beat_sec, profile) * beat_sec, 4)
        by_onset.setdefault(q_start, []).append((q_dur, pitch, vel))

    onsets = sorted(by_onset.keys())
    out: list[tuple[float, float, int, int]] = []
    for idx, q_start in enumerate(onsets):
        # Deduplicate pitch at same onset, keep highest velocity
        best_by_pitch: dict[int, tuple[float, int]] = {}
        for dur, pitch, vel in by_onset[q_start]:
            prev = best_by_pitch.get(pitch)
            if prev is None or vel > prev[1]:
                best_by_pitch[pitch] = (dur, vel)

        # Split into RH (>= C4=60) and LH (< 60), cap notes per hand & prevent giant unplayable clusters
        rh = sorted(
            [(p, dv) for p, dv in best_by_pitch.items() if p >= 60],
            key=lambda kv: (-kv[1][1], kv[0]),
        )[:max_per_hand]
        lh = sorted(
            [(p, dv) for p, dv in best_by_pitch.items() if p < 60],
            key=lambda kv: (-kv[1][1], kv[0]),
        )[:max_per_hand]
        ranked = rh + lh
        if not ranked:
            continue

        median_dur = float(np.median([v[0] for _, v in ranked]))
        shared_dur = _snap_duration_beats(median_dur / beat_sec, profile) * beat_sec
        if idx + 1 < len(onsets):
            avail = onsets[idx + 1] - q_start
            if avail > 0 and shared_dur > avail:
                shared_dur = max(
                    grid_sec,
                    min(avail, _snap_duration_beats(avail / beat_sec, profile) * beat_sec),
                )
        shared_dur = round(max(grid_sec, shared_dur), 4)

        for pitch, (_, vel) in sorted(ranked, key=lambda kv: kv[0]):
            out.append((q_start, shared_dur, pitch, vel))
    return out


def _clean_drum_notes(
    raw_notes: list[tuple[float, float, int, int]],
    *,
    beat_sec: float,
    profile: Literal["clean", "detailed"],
) -> list[tuple[float, float, int, int]]:
    """Quantize drums onto standard 6-piece GM kit positions with crisp uniform durations."""
    if not raw_notes:
        return []

    grid_beats = 0.5 if profile == "clean" else 0.25
    grid_sec = beat_sec * grid_beats
    min_vel = 28 if profile == "clean" else 20

    dedup: dict[tuple[float, int], int] = {}
    for start, _end, pitch, vel in raw_notes:
        if vel < min_vel:
            continue
        q_start = round(max(0.0, round(start / grid_sec) * grid_sec), 4)
        kit_p = snap_drum_pitch(pitch)
        key = (q_start, kit_p)
        if key not in dedup or vel > dedup[key]:
            dedup[key] = vel

    dur = round(grid_sec, 4)
    return [(s, dur, p, v) for (s, p), v in sorted(dedup.items())]


def clean_track_for_engraving(
    track_id: str,
    raw_notes: list[tuple[float, float, int, int]],
    *,
    is_drum: bool,
    beat_sec: float,
    profile: Literal["clean", "detailed"],
    asr_spans: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float, int, int]]:
    """Dispatch track-appropriate musical cleaning for readable sheet music engraving."""
    key_l = track_id.lower()
    if is_drum or key_l == "drums":
        return _clean_drum_notes(raw_notes, beat_sec=beat_sec, profile=profile)
    if key_l == "vocals":
        return _clean_monophonic_notes(
            raw_notes,
            beat_sec=beat_sec,
            profile=profile,
            prefer_lowest=False,
            asr_spans=asr_spans,
        )
    if key_l == "bass":
        return _clean_monophonic_notes(raw_notes, beat_sec=beat_sec, profile=profile, prefer_lowest=True)
    return _clean_polyphonic_notes(raw_notes, beat_sec=beat_sec, profile=profile)


def _diatonic_chords(key_fifths: int, key_mode: Literal["major", "minor"]) -> set[tuple[int, bool]]:
    """Return the set of (root_pc, is_minor) diatonic triads in the given key."""
    tonic_maj = (key_fifths * 7) % 12
    if key_mode == "minor":
        tonic = (tonic_maj - 3) % 12
        # i, III, iv, v, V, VI, VII
        return {
            (tonic, True),
            ((tonic + 3) % 12, False),
            ((tonic + 5) % 12, True),
            ((tonic + 7) % 12, True),
            ((tonic + 7) % 12, False),
            ((tonic + 8) % 12, False),
            ((tonic + 10) % 12, False),
        }
    # I, ii, iii, IV, V, vi
    return {
        (tonic_maj, False),
        ((tonic_maj + 2) % 12, True),
        ((tonic_maj + 4) % 12, True),
        ((tonic_maj + 5) % 12, False),
        ((tonic_maj + 7) % 12, False),
        ((tonic_maj + 9) % 12, True),
    }


def _format_chord_symbol(root_pc: int, is_minor: bool, key_fifths: int) -> str:
    names = _PC_NAMES_FLAT if key_fifths < 0 else _PC_NAMES_SHARP
    return f"{names[root_pc]}{'m' if is_minor else ''}"


def detect_chords_from_audio_or_notes(
    *,
    stem_paths: dict[str, Path],
    ni: NoteIndex,
) -> list[ChordEntry]:
    """Detect clean per-measure chord symbols using chroma CQT (preferred) or MIDI harmony fallback."""
    num_s, den_s = ni.time_signature.split("/")
    beats_per_measure = max(1.0, int(num_s) * (4.0 / int(den_s)))
    beat_sec = 60.0 / max(20.0, ni.bpm)
    bar_sec = beats_per_measure * beat_sec
    total_bars = min(240, max(1, int(np.ceil(max(ni.duration_sec, bar_sec) / bar_sec))))
    diatonic = _diatonic_chords(ni.key_fifths, ni.key_mode)

    # Prefer harmonic accompaniment audio stems (other + piano + bass)
    harmonic_paths = [
        stem_paths[k]
        for k in ("other", "piano", "guitar", "bass")
        if k in stem_paths and stem_paths[k].exists()
    ]

    bar_chromas: list[NDArray[np.float64] | None] = [None] * total_bars
    if harmonic_paths:
        try:
            sr = 22050
            mix: NDArray[np.float64] | None = None
            for p in harmonic_paths:
                y_raw, _ = librosa.load(str(p), sr=sr, mono=True)
                y = np.asarray(y_raw, dtype=np.float64)
                weight = 0.65 if p.stem == "bass" else 1.0
                if mix is None:
                    mix = y * weight
                else:
                    max_len = max(len(mix), len(y))
                    if len(mix) < max_len:
                        mix = np.pad(mix, (0, max_len - len(mix)))
                    if len(y) < max_len:
                        y = np.pad(y, (0, max_len - len(y)))
                    mix = mix + y * weight
            if mix is not None and len(mix) > sr // 2:
                hop = 512
                chroma = np.asarray(librosa.feature.chroma_cqt(y=mix, sr=sr, hop_length=hop), dtype=np.float64)
                times = np.asarray(librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop), dtype=np.float64)
                for b in range(total_bars):
                    t0 = b * bar_sec
                    t1 = (b + 1) * bar_sec
                    mask = (times >= t0) & (times < t1)
                    if not np.any(mask):
                        continue
                    vec = np.asarray(chroma[:, mask].mean(axis=1), dtype=np.float64)
                    norm = float(np.linalg.norm(vec))
                    if norm > 0.15:
                        bar_chromas[b] = vec / norm
        except Exception:
            bar_chromas = [None] * total_bars

    # Fallback: build pitch-class histogram per bar from non-drum MIDI notes
    if not any(v is not None for v in bar_chromas):
        by_bar: dict[int, NDArray[np.float64]] = {}
        for note in ni.notes:
            if note.is_drum:
                continue
            b_idx = note.measure - 1
            if 0 <= b_idx < total_bars:
                vec = by_bar.setdefault(b_idx, np.zeros(12, dtype=np.float64))
                weight = 1.4 if note.track_id == "bass" else 1.0
                vec[note.pitch_midi % 12] += max(0.25, note.duration_sec) * weight
        for b_idx, vec in by_bar.items():
            norm = float(np.linalg.norm(vec))
            if norm > 1e-6:
                bar_chromas[b_idx] = vec / norm

    chords: list[ChordEntry] = []
    prev_symbol: str | None = None
    for b in range(total_bars):
        bar_vec = bar_chromas[b]
        if bar_vec is None:
            continue
        best_sym: str | None = None
        best_score = -1e9
        for root_pc, is_minor, tmpl in _CHORD_TEMPLATES:
            score = float(np.dot(bar_vec, tmpl))
            if (root_pc, is_minor) in diatonic:
                score += 0.12
            sym = _format_chord_symbol(root_pc, is_minor, ni.key_fifths)
            if sym == prev_symbol:
                score += 0.05  # mild inertia to suppress jitter
            if score > best_score:
                best_score = score
                best_sym = sym
        if best_sym and best_score >= 0.48:
            # Emit on chord change or every 4-bar phrase boundary for clean Lead Sheet readability
            if best_sym != prev_symbol or b % 4 == 0:
                chords.append(ChordEntry(measure=b + 1, beat=0.0, symbol=best_sym))
            prev_symbol = best_sym

    return chords


def build_clean_music21_score_tracks(ni: NoteIndex) -> dict[str, list[NoteEntry]]:
    """Group NoteIndex notes cleanly by track_id."""
    by_track: dict[str, list[NoteEntry]] = {}
    for n in ni.notes:
        by_track.setdefault(n.track_id, []).append(n)
    return by_track
