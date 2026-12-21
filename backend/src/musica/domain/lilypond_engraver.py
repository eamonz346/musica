"""Publication-grade LilyPond engraver for Lead Sheets, Full Band Scores, and rhythmic Jianpu.

Engraving standards implemented:
- Piano Grand Staff (`\\new PianoStaff` RH Treble + LH Bass split at C4 with curly brace)
- Electric Bass octave-transposing clef (`\\clef "bass_8"`) to eliminate low ledger-line clutter
- Two-voice Drums (`\\voiceOne` hands stems-up with clean `hh` without redundant `+`, `\\voiceTwo` kick stems-down)
- Centered full-measure rests (`R1`), beat-boundary & 4/4 mid-bar rhythm/rest grouping
- Vocal melisma slurs `(` ... `)` with lyric extenders `__`
- Rehearsal marks (`Intro`, `Verse`, `Chorus`, `A`/`B`/`C`), baseline dynamics (`\\mf`, `\\mp`),
  `\\new StaffGroup` band bracket, and dynamic LilyPond horizontal layout (no rigid forced breaks)
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from musica.domain.patch import ChordEntry, NoteEntry, NoteIndex

_FIFTHS_TO_LY_KEY: dict[int, tuple[str, str]] = {
    -7: ("ces", "aes"),
    -6: ("ges", "ees"),
    -5: ("des", "bes"),
    -4: ("aes", "f"),
    -3: ("ees", "c"),
    -2: ("bes", "g"),
    -1: ("f", "d"),
    0: ("c", "a"),
    1: ("g", "e"),
    2: ("d", "b"),
    3: ("a", "fis"),
    4: ("e", "cis"),
    5: ("b", "gis"),
    6: ("fis", "dis"),
    7: ("cis", "ais"),
}

_FIFTHS_TO_KEY_NAME = {
    -7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F",
    0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
}

_PC_SHARP_LY = ["c", "cis", "d", "dis", "e", "f", "fis", "g", "gis", "a", "ais", "b"]
_PC_FLAT_LY = ["c", "des", "d", "ees", "e", "f", "ges", "g", "aes", "a", "bes", "b"]

_SEMITONE_TO_JIANPU = {
    0: "1", 1: "#1", 2: "2", 3: "#2", 4: "3", 5: "4",
    6: "#4", 7: "5", 8: "#5", 9: "6", 10: "b7", 11: "7",
}

# Clean LilyPond drum names: use `hh` (plain X hi-hat, NO redundant `+` on every note!)
_GM_DRUM_TO_LY = {
    36: "bd",
    38: "sn",
    42: "hh",
    46: "hho",
    45: "tomm",
    49: "cymc",
}

_STEP_TO_LY_DUR: list[tuple[int, str]] = [
    (16, "1"),
    (12, "2."),
    (8, "2"),
    (6, "4."),
    (4, "4"),
    (3, "8."),
    (2, "8"),
    (1, "16"),
]


@dataclass
class _BarSlot:
    start_step: int
    end_step: int
    pitches: list[int]  # empty => rest
    lyric: str | None = None
    tied_from_prev: bool = False
    tied_to_next: bool = False


def _midi_to_ly_pitch(midi_pitch: int, use_flats: bool) -> str:
    pc = midi_pitch % 12
    octave = (midi_pitch // 12) - 1  # MIDI 60 = C4 => c'
    name = (_PC_FLAT_LY if use_flats else _PC_SHARP_LY)[pc]
    rel_oct = octave - 3
    if rel_oct > 0:
        return name + ("'" * rel_oct)
    if rel_oct < 0:
        return name + ("," * (-rel_oct))
    return name


def _chord_symbol_to_ly(symbol: str) -> str:
    m = re.match(r"^([A-Ga-g])([#b]?)(m?)(7?)", symbol.strip())
    if not m:
        return "r"
    letter = m.group(1).lower()
    acc = m.group(2)
    minor = m.group(3)
    seventh = m.group(4)
    acc_ly = "is" if acc == "#" else ("es" if acc == "b" else "")
    qual = ""
    if minor and seventh:
        qual = ":m7"
    elif minor:
        qual = ":m"
    elif seventh:
        qual = ":7"
    return f"{letter}{acc_ly}1{qual}"


def _escape_ly_string(text: str) -> str:
    return re.sub(r'[\\"{}%$#]', "", text).strip()


def _format_ly_lyric_token(text: str | None) -> str:
    if not text:
        return "_"
    cleaned = re.sub(r'[\\"{}%$#]', "", text).strip()
    if not cleaned:
        return "_"
    return f'"{cleaned}"'


def _decompose_steps(steps: int) -> list[str]:
    rem = max(1, steps)
    durs: list[str] = []
    for unit, token in _STEP_TO_LY_DUR:
        while rem >= unit:
            durs.append(token)
            rem -= unit
    return durs


def _full_bar_rest_token(steps_per_bar: int, *, spacer: bool = False) -> str:
    """Return centered whole-measure rest (`R1`, `R2.`, ...) or invisible spacer (`s1`)."""
    prefix = "s" if spacer else "R"
    exact = {16: "1", 12: "2.", 8: "2", 6: "4.", 4: "4"}
    if steps_per_bar in exact:
        return f"{prefix}{exact[steps_per_bar]}"
    return f"{prefix}16*{steps_per_bar}"


def _decompose_rest_by_meter(
    start_step: int,
    end_step: int,
    steps_per_bar: int,
    *,
    spacer: bool = False,
) -> list[str]:
    """Emit beat-aligned rests obeying 4/4 mid-bar grouping (never crossing beat 2/3 midpoint)."""
    if start_step == 0 and end_step == steps_per_bar:
        return [_full_bar_rest_token(steps_per_bar, spacer=spacer)]

    prefix = "s" if spacer else "r"
    tokens: list[str] = []
    cur = start_step
    mid_bar = steps_per_bar // 2 if steps_per_bar == 16 else -1

    while cur < end_step:
        rem = end_step - cur
        # Half-bar rest (2 beats) allowed only on bar start (0) or midpoint (8) in 4/4
        if cur in (0, 8) and rem >= 8 and steps_per_bar == 16:
            tokens.append(f"{prefix}2")
            cur += 8
            continue
        # Quarter rest (1 beat) allowed only on exact beat starts (0, 4, 8, 12)
        if cur % 4 == 0 and rem >= 4:
            tokens.append(f"{prefix}4")
            cur += 4
            continue
        # Eighth rest allowed on eighth-note boundaries without crossing beat boundary
        if cur % 2 == 0 and rem >= 2:
            # Never cross mid-bar or beat boundary irregularly
            next_beat = ((cur // 4) + 1) * 4
            limit = min(end_step, next_beat)
            if mid_bar > 0 and cur < mid_bar < limit:
                limit = mid_bar
            if limit - cur >= 2:
                tokens.append(f"{prefix}8")
                cur += 2
                continue
        # Otherwise complete up to next eighth/beat boundary with a 16th rest
        tokens.append(f"{prefix}16")
        cur += 1

    return tokens


def _decompose_note_by_meter(
    start_step: int,
    end_step: int,
    steps_per_bar: int,
) -> list[str]:
    """Split note durations cleanly at 4/4 mid-bar (step 8) so beat 3 is always visually legible."""
    span = end_step - start_step
    if steps_per_bar == 16 and start_step < 8 < end_step:
        # Whole note [0..16] and dotted half [0..12] are standard without mid-bar tie
        if start_step == 0 and end_step in (12, 16):
            return _decompose_steps(span)
        # Split cleanly at the 4/4 center line (beat 3) with a tie
        return _decompose_steps(8 - start_step) + _decompose_steps(end_step - 8)
    # Also avoid ugly syncopated dotted-quarter starting on off-beat 16th (e.g. step 1..7)
    if start_step % 2 == 1 and span >= 3:
        next_beat = ((start_step // 4) + 1) * 4
        if start_step < next_beat < end_step:
            return _decompose_steps(next_beat - start_step) + _decompose_note_by_meter(
                next_beat, end_step, steps_per_bar
            )
    return _decompose_steps(span)


def _build_bar_slots_for_track(
    notes: list[NoteEntry],
    *,
    bpm: float,
    steps_per_bar: int,
    total_bars: int,
    monophonic: bool,
) -> list[list[_BarSlot]]:
    """Quantize track notes into bar-exact, non-overlapping step slots across 1..total_bars."""
    beat_sec = 60.0 / max(20.0, bpm)
    step_sec = beat_sec / 4.0

    by_start: dict[int, list[tuple[int, int, str | None]]] = {}
    for n in notes:
        s_step = max(0, round(n.start_sec / step_sec))
        dur_steps = max(1, round(n.duration_sec / step_sec))
        e_step = s_step + dur_steps
        by_start.setdefault(s_step, []).append((e_step, n.pitch_midi, n.lyric))

    starts = sorted(by_start.keys())
    events: list[tuple[int, int, list[int], str | None]] = []
    for idx, s_step in enumerate(starts):
        group = by_start[s_step]
        next_start = starts[idx + 1] if idx + 1 < len(starts) else s_step + 16
        if monophonic:
            chosen = sorted(group, key=lambda x: (bool(x[2]), x[1]), reverse=True)[0]
            e_step = max(s_step + 1, min(chosen[0], next_start))
            events.append((s_step, e_step, [chosen[1]], chosen[2]))
        else:
            pitches = sorted({g[1] for g in group})
            lyric = next((g[2] for g in group if g[2]), None)
            max_end = max(g[0] for g in group)
            e_step = max(s_step + 1, min(max_end, next_start))
            events.append((s_step, e_step, pitches, lyric))

    per_bar: list[list[_BarSlot]] = [[] for _ in range(total_bars)]
    for s_step, e_step, pitches, lyric in events:
        cur = s_step
        first_piece = True
        while cur < e_step:
            bar_idx = cur // steps_per_bar
            if bar_idx >= total_bars:
                break
            bar_end = (bar_idx + 1) * steps_per_bar
            seg_end = min(e_step, bar_end)
            per_bar[bar_idx].append(
                _BarSlot(
                    start_step=cur - bar_idx * steps_per_bar,
                    end_step=seg_end - bar_idx * steps_per_bar,
                    pitches=pitches,
                    lyric=lyric if first_piece else None,
                    tied_from_prev=not first_piece,
                    tied_to_next=seg_end < e_step and (bar_idx + 1) < total_bars,
                )
            )
            cur = seg_end
            first_piece = False

    filled_bars: list[list[_BarSlot]] = []
    for bar_slots in per_bar:
        bar_slots.sort(key=lambda x: x.start_step)
        filled: list[_BarSlot] = []
        cursor = 0
        for sl in bar_slots:
            if sl.start_step > cursor:
                filled.append(_BarSlot(start_step=cursor, end_step=sl.start_step, pitches=[]))
            actual_start = max(cursor, sl.start_step)
            if sl.end_step > actual_start:
                sl.start_step = actual_start
                filled.append(sl)
                cursor = sl.end_step
        if cursor < steps_per_bar:
            filled.append(_BarSlot(start_step=cursor, end_step=steps_per_bar, pitches=[]))
        filled_bars.append(filled)

    return filled_bars


def _detect_rehearsal_marks(ni: NoteIndex, total_bars: int) -> dict[int, str]:
    """Infer clean musical section rehearsal marks (Intro, Verse, Chorus, Bridge/A/B) by bar."""
    marks: dict[int, str] = {}
    vocal_notes = sorted(
        [n for n in ni.notes if n.track_id == "vocals"],
        key=lambda n: (n.measure, n.beat),
    )
    if not vocal_notes:
        marks[1] = "A"
        for m in range(17, total_bars + 1, 16):
            idx = (m - 1) // 16
            if idx < 26:
                marks[m] = chr(ord("A") + idx)
        return marks

    first_vocal_bar = vocal_notes[0].measure
    if first_vocal_bar >= 3:
        marks[1] = "Intro"
        marks[first_vocal_bar] = "Verse 1"
    else:
        marks[1] = "Verse 1"

    # Build per-bar lyric strings to detect repeated chorus hooks
    bar_text: dict[int, str] = {}
    for n in vocal_notes:
        if n.lyric:
            bar_text[n.measure] = bar_text.get(n.measure, "") + n.lyric

    seen_hooks: dict[str, int] = {}
    last_mark_bar = first_vocal_bar
    chorus_count = 0
    verse_count = 1
    section_letter_idx = 0

    for m in range(first_vocal_bar + 4, total_bars + 1):
        if m - last_mark_bar < 8:
            continue
        snippet = (bar_text.get(m, "") + bar_text.get(m + 1, ""))[:6]
        # Repeated lyric hook of >= 4 chars -> Chorus!
        if len(snippet) >= 4:
            if snippet in seen_hooks and m - seen_hooks[snippet] >= 8:
                chorus_count += 1
                marks[m] = f"Chorus {chorus_count}" if chorus_count > 1 else "Chorus"
                # Also retroactively mark first occurrence as Chorus if far from Verse 1
                first_occ = seen_hooks[snippet]
                if first_occ >= first_vocal_bar + 12 and first_occ not in marks:
                    marks[first_occ] = "Chorus"
                last_mark_bar = m
                continue
            seen_hooks.setdefault(snippet, m)

        # Instrumental break >= 2 empty bars followed by vocal re-entry
        prev_empty = not bar_text.get(m - 1) and not bar_text.get(m - 2)
        if prev_empty and bar_text.get(m):
            verse_count += 1
            marks[m] = f"Verse {verse_count}"
            last_mark_bar = m
            continue

        # Otherwise place clean rehearsal letter every 16 bars
        if m - last_mark_bar >= 16 and bar_text.get(m):
            marks[m] = chr(ord("A") + (section_letter_idx % 26))
            section_letter_idx += 1
            last_mark_bar = m

    return marks


def _emit_voice_bars(
    bars: list[list[_BarSlot]],
    *,
    steps_per_bar: int,
    use_flats: bool,
    is_drum: bool = False,
    spacer_rests: bool = False,
    collect_lyrics: bool = False,
    rehearsal_marks: dict[int, str] | None = None,
    initial_dynamic: str | None = None,
) -> tuple[str, list[str]]:
    """Emit barcheck-safe LilyPond note stream with beat-grouped rests, melisma slurs, marks, and dynamics."""
    bar_strs: list[str] = []
    lyrics_out: list[str] = []
    dynamic_emitted = initial_dynamic is None

    for bar_idx, slots in enumerate(bars):
        bar_num = bar_idx + 1
        tokens: list[str] = []

        if rehearsal_marks and bar_num in rehearsal_marks:
            safe_mark = _escape_ly_string(rehearsal_marks[bar_num])
            tokens.append(f'\\mark \\markup {{ \\box \\bold "{safe_mark}" }}')

        # Pre-compute within-bar melisma slurs for vocal lyrics:
        # When a lyric note is immediately followed by 1..2 untexted notes (no rest in between),
        # group them with a LilyPond slur `(` ... `)` and attach lyric extender `__`!
        slur_start: set[int] = set()
        slur_end: set[int] = set()
        slur_cont: set[int] = set()
        if collect_lyrics:
            idx = 0
            while idx < len(slots):
                sl = slots[idx]
                if sl.pitches and not sl.tied_from_prev and sl.lyric:
                    end_i = idx
                    while (
                        end_i + 1 < len(slots)
                        and (end_i - idx) < 2
                        and slots[end_i + 1].pitches
                        and not slots[end_i + 1].tied_from_prev
                        and not slots[end_i + 1].lyric
                        and not slots[end_i].tied_to_next
                    ):
                        end_i += 1
                    if end_i > idx:
                        slur_start.add(idx)
                        slur_end.add(end_i)
                        for c_i in range(idx + 1, end_i + 1):
                            slur_cont.add(c_i)
                        idx = end_i + 1
                        continue
                idx += 1

        for slot_i, sl in enumerate(slots):
            if not sl.pitches:
                tokens.extend(
                    _decompose_rest_by_meter(
                        sl.start_step, sl.end_step, steps_per_bar, spacer=spacer_rests
                    )
                )
                continue

            durs = _decompose_note_by_meter(sl.start_step, sl.end_step, steps_per_bar)
            if is_drum:
                drum_names = [_GM_DRUM_TO_LY.get(p, "sn") for p in sl.pitches]
                head = drum_names[0] if len(drum_names) == 1 else f"<{' '.join(drum_names)}>"
            else:
                ly_pitches = [_midi_to_ly_pitch(p, use_flats) for p in sl.pitches]
                head = ly_pitches[0] if len(ly_pitches) == 1 else f"<{' '.join(ly_pitches)}>"

            for piece_i, d in enumerate(durs):
                needs_tie = (piece_i < len(durs) - 1) or sl.tied_to_next
                tie_mark = "~" if needs_tie and not is_drum else ""
                dyn_mark = ""
                if not dynamic_emitted and initial_dynamic:
                    dyn_mark = f"\\{initial_dynamic}"
                    dynamic_emitted = True
                open_slur = "(" if (piece_i == 0 and slot_i in slur_start) else ""
                close_slur = ")" if (piece_i == len(durs) - 1 and slot_i in slur_end) else ""
                tokens.append(f"{head}{d}{dyn_mark}{open_slur}{close_slur}{tie_mark}")

            # LilyPond \lyricsto skips tied continuations AND slurred melisma continuations automatically
            if collect_lyrics and not sl.tied_from_prev and slot_i not in slur_cont:
                tok = _format_ly_lyric_token(sl.lyric)
                if slot_i in slur_start and tok != "_":
                    lyrics_out.append(f"{tok} __")
                else:
                    lyrics_out.append(tok)

        bar_strs.append("  " + " ".join(tokens) + " |")

    return "\n".join(bar_strs), lyrics_out


def _emit_chords_stream(
    chords: list[ChordEntry],
    *,
    total_bars: int,
    steps_per_bar: int,
) -> str:
    by_bar: dict[int, str] = {}
    for ch in chords:
        if 1 <= ch.measure <= total_bars and ch.measure not in by_bar:
            by_bar[ch.measure] = ch.symbol

    durs = _decompose_steps(steps_per_bar)
    bar_dur = durs[0] if len(durs) == 1 else "1"
    tokens: list[str] = []
    for m in range(1, total_bars + 1):
        sym = by_bar.get(m)
        if sym:
            tok = _chord_symbol_to_ly(sym)
            tok = re.sub(r"1(?=:|$)", bar_dur, tok, count=1)
            tokens.append(tok)
        else:
            tokens.append(f"s{bar_dur}")
    lines = ["  " + " ".join(tokens[i : i + 4]) for i in range(0, len(tokens), 4)]
    return "\n".join(lines)


def _select_melody_track(ni: NoteIndex) -> str | None:
    preferred = [t for t in ni.tracks if not t.is_drum and t.note_count > 0]
    chosen = next(
        (t for t in preferred if t.track_id == "vocals"),
        next((t for t in preferred if t.track_id == "piano"), preferred[0] if preferred else None),
    )
    return chosen.track_id if chosen else None


def _compute_total_bars(ni: NoteIndex) -> tuple[int, int, int]:
    num_s, den_s = ni.time_signature.split("/")
    beats_per_bar = max(1, round(int(num_s) * (4.0 / int(den_s))))
    steps_per_bar = beats_per_bar * 4
    beat_sec = 60.0 / max(20.0, ni.bpm)
    max_note_end = max((n.start_sec + n.duration_sec for n in ni.notes), default=ni.duration_sec)
    total_beats = max(beats_per_bar, max_note_end / beat_sec)
    total_bars = min(180, max(1, int((total_beats + beats_per_bar - 0.01) // beats_per_bar)))
    return beats_per_bar, steps_per_bar, total_bars


def _ly_paper_header(title: str, subtitle: str, *, staff_size: int = 19) -> str:
    safe_title = _escape_ly_string(title) or "Musica Score"
    safe_sub = _escape_ly_string(subtitle)
    return f"""\\version "2.24.0"
#(set-global-staff-size {staff_size})

\\paper {{
  #(set-paper-size "a4")
  top-margin = 14\\mm
  bottom-margin = 14\\mm
  left-margin = 15\\mm
  right-margin = 15\\mm
  ragged-last = ##f
  system-system-spacing.basic-distance = #15
  system-system-spacing.padding = #3.5
  score-system-spacing.basic-distance = #15
  #(define fonts
    (set-global-fonts
      #:roman "Noto Serif CJK SC, Noto Sans CJK SC, serif"
      #:sans "Noto Sans CJK SC, sans-serif"
      #:factor (/ staff-height pt 20)))
}}

\\header {{
  title = "{safe_title}"
  subtitle = "{safe_sub}"
  tagline = ##f
}}
"""


def build_leadsheet_lilypond(ni: NoteIndex, *, title: str = "Musica Lead Sheet") -> str:
    """Build publication-grade Lead Sheet .ly (chords + rehearsal marks + vocal melody + melisma lyrics)."""
    _, steps_per_bar, total_bars = _compute_total_bars(ni)
    use_flats = ni.key_fifths < 0
    key_maj, key_min = _FIFTHS_TO_LY_KEY.get(ni.key_fifths, ("c", "a"))
    ly_key = key_min if ni.key_mode == "minor" else key_maj
    ly_mode = "\\minor" if ni.key_mode == "minor" else "\\major"
    key_label = _FIFTHS_TO_KEY_NAME.get(ni.key_fifths, "C")
    profile_label = "出版级简洁谱" if ni.engraving_profile == "clean" else "精细还原谱"

    melody_tid = _select_melody_track(ni)
    melody_notes = [n for n in ni.notes if n.track_id == melody_tid] if melody_tid else []
    avg_pitch = sum(n.pitch_midi for n in melody_notes) / len(melody_notes) if melody_notes else 64.0
    clef_cmd = '\\clef "treble_8"' if avg_pitch < 64.0 else "\\clef treble"

    bars = _build_bar_slots_for_track(
        melody_notes,
        bpm=ni.bpm,
        steps_per_bar=steps_per_bar,
        total_bars=total_bars,
        monophonic=True,
    )
    marks = _detect_rehearsal_marks(ni, total_bars)
    voice_body, lyric_tokens = _emit_voice_bars(
        bars,
        steps_per_bar=steps_per_bar,
        use_flats=use_flats,
        collect_lyrics=True,
        rehearsal_marks=marks,
        initial_dynamic="mf",
    )
    has_lyrics = any(tok != "_" for tok in lyric_tokens)

    chords_block = ""
    if ni.chords:
        chords_body = _emit_chords_stream(
            ni.chords, total_bars=total_bars, steps_per_bar=steps_per_bar
        )
        chords_block = f"""    \\new ChordNames \\with {{
      \\override VerticalAxisGroup.nonstaff-relatedstaff-spacing.padding = #2.2
    }} {{
      \\set chordChanges = ##t
      \\chordmode {{
{chords_body}
      }}
    }}
"""

    lyrics_block = ""
    if has_lyrics:
        lyric_lines = [
            "      " + " ".join(lyric_tokens[i : i + 16])
            for i in range(0, len(lyric_tokens), 16)
        ]
        lyrics_block = (
            '    \\new Lyrics \\lyricsto "melody" {\n'
            "      \\override LyricText.font-size = #0\n"
            + "\n".join(lyric_lines)
            + "\n    }\n"
        )

    subtitle = f"Lead Sheet · 1={key_label} ({ni.key_mode}) · {round(ni.bpm)} BPM · {profile_label}"
    header = _ly_paper_header(title, subtitle, staff_size=19)

    return f"""{header}
\\score {{
  <<
{chords_block}    \\new Staff \\with {{
      instrumentName = "Vocal"
      shortInstrumentName = "Vo."
    }} {{
      \\new Voice = "melody" {{
        {clef_cmd}
        \\key {ly_key} {ly_mode}
        \\time {ni.time_signature}
        \\tempo 4 = {max(30, min(240, round(ni.bpm)))}
        \\autoBeamOn
{voice_body}
        \\bar "|."
      }}
    }}
{lyrics_block}  >>
  \\layout {{
    indent = 10\\mm
    short-indent = 6\\mm
    \\context {{
      \\Score
      \\override BarNumber.font-size = #-2
      \\override RehearsalMark.padding = #2.4
    }}
  }}
}}
"""


def build_full_score_lilypond(ni: NoteIndex, *, title: str = "Musica Full Score") -> str:
    """Build rehearsal-ready Full Band Score: Vocals+Chords+Lyrics + StaffGroup(PianoStaff, Bass_8, 2-voice Drums)."""
    _, steps_per_bar, total_bars = _compute_total_bars(ni)
    use_flats = ni.key_fifths < 0
    key_maj, key_min = _FIFTHS_TO_LY_KEY.get(ni.key_fifths, ("c", "a"))
    ly_key = key_min if ni.key_mode == "minor" else key_maj
    ly_mode = "\\minor" if ni.key_mode == "minor" else "\\major"
    key_label = _FIFTHS_TO_KEY_NAME.get(ni.key_fifths, "C")
    profile_label = "出版级简洁谱" if ni.engraving_profile == "clean" else "精细还原谱"

    by_track: dict[str, list[NoteEntry]] = {}
    for n in ni.notes:
        by_track.setdefault(n.track_id, []).append(n)

    marks = _detect_rehearsal_marks(ni, total_bars)
    top_blocks: list[str] = []
    band_blocks: list[str] = []

    if ni.chords:
        chords_body = _emit_chords_stream(
            ni.chords, total_bars=total_bars, steps_per_bar=steps_per_bar
        )
        top_blocks.append(
            f"""    \\new ChordNames \\with {{
      \\override VerticalAxisGroup.nonstaff-relatedstaff-spacing.padding = #2.2
    }} {{
      \\set chordChanges = ##t
      \\chordmode {{
{chords_body}
      }}
    }}"""
        )

    order_rank = {"vocals": 0, "piano": 1, "guitar": 2, "other": 3, "bass": 4, "drums": 5}
    ordered_tracks = sorted(
        [t for t in ni.tracks if by_track.get(t.track_id)],
        key=lambda t: (order_rank.get(t.track_id.lower(), 10), t.track_id),
    )

    emitted_marks = False
    for t in ordered_tracks:
        t_notes = by_track[t.track_id]
        tid_l = t.track_id.lower()
        is_vocal = tid_l == "vocals"
        is_piano = tid_l == "piano"
        is_bass = tid_l == "bass"
        is_drum = t.is_drum or tid_l == "drums"
        safe_name = _escape_ly_string(t.name) or t.track_id.capitalize()
        tempo_line = (
            f"        \\tempo 4 = {max(30, min(240, round(ni.bpm)))}\n" if not emitted_marks else ""
        )
        staff_marks = marks if not emitted_marks else None
        emitted_marks = True

        if is_vocal:
            bars = _build_bar_slots_for_track(
                t_notes,
                bpm=ni.bpm,
                steps_per_bar=steps_per_bar,
                total_bars=total_bars,
                monophonic=True,
            )
            voice_body, lyric_tokens = _emit_voice_bars(
                bars,
                steps_per_bar=steps_per_bar,
                use_flats=use_flats,
                collect_lyrics=True,
                rehearsal_marks=staff_marks,
                initial_dynamic="mf",
            )
            avg_pitch = sum(n.pitch_midi for n in t_notes) / len(t_notes)
            clef_cmd = '\\clef "treble_8"' if avg_pitch < 64.0 else "\\clef treble"
            top_blocks.append(
                f"""    \\new Staff \\with {{
      instrumentName = "Vocals"
      shortInstrumentName = "Vo."
    }} {{
      \\new Voice = "melody" {{
        {clef_cmd}
        \\key {ly_key} {ly_mode}
        \\time {ni.time_signature}
{tempo_line}{voice_body}
        \\bar "|."
      }}
    }}"""
            )
            if any(tok != "_" for tok in lyric_tokens):
                lyric_lines = [
                    "      " + " ".join(lyric_tokens[i : i + 16])
                    for i in range(0, len(lyric_tokens), 16)
                ]
                top_blocks.append(
                    '    \\new Lyrics \\lyricsto "melody" {\n' + "\n".join(lyric_lines) + "\n    }"
                )
            continue

        if is_piano:
            rh_notes = [n for n in t_notes if n.pitch_midi >= 60]
            lh_notes = [n for n in t_notes if n.pitch_midi < 60]
            rh_bars = _build_bar_slots_for_track(
                rh_notes, bpm=ni.bpm, steps_per_bar=steps_per_bar, total_bars=total_bars, monophonic=False
            )
            lh_bars = _build_bar_slots_for_track(
                lh_notes, bpm=ni.bpm, steps_per_bar=steps_per_bar, total_bars=total_bars, monophonic=False
            )
            rh_body, _ = _emit_voice_bars(
                rh_bars,
                steps_per_bar=steps_per_bar,
                use_flats=use_flats,
                rehearsal_marks=staff_marks,
                initial_dynamic="mp",
            )
            lh_body, _ = _emit_voice_bars(
                lh_bars, steps_per_bar=steps_per_bar, use_flats=use_flats
            )
            band_blocks.append(
                f"""      \\new PianoStaff \\with {{
        instrumentName = "Piano"
        shortInstrumentName = "Pno."
      }} <<
        \\new Staff = "rh" {{
          \\clef treble
          \\key {ly_key} {ly_mode}
          \\time {ni.time_signature}
{tempo_line}{rh_body}
          \\bar "|."
        }}
        \\new Staff = "lh" {{
          \\clef bass
          \\key {ly_key} {ly_mode}
          \\time {ni.time_signature}
{lh_body}
          \\bar "|."
        }}
      >>"""
            )
            continue

        if is_drum:
            hand_notes = [n for n in t_notes if n.pitch_midi != 36]
            kick_notes = [n for n in t_notes if n.pitch_midi == 36]
            hand_bars = _build_bar_slots_for_track(
                hand_notes, bpm=ni.bpm, steps_per_bar=steps_per_bar, total_bars=total_bars, monophonic=False
            )
            kick_bars = _build_bar_slots_for_track(
                kick_notes, bpm=ni.bpm, steps_per_bar=steps_per_bar, total_bars=total_bars, monophonic=True
            )
            hand_body, _ = _emit_voice_bars(
                hand_bars,
                steps_per_bar=steps_per_bar,
                use_flats=use_flats,
                is_drum=True,
                rehearsal_marks=staff_marks,
                initial_dynamic="mp",
            )
            kick_body, _ = _emit_voice_bars(
                kick_bars,
                steps_per_bar=steps_per_bar,
                use_flats=use_flats,
                is_drum=True,
                spacer_rests=True,
            )
            band_blocks.append(
                f"""      \\new DrumStaff \\with {{
        instrumentName = "Drums"
        shortInstrumentName = "Dr."
      }} <<
        \\new DrumVoice {{
          \\voiceOne
          \\drummode {{
            \\time {ni.time_signature}
{tempo_line}{hand_body}
            \\bar "|."
          }}
        }}
        \\new DrumVoice {{
          \\voiceTwo
          \\drummode {{
            \\time {ni.time_signature}
{kick_body}
          }}
        }}
      >>"""
            )
            continue

        # Electric Bass (`\clef "bass_8"`) or Guitar / Other
        bars = _build_bar_slots_for_track(
            t_notes,
            bpm=ni.bpm,
            steps_per_bar=steps_per_bar,
            total_bars=total_bars,
            monophonic=is_bass,
        )
        voice_body, _ = _emit_voice_bars(
            bars,
            steps_per_bar=steps_per_bar,
            use_flats=use_flats,
            rehearsal_marks=staff_marks,
            initial_dynamic="mp",
        )
        clef_cmd = '\\clef "bass_8"' if is_bass else "\\clef treble"
        short_lbl = "Bs." if is_bass else f"{safe_name[:3]}."
        band_blocks.append(
            f"""      \\new Staff \\with {{
        instrumentName = "{safe_name}"
        shortInstrumentName = "{short_lbl}"
      }} {{
        \\new Voice {{
          {clef_cmd}
          \\key {ly_key} {ly_mode}
          \\time {ni.time_signature}
{tempo_line}{voice_body}
          \\bar "|."
        }}
      }}"""
        )

    score_sections: list[str] = list(top_blocks)
    if band_blocks:
        score_sections.append("    \\new StaffGroup <<\n" + "\n".join(band_blocks) + "\n    >>")

    subtitle = f"Full Score · 1={key_label} ({ni.key_mode}) · {round(ni.bpm)} BPM · {profile_label}"
    header = _ly_paper_header(title, subtitle, staff_size=16)
    joined_staves = "\n".join(score_sections) if score_sections else "    \\new Staff { R1 }"

    return f"""{header}
\\score {{
  <<
{joined_staves}
  >>
  \\layout {{
    indent = 14\\mm
    short-indent = 8\\mm
    \\context {{
      \\Score
      \\override BarNumber.font-size = #-2
      \\override RehearsalMark.padding = #2.2
    }}
  }}
}}
"""


def _sanitize_jianpu_lyric(text: str | None) -> str:
    if not text:
        return '""'
    cleaned = re.sub(r'[\\{}%#$"^~`<>|]', "", text).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    if not cleaned:
        return '""'
    if re.search(r"['’\-.,!?;:0-9]", cleaned):
        return f'"{cleaned}"'
    return cleaned


def _steps_to_jianpu_tokens(pitch_str: str, steps: int, is_rest: bool) -> list[str]:
    out: list[str] = []
    rem = max(1, steps)
    while rem > 0:
        if rem >= 16:
            out.append(f"{pitch_str} - - -" if not is_rest else "0 0 0 0")
            rem -= 16
        elif rem >= 12:
            out.append(f"{pitch_str} - -" if not is_rest else "0 0 0")
            rem -= 12
        elif rem >= 8:
            out.append(f"{pitch_str} -" if not is_rest else "0 0")
            rem -= 8
        elif rem >= 6:
            out.append(f"{pitch_str}." if not is_rest else "0 q0")
            rem -= 6
        elif rem >= 4:
            out.append(pitch_str)
            rem -= 4
        elif rem >= 3:
            out.append(f"q{pitch_str}." if not is_rest else "q0 s0")
            rem -= 3
        elif rem >= 2:
            out.append(f"q{pitch_str}")
            rem -= 2
        else:
            out.append(f"s{pitch_str}")
            rem -= 1
    return out


def build_jianpu_source(ni: NoteIndex, *, title: str = "Musica Jianpu") -> str:
    """Build rhythmic, measure-exact jianpu-ly notation with lyrics and tempo."""
    beats_per_bar, steps_per_bar, total_bars = _compute_total_bars(ni)
    key_name = _FIFTHS_TO_KEY_NAME.get(ni.key_fifths, "C")
    key_tonic_pc = (ni.key_fifths * 7) % 12
    safe_title = _escape_ly_string(title) or "Musica Score"

    lines = [
        f"title={safe_title} ({round(ni.bpm)} BPM)",
        f"1={key_name}",
        ni.time_signature,
        f"4={max(30, min(240, round(ni.bpm)))}",
    ]

    melody_tid = _select_melody_track(ni)
    melody_notes = [n for n in ni.notes if n.track_id == melody_tid] if melody_tid else []
    if not melody_notes:
        lines.append(" ".join(["0"] * beats_per_bar))
        return "\n".join(lines) + "\n"

    bars = _build_bar_slots_for_track(
        melody_notes,
        bpm=ni.bpm,
        steps_per_bar=steps_per_bar,
        total_bars=total_bars,
        monophonic=True,
    )

    bar_lines: list[str] = []
    lyric_tokens: list[str] = []
    has_any_lyric = False

    for slots in bars:
        bar_toks: list[str] = []
        for sl in slots:
            span = sl.end_step - sl.start_step
            if not sl.pitches:
                bar_toks.extend(_steps_to_jianpu_tokens("0", span, is_rest=True))
                continue

            midi_p = sl.pitches[0]
            rel = midi_p - (60 + key_tonic_pc)
            octave_shift = rel // 12
            degree = _SEMITONE_TO_JIANPU[rel % 12]
            oct_mark = "'" * max(0, min(2, octave_shift)) + "," * max(0, min(2, -octave_shift))
            p_str = f"{degree}{oct_mark}"
            pieces = _steps_to_jianpu_tokens(p_str, span, is_rest=False)
            for pi, piece in enumerate(pieces):
                bar_toks.append(piece)
                if pi == 0 and not sl.tied_from_prev:
                    ltok = _sanitize_jianpu_lyric(sl.lyric)
                    if ltok != '""':
                        has_any_lyric = True
                    lyric_tokens.append(ltok)
                else:
                    lyric_tokens.append('""')
        bar_lines.append(" ".join(bar_toks))

    for i in range(0, len(bar_lines), 4):
        lines.append(" | ".join(bar_lines[i : i + 4]))
    if has_any_lyric and lyric_tokens:
        lines.append("L: " + " ".join(lyric_tokens))
    return "\n".join(lines) + "\n"


def _sorted_svg_pages(out_dir: Path, stem: str) -> list[Path]:
    single = out_dir / f"{stem}.svg"
    if single.exists():
        return [single]
    numbered = list(out_dir.glob(f"{stem}-*.svg"))

    def _page_num(p: Path) -> int:
        m = re.search(r"-(\d+)\.svg$", p.name)
        return int(m.group(1)) if m else 0

    return sorted(numbered, key=_page_num)


def compile_lilypond_sync(
    ly_path: Path,
    out_prefix: Path,
    *,
    fmt: Literal["svg", "pdf"],
    timeout_sec: int = 90,
) -> tuple[list[Path], str | None]:
    lp_bin = shutil.which("lilypond")
    if not lp_bin:
        return [], "LilyPond not installed"

    if fmt == "svg":
        for stale in out_prefix.parent.glob(f"{out_prefix.name}*.svg"):
            stale.unlink(missing_ok=True)
        cmd = [lp_bin, "-dbackend=svg", "-dno-point-and-click", "-o", str(out_prefix), str(ly_path)]
    else:
        (out_prefix.with_suffix(".pdf")).unlink(missing_ok=True)
        cmd = [lp_bin, "--pdf", "-dno-point-and-click", "-o", str(out_prefix), str(ly_path)]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if proc.returncode != 0:
        return [], proc.stderr[-400:]

    if fmt == "svg":
        pages = _sorted_svg_pages(out_prefix.parent, out_prefix.name)
        return pages, None if pages else "LilyPond SVG produced no output"
    pdf = out_prefix.with_suffix(".pdf")
    return ([pdf], None) if pdf.exists() else ([], "LilyPond PDF produced no output")


def compile_jianpu_to_ly_sync(jianpu_txt: Path, out_ly: Path, timeout_sec: int = 45) -> tuple[bool, str | None]:
    jly_bin = shutil.which("jianpu-ly") or shutil.which("jianpu-ly.py")
    if not jly_bin:
        return False, "jianpu-ly not installed"
    proc = subprocess.run(
        [sys.executable, jly_bin, str(jianpu_txt)],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return False, proc.stderr[-300:] or "jianpu-ly empty output"
    ly_text = proc.stdout
    font_snippet = (
        '\n\\paper {\n'
        '  #(define fonts\n'
        '    (set-global-fonts\n'
        '      #:roman "Noto Serif CJK SC, Noto Sans CJK SC, serif"\n'
        '      #:sans "Noto Sans CJK SC, sans-serif"\n'
        '      #:factor (/ staff-height pt 20)))\n'
        '}\n'
    )
    out_ly.write_text(ly_text + font_snippet, encoding="utf-8")
    return True, None
