"""Stage 4 Adapter: Musical engraving cleanup, chord detection, hybrid lyrics, LilyPond SVG preview, and ScorePatch writeback."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
from pathlib import Path
from typing import Any, Literal, cast

import music21
import pretty_midi
from PIL import Image, ImageDraw

from musica.adapters.base import AdapterResult, BaseAdapter, PipelineError, StageContext
from musica.config import Settings
from musica.domain.engraver import (
    clean_track_for_engraving,
    detect_chords_from_audio_or_notes,
    normalize_ballad_bpm,
)
from musica.domain.enums import EngravingProfile, ErrorCode, IsolationMode
from musica.domain.lilypond_engraver import (
    build_full_score_lilypond,
    build_jianpu_source,
    build_leadsheet_lilypond,
    compile_jianpu_to_ly_sync,
    compile_lilypond_sync,
)
from musica.domain.lyrics import (
    ASRTranscript,
    LyricToken,
    align_lyrics_to_notes,
    build_lrc_fallback_tokens,
    build_lyrics_summary,
    format_lyric_preview,
    parse_reference_lyrics,
    reconcile_asr_with_reference,
)
from musica.domain.models import (
    AdapterHealth,
    BeatGrid,
    LyricsAlignmentSummary,
    PhraseSlice,
    ReviewPackage,
    ScoreRenderArtifacts,
)
from musica.domain.patch import (
    AddNoteOp,
    ChordEntry,
    DeleteNoteOp,
    NoteEntry,
    NoteIndex,
    ScorePatch,
    SetKeySignatureOp,
    SetTempoOp,
    SetTimeSignatureOp,
    TrackIndexInfo,
    UpdateNoteOp,
)

_DEFAULT_PROGRAMS: dict[str, tuple[int, bool]] = {
    "piano": (0, False),
    "vocals": (4, False),  # Electric Piano 1 (clean melodic lead; avoids muddy GM 52 Choir Aahs)
    "bass": (33, False),   # Electric Bass (finger) - never overwrite with Basic Pitch default 4
    "guitar": (24, False),
    "drums": (0, True),
    "other": (48, False),  # String Ensemble 1
}

_PITCH_RANGES: dict[str, tuple[int, int]] = {
    "bass": (24, 64),      # C1 .. E4 (filters out upper-register bleed hallucinations)
    "vocals": (40, 88),    # E2 .. E6
    "piano": (21, 108),    # A0 .. C8
    "guitar": (36, 88),
}

_TRACK_COLORS: list[tuple[int, int, int]] = [
    (37, 99, 235),   # blue - piano
    (16, 185, 129),  # emerald - vocals
    (245, 158, 11),  # amber - bass
    (239, 68, 68),   # red - drums
    (139, 92, 246),  # violet - other/guitar
]


def find_musescore_bin() -> str | None:
    for candidate in ("musescore4", "musescore3", "musescore", "mscore4", "mscore3", "mscore"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _quantize_time(sec: float, grid_sec: float) -> float:
    return round(round(sec / grid_sec) * grid_sec, 4)


def _clean_and_merge_midis(
    midi_files: dict[str, Path],
    metrics: dict[str, dict[str, float]],
    bpm: float,
    profile: Literal["clean", "detailed"] = "clean",
    asr_spans: list[tuple[float, float]] | None = None,
    min_duration: float = 0.05,
    min_velocity: int = 24,
) -> tuple[NoteIndex, pretty_midi.PrettyMIDI, list[str]]:
    """Clean MIDI tracks for readable engraving while keeping untouched timing-locked performance MIDI for Stage 7."""
    warnings: list[str] = []
    raw_by_track: dict[str, tuple[int, bool, list[tuple[float, float, int, int]]]] = {}
    perf_pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)

    for track_id, midi_path in sorted(midi_files.items()):
        key_l = track_id.lower()
        gm_prog, default_drum = _DEFAULT_PROGRAMS.get(key_l, (0, False))
        p_min, p_max = _PITCH_RANGES.get(key_l, (0, 127))
        pm = pretty_midi.PrettyMIDI(str(midi_path))
        perf_inst = pretty_midi.Instrument(program=gm_prog, is_drum=default_drum, name=track_id)
        track_raw: list[tuple[float, float, int, int]] = []
        track_is_drum = default_drum

        for inst in pm.instruments:
            is_drum = inst.is_drum or default_drum
            track_is_drum = track_is_drum or is_drum
            if key_l not in _DEFAULT_PROGRAMS and not is_drum and inst.program > 0:
                gm_prog = int(inst.program)
                perf_inst.program = gm_prog
            for n in inst.notes:
                dur = n.end - n.start
                if dur < min_duration or n.velocity < min_velocity:
                    continue
                if not is_drum and not (p_min <= n.pitch <= p_max):
                    continue
                s0 = max(0.0, float(n.start))
                s1 = max(s0 + min_duration, float(n.end))
                perf_inst.notes.append(
                    pretty_midi.Note(
                        velocity=int(n.velocity),
                        pitch=int(n.pitch),
                        start=s0,
                        end=s1,
                    )
                )
                track_raw.append((s0, s1, int(n.pitch), int(n.velocity)))

        if perf_inst.notes:
            perf_pm.instruments.append(perf_inst)
        raw_by_track[track_id] = (gm_prog, track_is_drum, track_raw)

    # Guard against slow-ballad double-time BPM detection (e.g. 74 BPM detected as 148 BPM)
    melodic_probe = (
        raw_by_track.get("vocals", (0, False, []))[2]
        or raw_by_track.get("piano", (0, False, []))[2]
    )
    asr_onsets = [s0 for s0, _ in (asr_spans or [])]
    eff_bpm, bpm_adjusted = normalize_ballad_bpm(bpm, melodic_probe, asr_onsets=asr_onsets)
    if bpm_adjusted:
        warnings.append(
            f"检测到慢歌倍速拍感，曲谱速度已自动从 {round(bpm, 1)} BPM 修正为 {round(eff_bpm, 1)} BPM（可在审校台自由改回）"
        )

    beat_sec = 60.0 / eff_bpm
    tracks_info: list[TrackIndexInfo] = []
    all_notes: list[NoteEntry] = []
    max_end = 0.0

    for track_id, (gm_prog, is_drum, track_raw) in raw_by_track.items():
        cleaned = clean_track_for_engraving(
            track_id,
            track_raw,
            is_drum=is_drum,
            beat_sec=beat_sec,
            profile=profile,
            asr_spans=asr_spans if track_id.lower() == "vocals" else None,
        )
        per_measure_seq: dict[int, int] = {}
        for start_sec, dur_sec, pitch, vel in cleaned:
            total_beats = start_sec / beat_sec
            measure = int(total_beats // 4) + 1
            beat = round(total_beats % 4, 3)
            per_measure_seq[measure] = per_measure_seq.get(measure, 0) + 1
            seq = per_measure_seq[measure]
            max_end = max(max_end, start_sec + dur_sec)
            all_notes.append(
                NoteEntry(
                    note_id=f"{track_id}_m{measure}_n{seq:02d}",
                    track_id=track_id,
                    measure=measure,
                    beat=beat,
                    start_sec=start_sec,
                    duration_sec=dur_sec,
                    pitch_midi=pitch,
                    velocity=vel,
                    is_drum=is_drum,
                )
            )

        conf = float(metrics.get(track_id, {}).get("avg_confidence", 0.8))
        tracks_info.append(
            TrackIndexInfo(
                track_id=track_id,
                name=track_id.capitalize(),
                gm_program=gm_prog,
                is_drum=is_drum,
                note_count=len(cleaned),
                avg_confidence=conf,
            )
        )

    ni = NoteIndex(
        round=0,
        bpm=eff_bpm,
        time_signature="4/4",
        key_fifths=0,
        key_mode="major",
        engraving_profile=profile,
        duration_sec=round(max_end, 3),
        tracks=tracks_info,
        notes=all_notes,
        chords=[],
    )
    return ni, perf_pm, warnings


def apply_score_patch(prev_index: NoteIndex, patch: ScorePatch, new_round: int) -> NoteIndex:
    """Deterministically apply semantic ScorePatch operations to produce next-round NoteIndex."""
    ni = prev_index.model_copy(deep=True)
    ni.round = new_round
    notes_by_id = {n.note_id: n for n in ni.notes}
    tracks_by_id = {t.track_id: t for t in ni.tracks}

    for op in patch.operations:
        if isinstance(op, UpdateNoteOp):
            note = notes_by_id.get(op.note_id)
            if note is None:
                continue
            if op.pitch_midi is not None:
                note.pitch_midi = op.pitch_midi
            if op.start_sec is not None:
                note.start_sec = op.start_sec
            if op.duration_sec is not None:
                note.duration_sec = op.duration_sec
            if op.velocity is not None:
                note.velocity = op.velocity
            if op.clear_lyric:
                note.lyric = None
            elif op.lyric is not None:
                cleaned = op.lyric.strip()
                note.lyric = cleaned or None
        elif isinstance(op, DeleteNoteOp):
            notes_by_id.pop(op.note_id, None)
        elif isinstance(op, AddNoteOp):
            if op.track_id not in tracks_by_id:
                gm_prog, is_drum = _DEFAULT_PROGRAMS.get(op.track_id.lower(), (0, op.is_drum))
                tracks_by_id[op.track_id] = TrackIndexInfo(
                    track_id=op.track_id,
                    name=op.track_id.capitalize(),
                    gm_program=gm_prog,
                    is_drum=is_drum,
                )
            new_id = f"{op.track_id}_add_{len(notes_by_id) + 1:04d}"
            notes_by_id[new_id] = NoteEntry(
                note_id=new_id,
                track_id=op.track_id,
                measure=1,
                beat=0.0,
                start_sec=op.start_sec,
                duration_sec=op.duration_sec,
                pitch_midi=op.pitch_midi,
                velocity=op.velocity,
                is_drum=op.is_drum,
                lyric=(op.lyric.strip() or None) if op.lyric is not None else None,
            )
        elif isinstance(op, SetTempoOp):
            ni.bpm = op.bpm
        elif isinstance(op, SetKeySignatureOp):
            ni.key_fifths = op.fifths
            ni.key_mode = op.mode
        elif isinstance(op, SetTimeSignatureOp):
            ni.time_signature = f"{op.numerator}/{op.denominator}"

    # Re-index measure/beat/note_id cleanly against updated tempo & time signature
    num_str, den_str = ni.time_signature.split("/")
    beats_per_measure = int(num_str) * (4.0 / int(den_str))
    beat_sec = 60.0 / ni.bpm
    grid_sec = beat_sec / 4.0

    reindexed: list[NoteEntry] = []
    per_track_counts: dict[str, int] = {}
    max_end = 0.0
    sorted_notes = sorted(notes_by_id.values(), key=lambda x: (x.track_id, x.start_sec, x.pitch_midi))
    seq_tracker: dict[tuple[str, int], int] = {}

    for n in sorted_notes:
        q_start = max(0.0, _quantize_time(n.start_sec, grid_sec))
        q_dur = max(grid_sec, _quantize_time(n.duration_sec, grid_sec))
        total_beats = q_start / beat_sec
        measure = int(total_beats // beats_per_measure) + 1
        beat = round(total_beats % beats_per_measure, 3)
        key = (n.track_id, measure)
        seq_tracker[key] = seq_tracker.get(key, 0) + 1
        per_track_counts[n.track_id] = per_track_counts.get(n.track_id, 0) + 1
        max_end = max(max_end, q_start + q_dur)
        reindexed.append(
            NoteEntry(
                note_id=f"{n.track_id}_m{measure}_n{seq_tracker[key]:02d}",
                track_id=n.track_id,
                measure=measure,
                beat=beat,
                start_sec=q_start,
                duration_sec=q_dur,
                pitch_midi=n.pitch_midi,
                velocity=n.velocity,
                is_drum=n.is_drum,
                lyric=n.lyric,
            )
        )

    for tid, tinfo in tracks_by_id.items():
        tinfo.note_count = per_track_counts.get(tid, 0)
    ni.tracks = list(tracks_by_id.values())
    ni.notes = reindexed
    ni.duration_sec = round(max_end, 3)
    return ni


def _write_midi_and_musicxml(
    ni: NoteIndex,
    out_midi: Path,
    out_xml: Path,
    infer_key: bool,
    title: str = "Musica Transcribed Score",
) -> NoteIndex:
    """Write cleaned multitrack MIDI and publication-clean chord/drum/lyric MusicXML via music21."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=ni.bpm)
    by_track: dict[str, list[NoteEntry]] = {}
    for n in ni.notes:
        by_track.setdefault(n.track_id, []).append(n)

    for tinfo in ni.tracks:
        inst = pretty_midi.Instrument(
            program=tinfo.gm_program, is_drum=tinfo.is_drum, name=tinfo.track_id
        )
        for n in by_track.get(tinfo.track_id, []):
            inst.notes.append(
                pretty_midi.Note(
                    velocity=n.velocity,
                    pitch=n.pitch_midi,
                    start=n.start_sec,
                    end=n.start_sec + n.duration_sec,
                )
            )
            if n.lyric:
                smf_lyric = n.lyric.encode("utf-8").decode("latin-1")
                pm.lyrics.append(pretty_midi.Lyric(text=smf_lyric, time=n.start_sec))
        if inst.notes:
            pm.instruments.append(inst)
    pm.lyrics.sort(key=lambda lyr: lyr.time)
    pm.write(str(out_midi))

    # Build clean music21 Score (vocals first, grouped chords for accompaniment, unpitched drums)
    score = music21.stream.Score()
    score.insert(0, music21.metadata.Metadata(title=title))
    beat_sec = 60.0 / ni.bpm
    num_s, den_s = ni.time_signature.split("/")
    beats_per_bar = max(1.0, int(num_s) * (4.0 / int(den_s)))

    order_rank = {"vocals": 0, "piano": 1, "guitar": 2, "other": 3, "bass": 4, "drums": 5}
    ordered_tracks = sorted(
        ni.tracks, key=lambda t: (order_rank.get(t.track_id.lower(), 10), t.track_id)
    )
    lead_track_id = next(
        (t.track_id for t in ordered_tracks if not t.is_drum and by_track.get(t.track_id)),
        None,
    )

    for tinfo in ordered_tracks:
        t_notes = by_track.get(tinfo.track_id, [])
        if not t_notes:
            continue
        part: Any = music21.stream.Part(id=tinfo.track_id)  # type: ignore[no-untyped-call]
        part.partName = tinfo.name
        part.insert(0, music21.tempo.MetronomeMark(number=round(ni.bpm, 1)))
        part.insert(0, music21.meter.TimeSignature(ni.time_signature))
        if tinfo.is_drum:
            part.insert(0, music21.clef.PercussionClef())  # type: ignore[no-untyped-call]
        elif tinfo.track_id.lower() == "bass":
            part.insert(0, music21.clef.BassClef())  # type: ignore[no-untyped-call]
        else:
            part.insert(0, music21.clef.TrebleClef())  # type: ignore[no-untyped-call]

        # Group simultaneous notes at identical quantized offset to avoid overlapping voice chaos
        grouped: dict[float, list[NoteEntry]] = {}
        for n in t_notes:
            offset = max(0.0, round((n.start_sec / beat_sec) * 4) / 4)
            grouped.setdefault(offset, []).append(n)

        offsets = sorted(grouped.keys())
        for idx, offset in enumerate(offsets):
            bucket = grouped[offset]
            next_offset = offsets[idx + 1] if idx + 1 < len(offsets) else None
            raw_ql = max(0.25, round((bucket[0].duration_sec / beat_sec) * 4) / 4)
            if next_offset is not None and offset + raw_ql > next_offset:
                raw_ql = max(0.25, round((next_offset - offset) * 4) / 4)

            if tinfo.is_drum:
                unp = music21.note.Unpitched(quarterLength=min(0.5, raw_ql))
                part.insert(offset, unp)
                continue

            if len(bucket) == 1 or tinfo.track_id.lower() in ("vocals", "bass"):
                chosen = sorted(bucket, key=lambda x: (bool(x.lyric), x.pitch_midi), reverse=True)[0]
                m_note = music21.note.Note(chosen.pitch_midi, quarterLength=raw_ql)
                m_note.volume.velocity = chosen.velocity
                if chosen.lyric:
                    m_note.addLyric(chosen.lyric)
                part.insert(offset, m_note)
            else:
                pitches = sorted({x.pitch_midi for x in bucket})
                m_chord = music21.chord.Chord(pitches, quarterLength=raw_ql)
                m_chord.volume.velocity = max(x.velocity for x in bucket)
                part.insert(offset, m_chord)

        # Attach detected chord symbols to lead melodic track for Lead Sheet MusicXML / MuseScore
        if tinfo.track_id == lead_track_id and ni.chords:
            for ch in ni.chords:
                ch_offset = max(0.0, (ch.measure - 1) * beats_per_bar + ch.beat)
                with contextlib.suppress(Exception):
                    part.insert(ch_offset, music21.harmony.ChordSymbol(ch.symbol))

        part.makeMeasures(inPlace=True)
        score.insert(0, part)

    if infer_key and ni.notes:
        try:
            analyzed = score.analyze("key")
            if analyzed is not None:
                ni.key_fifths = max(-7, min(7, int(analyzed.sharps)))
                mode_str = "minor" if analyzed.mode == "minor" else "major"
                ni.key_mode = cast(Literal["major", "minor"], mode_str)
        except Exception:
            pass

    ks = music21.key.KeySignature(ni.key_fifths)
    for part in score.parts:
        part.insert(0, ks)

    score.write("musicxml", fp=str(out_xml))  # type: ignore[no-untyped-call]
    return ni


def render_lilypond_previews_sync(
    ni: NoteIndex,
    round_dir: Path,
    job_dir: Path,
    *,
    title: str,
) -> tuple[ScoreRenderArtifacts, list[str]]:
    """Engrave publication-grade LilyPond SVG previews (Lead Sheet + Full Score + Jianpu)."""
    warnings: list[str] = []
    lp_available = shutil.which("lilypond") is not None
    ms_available = find_musescore_bin() is not None
    renders_dir = round_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    leadsheet_ly = renders_dir / "score_leadsheet.ly"
    full_ly = renders_dir / "score_full.ly"
    jianpu_txt = renders_dir / "score_jianpu.txt"
    jianpu_ly = renders_dir / "score_jianpu.ly"

    leadsheet_ly.write_text(build_leadsheet_lilypond(ni, title=title), encoding="utf-8")
    full_ly.write_text(build_full_score_lilypond(ni, title=title), encoding="utf-8")
    jianpu_txt.write_text(build_jianpu_source(ni, title=title), encoding="utf-8")

    def _rel(p: Path) -> str:
        return p.relative_to(job_dir).as_posix()

    leadsheet_svgs: list[str] = []
    full_svgs: list[str] = []
    jianpu_svgs: list[str] = []
    jianpu_ly_rel: str | None = None

    if lp_available:
        ls_pages, ls_err = compile_lilypond_sync(
            leadsheet_ly, renders_dir / "leadsheet", fmt="svg"
        )
        if ls_pages:
            leadsheet_svgs = [_rel(p) for p in ls_pages]
        elif ls_err:
            warnings.append(f"LilyPond 主旋律谱渲染告警: {ls_err[:160]}")

        full_pages, full_err = compile_lilypond_sync(full_ly, renders_dir / "full_staff", fmt="svg")
        if full_pages:
            full_svgs = [_rel(p) for p in full_pages]
        elif full_err:
            warnings.append(f"LilyPond 总谱渲染告警: {full_err[:160]}")

        ok_jly, jly_err = compile_jianpu_to_ly_sync(jianpu_txt, jianpu_ly)
        if ok_jly:
            jianpu_ly_rel = _rel(jianpu_ly)
            jp_pages, jp_err = compile_lilypond_sync(jianpu_ly, renders_dir / "jianpu", fmt="svg")
            if jp_pages:
                jianpu_svgs = [_rel(p) for p in jp_pages]
            elif jp_err:
                warnings.append(f"LilyPond 简谱 SVG 渲染告警: {jp_err[:160]}")
        elif jly_err:
            warnings.append(f"jianpu-ly 转换告警: {jly_err[:160]}")

    mscz_path = renders_dir / "score_draft.mscz"
    renders = ScoreRenderArtifacts(
        engraving_profile=EngravingProfile(ni.engraving_profile),
        leadsheet_ly_relpath=_rel(leadsheet_ly),
        leadsheet_svgs=leadsheet_svgs,
        full_staff_ly_relpath=_rel(full_ly),
        full_staff_svgs=full_svgs,
        jianpu_txt_relpath=_rel(jianpu_txt),
        jianpu_ly_relpath=jianpu_ly_rel,
        jianpu_svgs=jianpu_svgs,
        mscz_relpath=_rel(mscz_path) if mscz_path.exists() else None,
        musescore_available=ms_available,
        lilypond_available=lp_available,
    )
    return renders, warnings


def parse_musicxml_to_note_index_sync(xml_path: Path, base_ni: NoteIndex) -> NoteIndex:
    """Import an edited MusicXML (from MuseScore or external editor) back into NoteIndex."""
    parsed: Any = music21.converter.parse(str(xml_path))
    bpm = base_ni.bpm
    time_sig = base_ni.time_signature
    key_fifths = base_ni.key_fifths
    key_mode: Literal["major", "minor"] = base_ni.key_mode

    for mm in parsed.recurse().getElementsByClass(music21.tempo.MetronomeMark):
        if getattr(mm, "number", None):
            bpm = max(20.0, min(300.0, float(mm.number)))
            break
    for ts in parsed.recurse().getElementsByClass(music21.meter.TimeSignature):
        time_sig = ts.ratioString
        break
    for ks in parsed.recurse().getElementsByClass(music21.key.KeySignature):
        key_fifths = max(-7, min(7, int(ks.sharps)))
        if hasattr(ks, "mode") and ks.mode == "minor":
            key_mode = "minor"
        break

    beat_sec = 60.0 / bpm
    num_s, den_s = time_sig.split("/")
    beats_per_bar = max(1.0, int(num_s) * (4.0 / int(den_s)))

    parts = list(parsed.parts) if hasattr(parsed, "parts") and parsed.parts else [parsed]
    tracks_info: list[TrackIndexInfo] = []
    all_notes: list[NoteEntry] = []
    chords_out: list[ChordEntry] = []
    max_end = 0.0

    for p_idx, part in enumerate(parts):
        raw_id = str(getattr(part, "id", "") or getattr(part, "partName", "") or f"track_{p_idx + 1}")
        tid = raw_id.strip().lower().replace(" ", "_")
        if tid in ("vocal", "voice", "melody"):
            tid = "vocals"
        is_drum = "drum" in tid or "perc" in tid or bool(
            list(part.recurse().getElementsByClass(music21.clef.PercussionClef))
        )
        gm_prog, _ = _DEFAULT_PROGRAMS.get(tid, (0, is_drum))
        flat_part = part.flatten()

        for cs in flat_part.getElementsByClass(music21.harmony.ChordSymbol):
            off = float(cs.offset)
            m_num = int(off // beats_per_bar) + 1
            b_pos = round(off % beats_per_bar, 3)
            fig = str(getattr(cs, "figure", "") or "").strip()
            if fig:
                chords_out.append(ChordEntry(measure=m_num, beat=b_pos, symbol=fig[:24]))

        seq_per_bar: dict[int, int] = {}
        count = 0
        for elem in flat_part.notes:
            if isinstance(elem, music21.harmony.ChordSymbol):
                continue
            off = float(elem.offset)
            ql = max(0.25, float(elem.quarterLength))
            start_sec = round(off * beat_sec, 4)
            dur_sec = round(ql * beat_sec, 4)
            m_num = int(off // beats_per_bar) + 1
            b_pos = round(off % beats_per_bar, 3)
            lyr_raw = getattr(elem, "lyric", None)
            lyr = str(lyr_raw).strip() if lyr_raw else None
            vel = int(getattr(getattr(elem, "volume", None), "velocity", None) or 82)
            vel = max(1, min(127, vel))

            pitches: list[int] = []
            if isinstance(elem, music21.note.Note):
                pitches = [int(elem.pitch.midi)]
            elif isinstance(elem, music21.chord.Chord):
                pitches = [int(p.midi) for p in elem.pitches]
            elif isinstance(elem, music21.note.Unpitched):
                pitches = [38]

            for pi, pitch in enumerate(pitches):
                seq_per_bar[m_num] = seq_per_bar.get(m_num, 0) + 1
                seq = seq_per_bar[m_num]
                max_end = max(max_end, start_sec + dur_sec)
                all_notes.append(
                    NoteEntry(
                        note_id=f"{tid}_m{m_num}_n{seq:02d}",
                        track_id=tid,
                        measure=m_num,
                        beat=b_pos,
                        start_sec=start_sec,
                        duration_sec=dur_sec,
                        pitch_midi=max(0, min(127, pitch)),
                        velocity=vel,
                        is_drum=is_drum,
                        lyric=lyr if pi == 0 else None,
                    )
                )
                count += 1

        if count > 0:
            tracks_info.append(
                TrackIndexInfo(
                    track_id=tid,
                    name=str(getattr(part, "partName", "") or tid.capitalize()),
                    gm_program=gm_prog,
                    is_drum=is_drum,
                    note_count=count,
                    avg_confidence=0.95,
                )
            )

    return NoteIndex(
        round=base_ni.round,
        bpm=bpm,
        time_signature=time_sig,
        key_fifths=key_fifths,
        key_mode=key_mode,
        engraving_profile=base_ni.engraving_profile,
        duration_sec=round(max_end, 3),
        tracks=tracks_info or base_ni.tracks,
        notes=all_notes or base_ni.notes,
        chords=chords_out or base_ni.chords,
    )


def _render_piano_roll_png(ni: NoteIndex, out_png: Path) -> None:
    """Render a crisp, lightweight multitrack piano-roll PNG via Pillow."""
    width, height = 1280, 420
    img = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    min_p, max_p = 24, 108
    span_p = max_p - min_p
    for p in range(min_p, max_p + 1, 12):
        y = int(height - ((p - min_p) / span_p) * (height - 24) - 12)
        draw.line([(0, y), (width, y)], fill=(51, 65, 85), width=1)

    total_sec = max(ni.duration_sec, 1.0)
    beat_sec = 60.0 / ni.bpm
    sec = 0.0
    bar = 0
    while sec <= total_sec:
        x = int((sec / total_sec) * (width - 20) + 10)
        color = (71, 85, 105) if bar % 4 == 0 else (30, 41, 59)
        draw.line([(x, 0), (x, height)], fill=color, width=1)
        sec += beat_sec
        bar += 1

    track_color_map = {
        t.track_id: _TRACK_COLORS[i % len(_TRACK_COLORS)] for i, t in enumerate(ni.tracks)
    }
    for n in ni.notes:
        x0 = int((n.start_sec / total_sec) * (width - 20) + 10)
        x1 = max(x0 + 3, int(((n.start_sec + n.duration_sec) / total_sec) * (width - 20) + 10))
        clamped_p = max(min_p, min(max_p, n.pitch_midi))
        y_center = int(height - ((clamped_p - min_p) / span_p) * (height - 24) - 12)
        color = track_color_map.get(n.track_id, (56, 189, 248))
        draw.rectangle((x0, y_center - 3, x1, y_center + 3), fill=color)

    img.save(str(out_png), format="PNG")


class TheoryPostProcessAdapter(BaseAdapter):
    name = "pretty_midi_music21_postprocess"
    stage = 4
    license_spdx = "MIT (pretty_midi/pypinyin) + BSD-3-Clause (music21) + GPL-3.0 (LilyPond CLI isolated)"
    isolation_mode = IsolationMode.IN_PROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        lp = shutil.which("lilypond") is not None
        return AdapterHealth(
            name=self.name,
            stage=self.stage,
            available=True,
            license_spdx=self.license_spdx,
            isolation_mode=self.isolation_mode,
            detail=f"pretty_midi + music21 + LilyPond SVG={'ready' if lp else 'missing'}",
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        round_num = int(ctx.extra.get("round", ctx.round))
        round_dir = ctx.job_dir / f"04_score_draft/round_{round_num}"
        round_dir.mkdir(parents=True, exist_ok=True)

        beat_path = ctx.abspath(ctx.manifest.stages["1"].artifacts["beat_grid"])
        beat_grid = BeatGrid.model_validate(json.loads(beat_path.read_text(encoding="utf-8")))

        stems_map = {
            k: v
            for k, v in ctx.manifest.stages["2"].artifacts.items()
            if k != "stems_meta" and v.endswith(".wav")
        }
        stem_abs_paths = {k: ctx.abspath(v) for k, v in stems_map.items()}
        title = Path(ctx.manifest.filename).stem or "Musica Score"
        profile_override = ctx.extra.get("engraving_profile")
        profile = cast(
            Literal["clean", "detailed"],
            str(profile_override or ctx.manifest.config.engraving_profile.value),
        )

        perf_pm: pretty_midi.PrettyMIDI | None = None
        lyrics_summary: LyricsAlignmentSummary | None = None
        stage_warnings: list[str] = []
        lyrics_aligned_path: Path | None = None
        lyrics_cfg = ctx.manifest.config.lyrics

        if round_num == 0:
            s3_artifacts = ctx.manifest.stages["3"].artifacts
            midi_files = {
                k: ctx.abspath(v)
                for k, v in s3_artifacts.items()
                if k not in ("transcription_metrics", "lyrics_asr") and v.endswith(".mid")
            }
            metrics_rel = s3_artifacts.get("transcription_metrics")
            t_metrics: dict[str, dict[str, float]] = {}
            if metrics_rel and ctx.abspath(metrics_rel).exists():
                t_metrics = json.loads(ctx.abspath(metrics_rel).read_text(encoding="utf-8"))

            # Pre-load ASR transcript (if available) so BPM guard & vocal bleed filter use syllable cadence
            preloaded_asr: ASRTranscript | None = None
            asr_spans: list[tuple[float, float]] | None = None
            if lyrics_cfg.enabled:
                asr_rel = s3_artifacts.get("lyrics_asr")
                asr_path = ctx.abspath(asr_rel) if asr_rel else None
                if asr_path and asr_path.exists():
                    preloaded_asr = ASRTranscript.model_validate(
                        json.loads(asr_path.read_text(encoding="utf-8"))
                    )
                    if preloaded_asr.tokens:
                        asr_spans = [(t.start_sec, t.end_sec) for t in preloaded_asr.tokens]

            ni, perf_pm, clean_warnings = await asyncio.to_thread(
                _clean_and_merge_midis, midi_files, t_metrics, beat_grid.bpm, profile, asr_spans
            )
            stage_warnings.extend(clean_warnings)
            infer_key = True

            # Hybrid lyrics alignment: ASR is always the structural ground truth;
            # user-provided reference_lyrics acts strictly as a soft reference.
            if lyrics_cfg.enabled:
                ref_raw = (lyrics_cfg.reference_lyrics or "").strip()
                ref_provided = bool(parse_reference_lyrics(ref_raw))

                reconciled_tokens: list[LyricToken] = []
                mode: Literal["asr_only", "hybrid_ref", "lrc_fallback", "none"] = "none"
                detected_lang: str | None = lyrics_cfg.language
                asr_count = 0
                ref_matched = 0
                ref_ratio = 0.0

                if preloaded_asr is not None:
                    asr = preloaded_asr
                    detected_lang = asr.language or detected_lang
                    asr_count = len(asr.tokens)
                    if asr.tokens:
                        if ref_provided:
                            (
                                reconciled_tokens,
                                ref_matched,
                                ref_ratio,
                                rec_warnings,
                            ) = reconcile_asr_with_reference(asr.tokens, ref_raw)
                            stage_warnings.extend(rec_warnings)
                            mode = "hybrid_ref"
                        else:
                            reconciled_tokens = asr.tokens
                            mode = "asr_only"
                elif ref_provided:
                    lrc_tokens = build_lrc_fallback_tokens(ref_raw, ni.duration_sec)
                    if lrc_tokens:
                        reconciled_tokens = lrc_tokens
                        mode = "lrc_fallback"
                        stage_warnings.append(
                            "未检测到人声 ASR 引擎，当前使用 LRC 时间戳作为低置信度参考对齐；建议安装 ml_lyrics 以实际人声为准"
                        )
                    else:
                        stage_warnings.append(
                            "未检测到人声 ASR 引擎，纯文本参考歌词不会强行套用到音符；请运行 scripts/setup_workers.sh 安装 ml_lyrics"
                        )

                aligned_count = 0
                if reconciled_tokens:
                    ni, aligned_count = align_lyrics_to_notes(ni, reconciled_tokens)
                    lyrics_aligned_path = round_dir / "lyrics_aligned.json"
                    lyrics_aligned_path.write_text(
                        json.dumps(
                            [t.model_dump() for t in reconciled_tokens],
                            indent=2,
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )

                lyrics_summary = build_lyrics_summary(
                    enabled=True,
                    mode=mode,
                    language=detected_lang,
                    asr_token_count=asr_count,
                    aligned_note_count=aligned_count,
                    reference_provided=ref_provided,
                    reference_matched_count=ref_matched,
                    reference_match_ratio=ref_ratio,
                    tokens=reconciled_tokens,
                )
            else:
                lyrics_summary = build_lyrics_summary(
                    enabled=False,
                    mode="none",
                    language=None,
                    asr_token_count=0,
                    aligned_note_count=0,
                    reference_provided=False,
                    reference_matched_count=0,
                    reference_match_ratio=0.0,
                    tokens=[],
                )
        else:
            prev_ni_path = ctx.job_dir / f"04_score_draft/round_{round_num - 1}/note_index.json"
            prev_pkg_path = ctx.job_dir / f"04_score_draft/round_{round_num - 1}/review_package.json"
            patch_path = ctx.job_dir / f"05_review/round_{round_num - 1}/applied_patch.json"
            if not prev_ni_path.exists() or not patch_path.exists():
                raise PipelineError(
                    ErrorCode.PATCH_APPLY_FAILED,
                    f"缺少第 {round_num - 1} 轮乐谱索引或修补指令，无法回写重量化",
                )
            prev_ni = NoteIndex.model_validate(json.loads(prev_ni_path.read_text(encoding="utf-8")))
            patch = ScorePatch.model_validate(json.loads(patch_path.read_text(encoding="utf-8")))
            ni = apply_score_patch(prev_ni, patch, new_round=round_num)
            ni.engraving_profile = profile
            infer_key = not any(isinstance(op, SetKeySignatureOp) for op in patch.operations)

            if prev_pkg_path.exists():
                prev_pkg = ReviewPackage.model_validate(
                    json.loads(prev_pkg_path.read_text(encoding="utf-8"))
                )
                if prev_pkg.lyrics_summary is not None:
                    lyric_notes = [n.lyric for n in ni.notes if n.lyric]
                    lyrics_summary = prev_pkg.lyrics_summary.model_copy(
                        update={
                            "aligned_note_count": len(lyric_notes),
                            "preview_text": format_lyric_preview(lyric_notes),
                        }
                    )

        out_midi = round_dir / "cleaned_multitrack.mid"
        out_perf_midi = round_dir / "performance_multitrack.mid"
        out_xml = round_dir / "score_draft.musicxml"
        out_png = round_dir / "piano_roll.png"
        out_ni = round_dir / "note_index.json"

        # 1. Infer key + write initial MIDI/MusicXML, then detect diatonic chord symbols & rewrite MusicXML with harmony
        ni = await asyncio.to_thread(_write_midi_and_musicxml, ni, out_midi, out_xml, infer_key, title)
        if not ni.chords:
            ni.chords = await asyncio.to_thread(
                detect_chords_from_audio_or_notes,
                stem_paths=stem_abs_paths,
                ni=ni,
            )
            if ni.chords:
                ni = await asyncio.to_thread(
                    _write_midi_and_musicxml, ni, out_midi, out_xml, False, title
                )

        if perf_pm is not None:
            perf_pm.write(str(out_perf_midi))
        else:
            prev_perf = ctx.job_dir / f"04_score_draft/round_{max(0, round_num - 1)}/performance_multitrack.mid"
            if prev_perf.exists():
                shutil.copy2(prev_perf, out_perf_midi)
            else:
                shutil.copy2(out_midi, out_perf_midi)

        await asyncio.to_thread(_render_piano_roll_png, ni, out_png)
        out_ni.write_text(ni.model_dump_json(indent=2), encoding="utf-8")

        # 2. Engrave publication-grade LilyPond SVG previews (Lead Sheet + Full Score + Jianpu)
        score_renders, lp_warnings = await asyncio.to_thread(
            render_lilypond_previews_sync, ni, round_dir, ctx.job_dir, title=title
        )
        stage_warnings.extend(lp_warnings)

        # 3. Package phrase audio slices for Stage 5 multimodal review
        norm_rel = ctx.manifest.stages["1"].artifacts["normalized_audio"]
        norm_path = ctx.abspath(norm_rel)
        slices_dir = round_dir / "slices"
        slices_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = shutil.which("ffmpeg")
        packaged_slices: list[PhraseSlice] = []
        for sl in beat_grid.phrases[:8]:
            sl_file = slices_dir / f"{sl.slice_id}.wav"
            if ffmpeg_bin and not sl_file.exists():
                await ctx.runner.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(norm_path),
                        "-ss",
                        str(sl.start_sec),
                        "-to",
                        str(sl.end_sec),
                        "-c:a",
                        "pcm_s16le",
                        str(sl_file),
                    ],
                    job_id=ctx.job_id,
                    log_path=ctx.job_dir / f"logs/s4_slice_{sl.slice_id}.log",
                )
            packaged_slices.append(
                PhraseSlice(
                    slice_id=sl.slice_id,
                    start_sec=sl.start_sec,
                    end_sec=sl.end_sec,
                    audio_relpath=ctx.relpath(sl_file) if sl_file.exists() else norm_rel,
                )
            )

        pkg = ReviewPackage(
            job_id=ctx.job_id,
            round=round_num,
            max_retry=ctx.manifest.config.max_retry,
            review_policy=ctx.manifest.config.review_policy,
            musicxml_relpath=ctx.relpath(out_xml),
            midi_relpath=ctx.relpath(out_midi),
            piano_roll_relpath=ctx.relpath(out_png),
            normalized_audio_relpath=norm_rel,
            stem_relpaths=stems_map,
            slices=packaged_slices,
            note_index=ni,
            lyrics_summary=lyrics_summary,
            score_renders=score_renders,
        )
        pkg_path = round_dir / "review_package.json"
        pkg_path.write_text(pkg.model_dump_json(indent=2), encoding="utf-8")

        artifacts_out = {
            "cleaned_midi": ctx.relpath(out_midi),
            "score_draft_xml": ctx.relpath(out_xml),
            "piano_roll": ctx.relpath(out_png),
            "note_index": ctx.relpath(out_ni),
            "review_package": ctx.relpath(pkg_path),
        }
        if lyrics_aligned_path and lyrics_aligned_path.exists():
            artifacts_out["lyrics_aligned"] = ctx.relpath(lyrics_aligned_path)
        if score_renders.leadsheet_ly_relpath:
            artifacts_out["leadsheet_ly"] = score_renders.leadsheet_ly_relpath

        return AdapterResult(
            success=True,
            artifacts=artifacts_out,
            metrics={
                "round": round_num,
                "bpm": ni.bpm,
                "key_fifths": ni.key_fifths,
                "key_mode": ni.key_mode,
                "engraving_profile": ni.engraving_profile,
                "total_notes": len(ni.notes),
                "track_count": len(ni.tracks),
                "chord_count": len(ni.chords),
                "lyric_notes": lyrics_summary.aligned_note_count if lyrics_summary else 0,
                "lyrics_mode": lyrics_summary.mode if lyrics_summary else "none",
                "leadsheet_pages": len(score_renders.leadsheet_svgs),
            },
            warnings=stage_warnings,
        )
