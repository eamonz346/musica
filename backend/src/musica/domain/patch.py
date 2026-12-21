"""Semantic ScorePatch & Review schemas shared across AI reviewers, Human Studio, and Stage 4."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from musica.domain.enums import ReviewVerdict


class NoteEntry(BaseModel):
    """Deterministic indexed note entry exported alongside score_draft.musicxml."""

    note_id: str
    track_id: str
    measure: int = Field(ge=1)
    beat: float = Field(ge=0.0)
    start_sec: float = Field(ge=0.0)
    duration_sec: float = Field(gt=0.0)
    pitch_midi: int = Field(ge=0, le=127)
    velocity: int = Field(default=80, ge=1, le=127)
    is_drum: bool = False
    lyric: str | None = Field(default=None, max_length=64)


class TrackIndexInfo(BaseModel):
    track_id: str
    name: str
    gm_program: int = Field(default=0, ge=0, le=127)
    is_drum: bool = False
    note_count: int = 0
    avg_confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class ChordEntry(BaseModel):
    """Detected or edited harmony chord symbol positioned on a measure/beat."""

    measure: int = Field(ge=1)
    beat: float = Field(ge=0.0)
    symbol: str = Field(max_length=24)


class NoteIndex(BaseModel):
    """Lightweight score representation for Piano Roll UI, Jianpu preview, and AI symbolic audit."""

    round: int = Field(ge=0)
    bpm: float = Field(gt=0.0)
    time_signature: str = "4/4"
    key_fifths: int = Field(default=0, ge=-7, le=7)
    key_mode: Literal["major", "minor"] = "major"
    engraving_profile: Literal["clean", "detailed"] = "clean"
    duration_sec: float = Field(ge=0.0)
    tracks: list[TrackIndexInfo] = Field(default_factory=list)
    notes: list[NoteEntry] = Field(default_factory=list)
    chords: list[ChordEntry] = Field(default_factory=list)


class UpdateNoteOp(BaseModel):
    op: Literal["update_note"] = "update_note"
    track_id: str
    note_id: str
    pitch_midi: int | None = Field(default=None, ge=0, le=127)
    start_sec: float | None = Field(default=None, ge=0.0)
    duration_sec: float | None = Field(default=None, gt=0.0)
    velocity: int | None = Field(default=None, ge=1, le=127)
    lyric: str | None = Field(default=None, max_length=64)
    clear_lyric: bool = False
    reason: str = ""


class DeleteNoteOp(BaseModel):
    op: Literal["delete_note"] = "delete_note"
    track_id: str
    note_id: str
    reason: str = ""


class AddNoteOp(BaseModel):
    op: Literal["add_note"] = "add_note"
    track_id: str
    start_sec: float = Field(ge=0.0)
    duration_sec: float = Field(gt=0.0)
    pitch_midi: int = Field(ge=0, le=127)
    velocity: int = Field(default=80, ge=1, le=127)
    is_drum: bool = False
    lyric: str | None = Field(default=None, max_length=64)
    reason: str = ""


class SetTempoOp(BaseModel):
    op: Literal["set_tempo"] = "set_tempo"
    bpm: float = Field(ge=20.0, le=300.0)
    reason: str = ""


class SetKeySignatureOp(BaseModel):
    op: Literal["set_key_signature"] = "set_key_signature"
    fifths: int = Field(ge=-7, le=7)
    mode: Literal["major", "minor"] = "major"
    reason: str = ""


class SetTimeSignatureOp(BaseModel):
    op: Literal["set_time_signature"] = "set_time_signature"
    numerator: int = Field(ge=1, le=16)
    denominator: Literal[2, 4, 8, 16] = 4
    reason: str = ""


PatchOperation = Annotated[
    UpdateNoteOp
    | DeleteNoteOp
    | AddNoteOp
    | SetTempoOp
    | SetKeySignatureOp
    | SetTimeSignatureOp,
    Field(discriminator="op"),
]


class ScorePatch(BaseModel):
    """Structured semantic patch safely applied by Stage 4 music21 re-quantization."""

    schema_version: str = "1.0"
    source: Literal["ai_gemini", "ai_gpt63a", "human"]
    round: int = Field(ge=0)
    verdict: ReviewVerdict
    summary: str = ""
    flagged_measures: list[int] = Field(default_factory=list)
    operations: list[PatchOperation] = Field(default_factory=list)


class AIReviewReport(BaseModel):
    provider: Literal["gemini", "gpt63a"]
    model: str
    round: int = Field(ge=0)
    verdict: ReviewVerdict
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    summary: str
    flagged_measures: list[int] = Field(default_factory=list)
    suggested_patch: ScorePatch | None = None
    raw_notes: str | None = None


class HumanReviewSubmission(BaseModel):
    """Payload submitted from the Web Human Review Workbench."""

    action: Literal["PASS", "PATCH"]
    summary: str = ""
    operations: list[PatchOperation] = Field(default_factory=list)
    apply_ai_suggestions: bool = False


class ReEngraveRequest(BaseModel):
    """Fast in-place score re-engraving (profile switch, lyric batch edits, tempo/key tweaks)."""

    engraving_profile: Literal["clean", "detailed"] | None = None
    operations: list[PatchOperation] = Field(default_factory=list)
    summary: str = ""
