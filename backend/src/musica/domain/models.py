"""Job, Stage, Capability, and Hybrid Remake domain models."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from musica.domain.enums import (
    EngravingProfile,
    ExportFormat,
    IsolationMode,
    JobStatus,
    MaxRetryExhaustedAction,
    MultiTrackEngine,
    RemakeOutputFormat,
    ReviewPolicy,
    SeparationModel,
    SynthBackend,
    TrackRoute,
)
from musica.domain.patch import AIReviewReport, NoteIndex


def utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


class RemakeConfig(BaseModel):
    enabled: bool = True
    output_format: RemakeOutputFormat = RemakeOutputFormat.FLAC
    target_lufs: float = Field(default=-14.0, ge=-24.0, le=-6.0)
    confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    force_fallback_tracks: list[str] = Field(default_factory=lambda: ["vocals"])
    soundfont_id: str = "musescore_general"


class LyricsConfig(BaseModel):
    """Hybrid lyrics recognition & soft-reference alignment configuration."""

    enabled: bool = True
    language: str | None = Field(default=None, max_length=16)
    reference_lyrics: str | None = Field(default=None, max_length=50000)


class LyricsAlignmentSummary(BaseModel):
    """Diagnostics for hybrid ASR + soft-reference lyrics alignment."""

    enabled: bool = True
    mode: Literal["asr_only", "hybrid_ref", "lrc_fallback", "none"] = "none"
    language: str | None = None
    asr_token_count: int = 0
    aligned_note_count: int = 0
    reference_provided: bool = False
    reference_matched_count: int = 0
    reference_match_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    preview_text: str = ""


class JobConfig(BaseModel):
    """Immutable job configuration validated at job creation time."""

    separation_model: SeparationModel = SeparationModel.HTDEMUCS_4S
    multitrack_engine: MultiTrackEngine = MultiTrackEngine.MR_MT3
    review_policy: ReviewPolicy = ReviewPolicy.HUMAN_ONLY
    on_max_retry_exhausted: MaxRetryExhaustedAction = MaxRetryExhaustedAction.FALLBACK_TO_HUMAN
    max_retry: int = Field(default=2, ge=0, le=2)
    export_formats: list[ExportFormat] = Field(
        default_factory=lambda: [
            ExportFormat.MUSICXML,
            ExportFormat.MIDI,
            ExportFormat.PDF,
            ExportFormat.SVG,
            ExportFormat.MSCZ,
            ExportFormat.JIANPU_PDF,
        ]
    )
    engraving_profile: EngravingProfile = EngravingProfile.CLEAN
    lyrics: LyricsConfig = Field(default_factory=LyricsConfig)
    remake: RemakeConfig = Field(default_factory=RemakeConfig)

    @model_validator(mode="after")
    def validate_xor_policy(self) -> JobConfig:
        # ReviewPolicy enum already guarantees Gemini XOR gpt63a; keep explicit invariant check.
        if self.review_policy not in set(ReviewPolicy):
            raise ValueError(f"Unsupported review policy: {self.review_policy}")
        return self


class PhraseSlice(BaseModel):
    slice_id: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    audio_relpath: str | None = None


class BeatGrid(BaseModel):
    bpm: float = Field(gt=0.0)
    duration_sec: float = Field(ge=0.0)
    sample_rate: int = 44100
    beats_sec: list[float] = Field(default_factory=list)
    downbeats_sec: list[float] = Field(default_factory=list)
    phrases: list[PhraseSlice] = Field(default_factory=list)


class ScoreRenderArtifacts(BaseModel):
    """Engraved SVG/source artifacts produced by LilyPond & MuseScore for instant Studio preview."""

    engraving_profile: EngravingProfile = EngravingProfile.CLEAN
    leadsheet_ly_relpath: str | None = None
    leadsheet_svgs: list[str] = Field(default_factory=list)
    full_staff_ly_relpath: str | None = None
    full_staff_svgs: list[str] = Field(default_factory=list)
    jianpu_txt_relpath: str | None = None
    jianpu_ly_relpath: str | None = None
    jianpu_svgs: list[str] = Field(default_factory=list)
    mscz_relpath: str | None = None
    musescore_available: bool = False
    lilypond_available: bool = False


class ReviewPackage(BaseModel):
    job_id: str
    round: int = Field(ge=0)
    max_retry: int = 2
    review_policy: ReviewPolicy
    musicxml_relpath: str
    midi_relpath: str
    piano_roll_relpath: str
    normalized_audio_relpath: str
    stem_relpaths: dict[str, str] = Field(default_factory=dict)
    slices: list[PhraseSlice] = Field(default_factory=list)
    note_index: NoteIndex
    lyrics_summary: LyricsAlignmentSummary | None = None
    score_renders: ScoreRenderArtifacts | None = None
    ai_report: AIReviewReport | None = None


class TrackRemakeEntry(BaseModel):
    track_id: str
    route: TrackRoute
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reason: str = ""
    gm_program: int = Field(default=0, ge=0, le=127)
    is_drum: bool = False
    soundfont_id: str = "musescore_general"
    synth_backend: SynthBackend | None = None
    synth_preset: str | None = None
    source_stem_relpath: str | None = None
    midi_relpath: str | None = None
    rendered_relpath: str | None = None
    gain_db: float = Field(default=0.0, ge=-24.0, le=12.0)
    eq_preset: str = "flat"
    muted: bool = False


class TrackRemakePlan(BaseModel):
    sample_rate: int = 44100
    target_lufs: float = -14.0
    output_format: RemakeOutputFormat = RemakeOutputFormat.FLAC
    tracks: list[TrackRemakeEntry] = Field(default_factory=list)


class TrackOverride(BaseModel):
    track_id: str
    route: TrackRoute | None = None
    gm_program: int | None = Field(default=None, ge=0, le=127)
    synth_backend: SynthBackend | None = None
    gain_db: float | None = Field(default=None, ge=-24.0, le=12.0)
    eq_preset: str | None = None
    muted: bool | None = None


class RemakeOverrideRequest(BaseModel):
    """Fast Stage 7 re-mix payload allowing per-track routing/gain/EQ overrides."""

    output_format: RemakeOutputFormat | None = None
    target_lufs: float | None = Field(default=None, ge=-24.0, le=-6.0)
    tracks: list[TrackOverride] = Field(default_factory=list)


class StageRecord(BaseModel):
    stage: int = Field(ge=1, le=7)
    name: str
    status: str = "pending"  # pending | running | done | failed | skipped
    started_at: str | None = None
    finished_at: str | None = None
    duration_sec: float | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class JobManifest(BaseModel):
    """Complete job state persisted both in SQLite and manifest.json."""

    job_id: str
    filename: str
    status: JobStatus
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    current_stage: int = Field(default=0, ge=0, le=7)
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    retry_round: int = Field(default=0, ge=0)
    config: JobConfig
    stages: dict[str, StageRecord] = Field(default_factory=dict)
    ai_reports: list[AIReviewReport] = Field(default_factory=list)
    remake_plan: TrackRemakePlan | None = None
    exports: dict[str, str] = Field(default_factory=dict)
    remake_output_relpath: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None


class JobSummary(BaseModel):
    job_id: str
    filename: str
    status: JobStatus
    current_stage: int
    progress: float
    retry_round: int
    review_policy: ReviewPolicy
    created_at: str
    updated_at: str
    error_message: str | None = None


class AdapterHealth(BaseModel):
    name: str
    stage: int
    available: bool
    license_spdx: str
    isolation_mode: IsolationMode
    detail: str = ""
    version: str | None = None


class SystemCapabilities(BaseModel):
    gpu_available: bool
    gpu_name: str | None = None
    ai_providers: dict[str, bool] = Field(default_factory=dict)
    ai_provider_models: dict[str, str] = Field(default_factory=dict)
    available_soundfonts: list[str] = Field(default_factory=list)
    adapters: list[AdapterHealth] = Field(default_factory=list)


class JobEvent(BaseModel):
    job_id: str
    event_type: str  # status | progress | stage_done | review_ready | warning | error | completed
    status: JobStatus
    stage: int
    progress: float
    message: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)
    data: dict[str, Any] = Field(default_factory=dict)
