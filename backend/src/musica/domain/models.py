"""Job, Stage, Capability, and v2.0 Stylized Multi-Version Remake domain models."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from musica.domain.enums import (
    EngravingProfile,
    ExportFormat,
    HumanizeStyle,
    IsolationMode,
    JobStatus,
    MaxRetryExhaustedAction,
    MultiTrackEngine,
    RemakeOutputFormat,
    RemakeVersionStatus,
    ReverbPreset,
    ReviewPolicy,
    SeparationModel,
    SynthBackend,
    TimbreMode,
    TrackRoute,
    VocalEngine,
)
from musica.domain.patch import AIReviewReport, NoteIndex


def utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


class RemakeConfig(BaseModel):
    """Initial v1 Remake configuration stored on JobConfig."""

    enabled: bool = True
    version_name: str = Field(default="v1 · 风格重制初版", max_length=120)
    timbre_mode: TimbreMode = TimbreMode.MANUAL
    style_prompt: str = Field(default="", max_length=1000)
    ai_provider: Literal["gemini", "gpt63a"] | None = None
    vocal_engine: VocalEngine = VocalEngine.SEED_VC
    vocal_model_or_ref: str | None = None
    transpose_semitones: int = Field(default=0, ge=-12, le=12)
    bpm_scale: float = Field(default=1.0, ge=0.85, le=1.25)
    humanize_style: HumanizeStyle = HumanizeStyle.NATURAL
    output_format: RemakeOutputFormat = RemakeOutputFormat.FLAC
    target_lufs: float = Field(default=-14.0, ge=-24.0, le=-6.0)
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

    @field_validator("export_formats", mode="before")
    @classmethod
    def drop_retired_export_formats(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [item for item in value if item != "ustx"]
        return value

    @model_validator(mode="after")
    def validate_xor_policy(self) -> JobConfig:
        if self.review_policy not in set(ReviewPolicy):
            raise ValueError(f"Unsupported review policy: {self.review_policy}")
        if (
            self.remake.enabled
            and self.remake.timbre_mode in (TimbreMode.AI_AUTO, TimbreMode.AI_DRAFT_THEN_HUMAN)
            and self.remake.ai_provider not in (None, "gemini", "gpt63a")
        ):
            raise ValueError(f"Unsupported remake AI provider: {self.remake.ai_provider}")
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


class VocalVCParams(BaseModel):
    """Singing Voice Conversion parameters for RVC v2 / Seed-VC."""

    f0_up_key: int = Field(default=0, ge=-24, le=24)
    formant_shift: float = Field(default=0.0, ge=-2.0, le=2.0)
    index_rate: float = Field(default=0.75, ge=0.0, le=1.0)
    protect: float = Field(default=0.33, ge=0.0, le=0.5)
    diffusion_steps: int = Field(default=25, ge=4, le=50)


def _normalize_legacy_track_route(value: Any) -> Any:
    if value == "original_stem_fallback":
        return TrackRoute.MANUAL_ORIGINAL.value
    if value in ("svs_singer", "svs_diffsinger"):
        return TrackRoute.VOCAL_SEED_VC.value
    return value


class TrackArrangementEntry(BaseModel):
    """v2.0 per-track timbre, voice conversion, spatial pan, reverb, EQ, and gain specification."""

    track_id: str
    route: TrackRoute

    @field_validator("route", mode="before")
    @classmethod
    def normalize_route(cls, value: Any) -> Any:
        return _normalize_legacy_track_route(value)
    reason: str = ""
    keep_original_stem: bool = False
    gm_program: int = Field(default=0, ge=0, le=127)
    is_drum: bool = False
    soundfont_id: str = "musescore_general"
    synth_backend: SynthBackend | None = None
    synth_preset: str | None = None
    vocal_model_or_ref: str | None = None
    vc_params: VocalVCParams = Field(default_factory=VocalVCParams)
    source_stem_relpath: str | None = None
    midi_relpath: str | None = None
    rendered_relpath: str | None = None
    gain_db: float = Field(default=0.0, ge=-24.0, le=12.0)
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    reverb_preset: ReverbPreset = ReverbPreset.ROOM
    reverb_mix: float = Field(default=0.18, ge=0.0, le=0.85)
    eq_preset: str = "flat"
    muted: bool = False


class RemakeArrangementPlan(BaseModel):
    """v2.0 complete stylized arrangement plan stored per remake version."""

    version_name: str = Field(default="v1 · 风格重制版", max_length=120)
    style_prompt: str = Field(default="", max_length=1000)
    rationale: str = ""
    timbre_mode: TimbreMode = TimbreMode.MANUAL
    ai_provider: Literal["gemini", "gpt63a"] | None = None
    vocal_engine: VocalEngine = VocalEngine.SEED_VC
    vocal_model_or_ref: str | None = None
    transpose_semitones: int = Field(default=0, ge=-12, le=12)
    bpm_scale: float = Field(default=1.0, ge=0.85, le=1.25)
    humanize_style: HumanizeStyle = HumanizeStyle.NATURAL
    sample_rate: int = 44100
    target_lufs: float = Field(default=-14.0, ge=-24.0, le=-6.0)
    output_format: RemakeOutputFormat = RemakeOutputFormat.FLAC
    tracks: list[TrackArrangementEntry] = Field(default_factory=list)


class RemakeVersionRecord(BaseModel):
    """Persistent multi-version remake record mirroring SQLite remake_versions table."""

    version_id: str
    job_id: str
    version_name: str
    timbre_mode: TimbreMode
    vocal_engine: VocalEngine
    vocal_model_or_ref: str | None = None
    style_prompt: str = ""
    ai_provider: Literal["gemini", "gpt63a"] | None = None
    transpose_semitones: int = 0
    bpm_scale: float = 1.0
    humanize_style: HumanizeStyle = HumanizeStyle.NATURAL
    arrangement_plan: RemakeArrangementPlan
    output_format: RemakeOutputFormat = RemakeOutputFormat.FLAC
    output_relpath: str | None = None
    measured_lufs: float | None = None
    status: RemakeVersionStatus = RemakeVersionStatus.DRAFT
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class AIRemakeSuggestRequest(BaseModel):
    """Request external AI (Gemini XOR GPT) to craft a RemakeArrangementPlan from TimbreCatalog."""

    ai_provider: Literal["gemini", "gpt63a"]
    style_prompt: str = Field(min_length=1, max_length=1000)
    version_name: str | None = Field(default=None, max_length=120)
    preferred_vocal_engine: VocalEngine | None = None
    output_format: RemakeOutputFormat = RemakeOutputFormat.FLAC


class CreateRemakeVersionRequest(BaseModel):
    """Create a new Stage 7 remake version (manual, AI auto, or AI draft then human)."""

    version_name: str = Field(default="新风格版本", max_length=120)
    timbre_mode: TimbreMode = TimbreMode.MANUAL
    style_prompt: str = Field(default="", max_length=1000)
    ai_provider: Literal["gemini", "gpt63a"] | None = None
    arrangement_plan: RemakeArrangementPlan | None = None
    auto_render: bool = True


class UpdateRemakeVersionRequest(BaseModel):
    """Update a DRAFT (or re-render an existing) remake version's arrangement plan and render."""

    version_name: str | None = Field(default=None, max_length=120)
    arrangement_plan: RemakeArrangementPlan
    trigger_render: bool = True


class TrackOverride(BaseModel):
    track_id: str
    route: TrackRoute | None = None

    @field_validator("route", mode="before")
    @classmethod
    def normalize_route(cls, value: Any) -> Any:
        return _normalize_legacy_track_route(value)
    keep_original_stem: bool | None = None
    gm_program: int | None = Field(default=None, ge=0, le=127)
    soundfont_id: str | None = None
    synth_backend: SynthBackend | None = None
    synth_preset: str | None = None
    vocal_model_or_ref: str | None = None
    vc_params: VocalVCParams | None = None
    gain_db: float | None = Field(default=None, ge=-24.0, le=12.0)
    pan: float | None = Field(default=None, ge=-1.0, le=1.0)
    reverb_preset: ReverbPreset | None = None
    reverb_mix: float | None = Field(default=None, ge=0.0, le=0.85)
    eq_preset: str | None = None
    muted: bool | None = None


class TrackTimbreUpdateRequest(BaseModel):
    """Persist default per-track timbre preferences on manifest and sync exported MIDI."""

    tracks: list[TrackOverride] = Field(default_factory=list)


class MidiPreviewRequest(BaseModel):
    """Render fast preview (15s snippet or full score MIDI verification) with selected arrangement."""

    arrangement_plan: RemakeArrangementPlan | None = None
    tracks: list[TrackOverride] = Field(default_factory=list)
    solo_track_id: str | None = None
    max_duration_sec: float | None = Field(default=16.0, ge=3.0, le=300.0)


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
    track_timbres: dict[str, TrackOverride] = Field(default_factory=dict)
    custom_vocal_relpath: str | None = None
    active_remake_version_id: str | None = None
    remake_plan: RemakeArrangementPlan | None = None
    exports: dict[str, str] = Field(default_factory=dict)

    @field_validator("exports", mode="before")
    @classmethod
    def drop_retired_exports(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: v for k, v in value.items() if k != "ustx"}
        return value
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
    rvc_available: bool = False
    seed_vc_available: bool = False
    adapters: list[AdapterHealth] = Field(default_factory=list)


class JobEvent(BaseModel):
    job_id: str
    event_type: str  # status | progress | stage_done | review_ready | remake_version | warning | error | completed
    status: JobStatus
    stage: int
    progress: float
    message: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)
    data: dict[str, Any] = Field(default_factory=dict)
