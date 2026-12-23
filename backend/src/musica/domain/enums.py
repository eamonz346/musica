"""Core enumerations enforcing pipeline states, XOR review policy, v2.0 remake modes, and isolation boundaries."""

from __future__ import annotations

from enum import StrEnum


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    PREPROCESSING = "PREPROCESSING"
    SEPARATING = "SEPARATING"
    TRANSCRIBING = "TRANSCRIBING"
    POST_PROCESSING = "POST_PROCESSING"
    REVIEW_AI = "REVIEW_AI"
    REVIEW_HUMAN_PENDING = "REVIEW_HUMAN_PENDING"
    PATCHING = "PATCHING"
    EXPORT_AND_REMAKE = "EXPORT_AND_REMAKE"
    REMAKING = "REMAKING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ReviewPolicy(StrEnum):
    """Strictly 5 legal review policies; dual-AI parallel execution is impossible by design."""

    AI_GEMINI_ONLY = "ai_gemini_only"
    AI_GPT63A_ONLY = "ai_gpt63a_only"
    HUMAN_ONLY = "human_only"
    GEMINI_THEN_HUMAN = "gemini_then_human"
    GPT63A_THEN_HUMAN = "gpt63a_then_human"

    @property
    def ai_provider(self) -> str | None:
        if self in (ReviewPolicy.AI_GEMINI_ONLY, ReviewPolicy.GEMINI_THEN_HUMAN):
            return "gemini"
        if self in (ReviewPolicy.AI_GPT63A_ONLY, ReviewPolicy.GPT63A_THEN_HUMAN):
            return "gpt63a"
        return None

    @property
    def includes_human(self) -> bool:
        return self in (
            ReviewPolicy.HUMAN_ONLY,
            ReviewPolicy.GEMINI_THEN_HUMAN,
            ReviewPolicy.GPT63A_THEN_HUMAN,
        )


class MaxRetryExhaustedAction(StrEnum):
    FALLBACK_TO_HUMAN = "fallback_to_human"
    FORCE_PASS_WITH_WARNING = "force_pass_with_warning"


class SeparationModel(StrEnum):
    HTDEMUCS_4S = "htdemucs"
    HTDEMUCS_6S = "htdemucs_6s"


class MultiTrackEngine(StrEnum):
    MR_MT3 = "mr_mt3"
    OMNIZART = "omnizart"


class ExportFormat(StrEnum):
    MUSICXML = "musicxml"
    MIDI = "midi"
    PDF = "pdf"
    SVG = "svg"
    MSCZ = "mscz"
    JIANPU_PDF = "jianpu_pdf"
    JIANPU_SVG = "jianpu_svg"


class EngravingProfile(StrEnum):
    """Switchable notation detail level: clean publication Lead Sheet vs detailed transcription."""

    CLEAN = "clean"
    DETAILED = "detailed"


class RemakeOutputFormat(StrEnum):
    WAV = "wav"
    FLAC = "flac"
    MP3 = "mp3"


class TimbreMode(StrEnum):
    """v2.0 Stage 7 timbre & voice arrangement mode."""

    MANUAL = "manual"
    AI_AUTO = "ai_auto"
    AI_DRAFT_THEN_HUMAN = "ai_draft_then_human"


class VocalEngine(StrEnum):
    """v2.0 vocal remake engine (replaces DiffSinger SVS)."""

    RVC_V2 = "rvc_v2"
    SEED_VC = "seed_vc"
    INSTRUMENT_LEAD = "instrument_lead"
    MANUAL_ORIGINAL = "manual_original"


class HumanizeStyle(StrEnum):
    """v2.0 stylized MIDI performance humanization presets."""

    NATURAL = "natural"
    LOFI_SWING = "lofi_swing"
    TIGHT_GROOVE = "tight_groove"
    EXPRESSIVE_BALLAD = "expressive_ballad"


class ReverbPreset(StrEnum):
    """v2.0 per-track stereo impulse-response convolution reverb spaces."""

    DRY = "dry"
    ROOM = "room"
    PLATE = "plate"
    HALL = "hall"
    LOFI_AMBIENT = "lofi_ambient"


class RemakeVersionStatus(StrEnum):
    """Independent lifecycle state for each row in remake_versions."""

    DRAFT = "DRAFT"
    RENDERING = "RENDERING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class TrackRoute(StrEnum):
    SYNTH_ENGINE = "synth_engine"
    FLUIDSYNTH = "fluidsynth"
    VOCAL_RVC = "vocal_rvc"
    VOCAL_SEED_VC = "vocal_seed_vc"
    MANUAL_ORIGINAL = "manual_original"


class SynthBackend(StrEnum):
    SFIZZ = "sfizz"
    SURGE_XT = "surge_xt"
    DEXED = "dexed"


class IsolationMode(StrEnum):
    IN_PROCESS = "in_process"
    CLI_SUBPROCESS = "cli_subprocess"
    ISOLATED_VENV = "isolated_venv"
    REMOTE_HTTP_WORKER = "remote_http_worker"
    REMOTE_API = "remote_api"


class ReviewVerdict(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"


class ErrorCode(StrEnum):
    INVALID_AUDIO = "ERR_INVALID_AUDIO"
    INVALID_REVIEW_POLICY = "ERR_INVALID_REVIEW_POLICY"
    ENGINE_NOT_INSTALLED = "ERR_ENGINE_NOT_INSTALLED"
    ENGINE_FAILED = "ERR_ENGINE_FAILED"
    ENGINE_TIMEOUT = "ERR_ENGINE_TIMEOUT"
    GPU_OOM = "ERR_GPU_OOM"
    AI_PROVIDER_UNCONFIGURED = "ERR_AI_PROVIDER_UNCONFIGURED"
    AI_PROVIDER_FAILED = "ERR_AI_PROVIDER_FAILED"
    AI_ARRANGEMENT_INVALID = "ERR_AI_ARRANGEMENT_INVALID"
    PATCH_APPLY_FAILED = "ERR_PATCH_APPLY_FAILED"
    VERSION_NOT_FOUND = "ERR_VERSION_NOT_FOUND"
    JOB_CANCELLED = "ERR_JOB_CANCELLED"
    INVALID_STATE = "ERR_INVALID_STATE"
