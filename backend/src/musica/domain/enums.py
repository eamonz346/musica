"""Core enumerations enforcing pipeline states, XOR review policy, and isolation boundaries."""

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


class TrackRoute(StrEnum):
    FLUIDSYNTH = "fluidsynth"
    SYNTH_ENGINE = "synth_engine"
    ORIGINAL_STEM_FALLBACK = "original_stem_fallback"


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
    PATCH_APPLY_FAILED = "ERR_PATCH_APPLY_FAILED"
    JOB_CANCELLED = "ERR_JOB_CANCELLED"
    INVALID_STATE = "ERR_INVALID_STATE"
