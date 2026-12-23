"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Musica backend orchestrator."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Musica Orchestrator v2.0"
    data_dir: Path = Field(default=Path("data"), alias="MUSICA_DATA_DIR")
    workers_dir: Path = Field(default=Path("../workers"), alias="MUSICA_WORKERS_DIR")
    soundfont_dir: Path = Field(default=Path("../assets/soundfonts"), alias="MUSICA_SOUNDFONT_DIR")
    sfz_dir: Path = Field(default=Path("../assets/sfz"), alias="MUSICA_SFZ_DIR")
    presets_dir: Path = Field(default=Path("../assets/presets"), alias="MUSICA_PRESETS_DIR")
    rvc_models_dir: Path = Field(default=Path("../assets/rvc_models"), alias="MUSICA_RVC_MODELS_DIR")
    vc_references_dir: Path = Field(
        default=Path("../assets/vc_references"), alias="MUSICA_VC_REFERENCES_DIR"
    )
    vst3_dir: Path = Field(default=Path("/usr/lib/vst3"), alias="MUSICA_VST3_DIR")

    gpu_slots: int = Field(default=1, ge=1, alias="MUSICA_GPU_SLOTS")
    max_upload_mb: int = Field(default=200, ge=1, alias="MUSICA_MAX_UPLOAD_MB")
    subprocess_timeout_sec: int = Field(default=900, ge=10, alias="MUSICA_SUBPROCESS_TIMEOUT_SEC")
    whisper_model: str = Field(default="small", alias="MUSICA_WHISPER_MODEL")
    whisper_device: str = Field(default="auto", alias="MUSICA_WHISPER_DEVICE")

    # Stage 5 & Stage 7 AI providers (Gemini XOR gpt6.3a) — no default base URLs
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_base_url: str | None = Field(default=None, alias="GEMINI_BASE_URL")
    gemini_model: str | None = Field(default=None, alias="GEMINI_MODEL")

    gpt63a_api_key: str | None = Field(default=None, alias="GPT63A_API_KEY")
    gpt63a_base_url: str | None = Field(default=None, alias="GPT63A_BASE_URL")
    gpt63a_model: str | None = Field(default=None, alias="GPT63A_MODEL")

    # Optional remote HTTP worker URLs (for Docker Compose isolated containers)
    ml_worker_url: str | None = Field(default=None, alias="MUSICA_ML_WORKER_URL")
    gpl_worker_url: str | None = Field(default=None, alias="MUSICA_GPL_WORKER_URL")

    # CORS origins for frontend dev/prod
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173", "*"]
    )

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "musica.db"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
