"""Non-invasive engine adapter base classes and shared context."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from musica.config import Settings
from musica.domain.enums import ErrorCode, IsolationMode
from musica.domain.models import AdapterHealth, JobManifest
from musica.orchestrator.runner import SubprocessRunner


class PipelineError(RuntimeError):
    """Structured pipeline exception carrying a machine-readable ErrorCode."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class AdapterResult(BaseModel):
    success: bool = True
    artifacts: dict[str, str] = Field(default_factory=dict)  # logical_name -> job-relative path
    metrics: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error_code: ErrorCode | None = None
    error_message: str | None = None


@dataclass
class StageContext:
    job_id: str
    job_dir: Path
    manifest: JobManifest
    settings: Settings
    runner: SubprocessRunner
    round: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def relpath(self, path: Path) -> str:
        return path.resolve().relative_to(self.job_dir.resolve()).as_posix()

    def abspath(self, rel: str) -> Path:
        target = (self.job_dir / rel).resolve()
        root = self.job_dir.resolve()
        if not target.is_relative_to(root):
            raise PipelineError(ErrorCode.INVALID_STATE, f"Unsafe path outside workspace: {rel}")
        return target


class BaseAdapter(ABC):
    """Non-invasive wrapper contract for every external open-source engine."""

    name: str
    stage: int
    license_spdx: str
    isolation_mode: IsolationMode

    @abstractmethod
    def healthcheck(self, settings: Settings) -> AdapterHealth:
        """Probe binary/venv/API readiness without modifying external state."""

    @abstractmethod
    async def execute(self, ctx: StageContext) -> AdapterResult:
        """Run the wrapped engine on files inside ctx.job_dir."""
