"""Hardened subprocess runner with process-group cleanup, log streaming, and GPU semaphore."""

from __future__ import annotations

import asyncio
import os
import signal
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from musica.domain.enums import ErrorCode

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@dataclass
class RunOutput:
    returncode: int
    stdout_tail: str
    stderr_tail: str
    log_path: Path


class SubprocessRunner:
    """Executes external OSS binaries & isolated workers cleanly without shell=True."""

    def __init__(self, gpu_slots: int = 1, default_timeout_sec: int = 900) -> None:
        self._gpu_sem = asyncio.Semaphore(gpu_slots)
        self._default_timeout_sec = default_timeout_sec
        self._active_procs: dict[str, set[asyncio.subprocess.Process]] = {}

    @asynccontextmanager
    async def gpu_slot(self) -> AsyncIterator[None]:
        async with self._gpu_sem:
            yield

    async def cancel_job_processes(self, job_id: str) -> None:
        procs = list(self._active_procs.get(job_id, ()))
        for proc in procs:
            await self._terminate_group(proc)

    @staticmethod
    async def _terminate_group(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except TimeoutError:
            with suppress(ProcessLookupError):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            await proc.wait()

    async def run(
        self,
        cmd: list[str],
        *,
        job_id: str,
        log_path: Path,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        use_gpu: bool = False,
    ) -> RunOutput:
        from musica.adapters.base import PipelineError

        log_path.parent.mkdir(parents=True, exist_ok=True)
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)

        effective_timeout = timeout_sec or self._default_timeout_sec

        async def _exec() -> RunOutput:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(cwd) if cwd else None,
                env=merged_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            self._active_procs.setdefault(job_id, set()).add(proc)
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=effective_timeout
                )
            except TimeoutError as exc:
                await self._terminate_group(proc)
                raise PipelineError(
                    ErrorCode.ENGINE_TIMEOUT,
                    f"Command timed out after {effective_timeout}s: {cmd[0]}",
                ) from exc
            except asyncio.CancelledError:
                await self._terminate_group(proc)
                raise
            finally:
                if job_id in self._active_procs:
                    self._active_procs[job_id].discard(proc)
                    if not self._active_procs[job_id]:
                        self._active_procs.pop(job_id, None)

            stdout_text = stdout_b.decode("utf-8", errors="replace")
            stderr_text = stderr_b.decode("utf-8", errors="replace")
            log_path.write_text(
                f"$ {' '.join(cmd)}\n\n--- STDOUT ---\n{stdout_text}\n--- STDERR ---\n{stderr_text}\n",
                encoding="utf-8",
            )
            rc = proc.returncode if proc.returncode is not None else -1
            if rc != 0:
                lower = stderr_text.lower()
                if "out of memory" in lower or "cuda out of memory" in lower:
                    raise PipelineError(
                        ErrorCode.GPU_OOM, f"GPU OOM running {cmd[0]}: {stderr_text[-400:]}"
                    )
                raise PipelineError(
                    ErrorCode.ENGINE_FAILED,
                    f"Command {cmd[0]} failed (exit {rc}): {stderr_text[-400:] or stdout_text[-400:]}",
                )
            return RunOutput(
                returncode=rc,
                stdout_tail=stdout_text[-1000:],
                stderr_tail=stderr_text[-1000:],
                log_path=log_path,
            )

        if use_gpu:
            async with self.gpu_slot():
                return await _exec()
        return await _exec()
