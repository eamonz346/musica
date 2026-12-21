"""Stage 2 Adapter: Meta Demucs v4 (MIT) non-invasive source separation."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from musica.adapters.base import AdapterResult, BaseAdapter, PipelineError, StageContext
from musica.config import Settings
from musica.domain.enums import ErrorCode, IsolationMode
from musica.domain.models import AdapterHealth


def _find_demucs_cmd(settings: Settings) -> list[str] | None:
    # Do NOT .resolve() the python symlink itself, or Python will ignore pyvenv.cfg!
    worker_py = settings.workers_dir.resolve() / "ml_demucs/.venv/bin/python"
    if worker_py.exists():
        return [str(worker_py), "-m", "demucs"]
    demucs_bin = shutil.which("demucs")
    if demucs_bin:
        return [demucs_bin]
    return None


def _compute_stems_meta(stem_paths: dict[str, Path]) -> dict[str, dict[str, float | bool]]:
    meta: dict[str, dict[str, float | bool]] = {}
    for name, path in stem_paths.items():
        y, sr = sf.read(str(path), dtype="float32")
        rms = float(np.sqrt(np.mean(y**2))) if len(y) else 0.0
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        meta[name] = {
            "sample_rate": float(sr),
            "rms_db": round(float(20.0 * np.log10(max(rms, 1e-9))), 2),
            "peak_db": round(float(20.0 * np.log10(max(peak, 1e-9))), 2),
            "active": rms > 1e-4,
        }
    return meta


class DemucsAdapter(BaseAdapter):
    name = "meta_demucs_v4"
    stage = 2
    license_spdx = "MIT"
    isolation_mode = IsolationMode.ISOLATED_VENV

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        if settings.ml_worker_url:
            return AdapterHealth(
                name=self.name,
                stage=self.stage,
                available=True,
                license_spdx=self.license_spdx,
                isolation_mode=IsolationMode.REMOTE_HTTP_WORKER,
                detail=f"Remote ML worker: {settings.ml_worker_url}",
            )
        cmd = _find_demucs_cmd(settings)
        return AdapterHealth(
            name=self.name,
            stage=self.stage,
            available=cmd is not None,
            license_spdx=self.license_spdx,
            isolation_mode=self.isolation_mode,
            detail=" ".join(cmd) if cmd else "Demucs not found (run scripts/setup_workers.sh)",
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        norm_rel = ctx.manifest.stages["1"].artifacts["normalized_audio"]
        norm_path = ctx.abspath(norm_rel)
        model_name = ctx.manifest.config.separation_model.value
        stems_dir = ctx.job_dir / "02_stems"
        stems_dir.mkdir(parents=True, exist_ok=True)

        if ctx.settings.ml_worker_url:
            async with httpx.AsyncClient(timeout=ctx.settings.subprocess_timeout_sec) as client:
                resp = await client.post(
                    f"{ctx.settings.ml_worker_url.rstrip('/')}/separate",
                    json={
                        "job_id": ctx.job_id,
                        "input_audio": str(norm_path),
                        "output_dir": str(stems_dir),
                        "model": model_name,
                    },
                )
            if resp.status_code != 200:
                raise PipelineError(
                    ErrorCode.ENGINE_FAILED, f"ML Worker Demucs 失败: {resp.text[:400]}"
                )
            payload = resp.json()
            stem_files = {k: Path(v) for k, v in payload["stems"].items()}
        else:
            base_cmd = _find_demucs_cmd(ctx.settings)
            if base_cmd is None:
                raise PipelineError(
                    ErrorCode.ENGINE_NOT_INSTALLED,
                    "未检测到 Demucs v4，请运行 scripts/setup_workers.sh 或使用 Docker Compose 部署",
                )
            tmp_out = stems_dir / "_demucs_raw"
            cmd = [
                *base_cmd,
                "-n",
                model_name,
                "-o",
                str(tmp_out),
                str(norm_path),
            ]
            await ctx.runner.run(
                cmd,
                job_id=ctx.job_id,
                log_path=ctx.job_dir / "logs/s2_demucs.log",
                use_gpu=True,
            )
            nested_dir = tmp_out / model_name / norm_path.stem
            if not nested_dir.exists():
                raise PipelineError(ErrorCode.ENGINE_FAILED, f"Demucs 输出目录不存在: {nested_dir}")
            stem_files = {}
            for wav in sorted(nested_dir.glob("*.wav")):
                dst = stems_dir / wav.name
                shutil.move(str(wav), str(dst))
                stem_files[wav.stem] = dst
            shutil.rmtree(tmp_out, ignore_errors=True)

        meta = await asyncio.to_thread(_compute_stems_meta, stem_files)
        meta_path = stems_dir / "stems_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        artifacts = {name: ctx.relpath(path) for name, path in stem_files.items()}
        artifacts["stems_meta"] = ctx.relpath(meta_path)
        return AdapterResult(
            success=True,
            artifacts=artifacts,
            metrics={
                "model": model_name,
                "stem_count": len(stem_files),
                "active_stems": [k for k, v in meta.items() if v["active"]],
            },
        )
