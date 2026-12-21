"""7-stage Pipeline Orchestrator with XOR review routing, Max Retry=2 loop, and fast Stage 7 remix."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from musica.adapters.base import AdapterResult, PipelineError, StageContext
from musica.adapters.s4_theory import (
    _clean_and_merge_midis,
    _render_piano_roll_png,
    _write_midi_and_musicxml,
    apply_score_patch,
    find_musescore_bin,
    parse_musicxml_to_note_index_sync,
    render_lilypond_previews_sync,
)
from musica.config import Settings
from musica.db.repository import JobRepository
from musica.domain.engraver import detect_chords_from_audio_or_notes
from musica.domain.enums import EngravingProfile, ErrorCode, JobStatus, ReviewVerdict
from musica.domain.lyrics import (
    ASRTranscript,
    align_lyrics_to_notes,
    format_lyric_preview,
    parse_reference_lyrics,
    reconcile_asr_with_reference,
)
from musica.domain.models import (
    BeatGrid,
    JobConfig,
    JobEvent,
    JobManifest,
    RemakeOverrideRequest,
    ReviewPackage,
    StageRecord,
    TrackRemakePlan,
    utc_now_iso,
)
from musica.domain.patch import (
    AIReviewReport,
    HumanReviewSubmission,
    NoteIndex,
    ReEngraveRequest,
    ScorePatch,
    SetKeySignatureOp,
)
from musica.orchestrator.events import EventBus
from musica.orchestrator.router import RemakeRouter, ReviewRouter
from musica.orchestrator.runner import SubprocessRunner

if TYPE_CHECKING:
    from musica.adapters.registry import AdapterRegistry

_STAGE_NAMES: dict[int, str] = {
    1: "音频预处理与节拍切片",
    2: "前置音源分离 (Demucs v4)",
    3: "分轨定向扒谱",
    4: "乐理清洗、量化与校验封装",
    5: "校验闭环 (三选一 / 人机三选二)",
    6: "成品曲谱导出 (五线谱 / 简谱)",
    7: "混合音频重制与 -14 LUFS 自动混音",
}


class PipelineOrchestrator:
    """Drives the 7-stage transcription and hybrid remake state machine."""

    def __init__(
        self,
        settings: Settings,
        repo: JobRepository,
        events: EventBus,
        registry: AdapterRegistry,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.events = events
        self.registry = registry
        self.runner = SubprocessRunner(
            gpu_slots=settings.gpu_slots,
            default_timeout_sec=settings.subprocess_timeout_sec,
        )
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def _init_stages(self) -> dict[str, StageRecord]:
        return {
            str(num): StageRecord(stage=num, name=name)
            for num, name in _STAGE_NAMES.items()
        }

    async def _emit(
        self,
        manifest: JobManifest,
        event_type: str,
        message: str = "",
        data: dict[str, object] | None = None,
    ) -> None:
        self.repo.save(manifest)
        await self.events.publish(
            JobEvent(
                job_id=manifest.job_id,
                event_type=event_type,
                status=manifest.status,
                stage=manifest.current_stage,
                progress=manifest.progress,
                message=message,
                data=data or {},
            )
        )

    async def create_job(
        self,
        *,
        filename: str,
        audio_bytes: bytes,
        config: JobConfig,
    ) -> JobManifest:
        ReviewRouter.validate_policy(config.review_policy)

        # Validate AI provider availability upfront
        provider = ReviewRouter.ai_provider_for(config.review_policy)
        if provider:
            caps = self.registry.system_capabilities(self.settings)
            if not caps.ai_providers.get(provider, False):
                label = "Gemini" if provider == "gemini" else "GPT"
                raise PipelineError(
                    ErrorCode.AI_PROVIDER_UNCONFIGURED,
                    f"所选校验策略需要 {label}，请先在「AI 模型配置」中填写 Base URL、API Key，执行冒烟测试并选择模型",
                )

        job_id = uuid.uuid4().hex[:12]
        jdir = self.repo.job_dir(job_id)
        input_dir = jdir / "00_input"
        input_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename).suffix.lower() or ".wav"
        if suffix not in {".wav", ".flac", ".mp3", ".ogg", ".m4a"}:
            raise PipelineError(
                ErrorCode.INVALID_AUDIO, f"不支持的音频格式: {suffix}（仅支持 WAV/FLAC/MP3/OGG/M4A）"
            )
        (input_dir / f"original{suffix}").write_bytes(audio_bytes)
        (jdir / "job_config.json").write_text(config.model_dump_json(indent=2), encoding="utf-8")

        manifest = JobManifest(
            job_id=job_id,
            filename=filename,
            status=JobStatus.QUEUED,
            current_stage=0,
            progress=0.0,
            retry_round=0,
            config=config,
            stages=self._init_stages(),
        )
        await self._emit(manifest, "status", f"任务已创建：{filename}")
        self._schedule(job_id, start_stage=1)
        return manifest

    def _schedule(self, job_id: str, *, start_stage: int, remake_only: bool = False) -> None:
        existing = self._tasks.get(job_id)
        if existing and not existing.done():
            return

        async def _runner() -> None:
            try:
                if remake_only:
                    await self._run_remake_only(job_id)
                else:
                    await self._run_pipeline(job_id, start_stage=start_stage)
            except asyncio.CancelledError:
                manifest = self.repo.get(job_id)
                if manifest and manifest.status != JobStatus.CANCELLED:
                    manifest.status = JobStatus.CANCELLED
                    manifest.error_code = ErrorCode.JOB_CANCELLED.value
                    manifest.error_message = "任务已被用户取消"
                    await self._emit(manifest, "status", "任务已取消")
            except PipelineError as exc:
                manifest = self.repo.get(job_id)
                if manifest:
                    manifest.status = JobStatus.FAILED
                    manifest.error_code = exc.code.value
                    manifest.error_message = exc.message
                    st = manifest.stages.get(str(manifest.current_stage))
                    if st and st.status == "running":
                        st.status = "failed"
                        st.finished_at = utc_now_iso()
                        st.error = exc.message
                    await self._emit(manifest, "error", exc.message, {"code": exc.code.value})
            except Exception as exc:
                manifest = self.repo.get(job_id)
                if manifest:
                    manifest.status = JobStatus.FAILED
                    manifest.error_code = ErrorCode.ENGINE_FAILED.value
                    manifest.error_message = str(exc)
                    st = manifest.stages.get(str(manifest.current_stage))
                    if st and st.status == "running":
                        st.status = "failed"
                        st.finished_at = utc_now_iso()
                        st.error = str(exc)
                    await self._emit(manifest, "error", str(exc))
            finally:
                self._tasks.pop(job_id, None)

        self._tasks[job_id] = asyncio.create_task(_runner(), name=f"musica-job-{job_id}")

    def _make_ctx(self, manifest: JobManifest, **extra: object) -> StageContext:
        return StageContext(
            job_id=manifest.job_id,
            job_dir=self.repo.job_dir(manifest.job_id),
            manifest=manifest,
            settings=self.settings,
            runner=self.runner,
            round=manifest.retry_round,
            extra=dict(extra),
        )

    async def _run_stage(
        self,
        manifest: JobManifest,
        stage_num: int,
        job_status: JobStatus,
        progress_start: float,
        progress_end: float,
        **extra: object,
    ) -> AdapterResult:
        adapter = self.registry.get_stage_adapter(stage_num, self.settings)
        record = manifest.stages[str(stage_num)]
        record.status = "running"
        record.started_at = utc_now_iso()
        record.error = None
        record.warnings.clear()
        manifest.status = job_status
        manifest.current_stage = stage_num
        manifest.progress = progress_start
        await self._emit(manifest, "progress", f"开始阶段 {stage_num}：{record.name}")

        t0 = time.perf_counter()
        res = await adapter.execute(self._make_ctx(manifest, **extra))
        elapsed = round(time.perf_counter() - t0, 3)

        if not res.success:
            raise PipelineError(
                res.error_code or ErrorCode.ENGINE_FAILED,
                res.error_message or f"阶段 {stage_num} 执行失败",
            )

        record.status = "done"
        record.finished_at = utc_now_iso()
        record.duration_sec = elapsed
        record.artifacts.update(res.artifacts)
        record.metrics.update(res.metrics)
        record.warnings.extend(res.warnings)
        manifest.warnings.extend(res.warnings)
        manifest.progress = progress_end
        await self._emit(
            manifest,
            "stage_done",
            f"阶段 {stage_num} 完成（{elapsed:.1f}s）",
            {"stage": stage_num, "artifacts": res.artifacts},
        )
        return res

    async def _run_pipeline(self, job_id: str, *, start_stage: int) -> None:
        manifest = self.repo.get(job_id)
        if manifest is None:
            return

        if start_stage <= 1:
            await self._run_stage(manifest, 1, JobStatus.PREPROCESSING, 5.0, 15.0)
        if start_stage <= 2:
            await self._run_stage(manifest, 2, JobStatus.SEPARATING, 18.0, 35.0)
        if start_stage <= 3:
            await self._run_stage(manifest, 3, JobStatus.TRANSCRIBING, 38.0, 55.0)

        # Stage 4 <-> Stage 5 Review & Patch Loop (Max Retry = 2)
        if start_stage <= 5:
            next_stage = max(start_stage, 4)
            while True:
                if next_stage <= 4:
                    await self._run_stage(
                        manifest,
                        4,
                        JobStatus.POST_PROCESSING,
                        58.0,
                        68.0,
                        round=manifest.retry_round,
                    )

                # Stage 5: Review Policy Router (strict XOR)
                policy = manifest.config.review_policy
                provider = ReviewRouter.ai_provider_for(policy)
                s5_record = manifest.stages["5"]
                s5_record.status = "running"
                s5_record.started_at = s5_record.started_at or utc_now_iso()

                if provider is None:
                    # human_only
                    manifest.status = JobStatus.REVIEW_HUMAN_PENDING
                    manifest.current_stage = 5
                    manifest.progress = 72.0
                    await self._emit(
                        manifest,
                        "review_ready",
                        f"第 {manifest.retry_round} 轮乐谱草稿已就绪，等待人工审听签发",
                        {"round": manifest.retry_round},
                    )
                    return

                # Run selected single AI reviewer (Gemini XOR gpt6.3a)
                manifest.status = JobStatus.REVIEW_AI
                manifest.current_stage = 5
                manifest.progress = 72.0
                await self._emit(
                    manifest,
                    "progress",
                    f"第 {manifest.retry_round} 轮：正在执行 {provider} AI 音谱/乐理校验",
                )
                ai_res = await self.registry.get_stage_adapter(5, self.settings).execute(
                    self._make_ctx(manifest, provider=provider, round=manifest.retry_round)
                )
                if not ai_res.success:
                    raise PipelineError(
                        ai_res.error_code or ErrorCode.AI_PROVIDER_FAILED,
                        ai_res.error_message or "AI 校验失败",
                    )

                report_path = self.repo.job_dir(job_id) / ai_res.artifacts["ai_report"]
                report = AIReviewReport.model_validate(
                    json.loads(report_path.read_text(encoding="utf-8"))
                )
                manifest.ai_reports.append(report)
                s5_record.artifacts[f"ai_report_round_{manifest.retry_round}"] = ai_res.artifacts[
                    "ai_report"
                ]

                has_ops = bool(report.suggested_patch and report.suggested_patch.operations)
                decision = ReviewRouter.evaluate_ai_verdict(
                    policy=policy,
                    verdict=report.verdict,
                    retry_round=manifest.retry_round,
                    max_retry=manifest.config.max_retry,
                    on_exhausted=manifest.config.on_max_retry_exhausted,
                    has_patch_ops=has_ops,
                )
                if decision.warning:
                    manifest.warnings.append(decision.warning)

                if decision.next_action == "wait_human":
                    manifest.status = JobStatus.REVIEW_HUMAN_PENDING
                    manifest.progress = 76.0
                    await self._emit(
                        manifest,
                        "review_ready",
                        f"{provider} 初筛完成，等待人工在 Web 审听台终审签发",
                        {"round": manifest.retry_round, "ai_verdict": report.verdict.value},
                    )
                    return

                if decision.next_action == "retry_patch" and report.suggested_patch is not None:
                    # Persist applied patch and re-enter Stage 4
                    patch_dir = self.repo.job_dir(job_id) / f"05_review/round_{manifest.retry_round}"
                    patch_dir.mkdir(parents=True, exist_ok=True)
                    patch_file = patch_dir / "applied_patch.json"
                    patch_file.write_text(
                        report.suggested_patch.model_dump_json(indent=2), encoding="utf-8"
                    )
                    manifest.status = JobStatus.PATCHING
                    manifest.retry_round += 1
                    await self._emit(
                        manifest,
                        "progress",
                        f"AI 校验未通过，正在应用 {len(report.suggested_patch.operations)} 条修补指令并进入第 {manifest.retry_round} 轮重量化",
                    )
                    next_stage = 4
                    continue

                # Pass -> proceed to Stage 6 & 7
                s5_record.status = "done"
                s5_record.finished_at = utc_now_iso()
                s5_record.metrics["final_round"] = manifest.retry_round
                s5_record.metrics["verdict"] = report.verdict.value
                await self._emit(manifest, "stage_done", f"{provider} 校验通过，进入导出与重制")
                break

        await self._run_export_and_remake(manifest)

    async def _run_export_and_remake(self, manifest: JobManifest) -> None:
        """Execute Stage 6 (Score Export) and Stage 7 (Hybrid Remake) in parallel."""
        manifest.status = JobStatus.EXPORT_AND_REMAKE
        manifest.current_stage = 6
        manifest.progress = 82.0
        manifest.stages["6"].status = "running"
        manifest.stages["6"].started_at = utc_now_iso()
        if manifest.config.remake.enabled:
            manifest.stages["7"].status = "running"
            manifest.stages["7"].started_at = utc_now_iso()
        else:
            manifest.stages["7"].status = "skipped"
        await self._emit(manifest, "progress", "校验通过：并行执行阶段 6（曲谱导出）与阶段 7（混合音轨重制）")

        async def _exec_s6() -> AdapterResult:
            t0 = time.perf_counter()
            res = await self.registry.get_stage_adapter(6, self.settings).execute(
                self._make_ctx(manifest)
            )
            elapsed = round(time.perf_counter() - t0, 3)
            if not res.success:
                raise PipelineError(
                    res.error_code or ErrorCode.ENGINE_FAILED,
                    res.error_message or "阶段 6 曲谱导出失败",
                )
            st6 = manifest.stages["6"]
            st6.status = "done"
            st6.finished_at = utc_now_iso()
            st6.duration_sec = elapsed
            st6.artifacts.update(res.artifacts)
            st6.metrics.update(res.metrics)
            st6.warnings.extend(res.warnings)
            manifest.exports.update(res.artifacts)
            manifest.warnings.extend(res.warnings)
            return res

        async def _exec_s7() -> AdapterResult | None:
            if not manifest.config.remake.enabled:
                return None
            t0 = time.perf_counter()
            res = await self.registry.get_stage_adapter(7, self.settings).execute(
                self._make_ctx(manifest)
            )
            elapsed = round(time.perf_counter() - t0, 3)
            if not res.success:
                raise PipelineError(
                    res.error_code or ErrorCode.ENGINE_FAILED,
                    res.error_message or "阶段 7 混合音频重制失败",
                )
            st7 = manifest.stages["7"]
            st7.status = "done"
            st7.finished_at = utc_now_iso()
            st7.duration_sec = elapsed
            st7.artifacts.update(res.artifacts)
            st7.metrics.update(res.metrics)
            st7.warnings.extend(res.warnings)
            manifest.warnings.extend(res.warnings)
            if "remake_audio" in res.artifacts:
                manifest.remake_output_relpath = res.artifacts["remake_audio"]
            plan_rel = res.artifacts.get("remake_plan")
            if plan_rel:
                plan_file = self.repo.job_dir(manifest.job_id) / plan_rel
                manifest.remake_plan = TrackRemakePlan.model_validate(
                    json.loads(plan_file.read_text(encoding="utf-8"))
                )
            return res

        await asyncio.gather(_exec_s6(), _exec_s7())

        manifest.status = JobStatus.COMPLETED
        manifest.current_stage = 7
        manifest.progress = 100.0
        await self._emit(manifest, "completed", "全流程已完成：高精度曲谱与混合重制成品已就绪")

    async def _run_remake_only(self, job_id: str) -> None:
        manifest = self.repo.get(job_id)
        if manifest is None:
            return
        res = await self._run_stage(
            manifest,
            7,
            JobStatus.REMAKING,
            85.0,
            100.0,
            use_existing_plan=True,
        )
        if "remake_audio" in res.artifacts:
            manifest.remake_output_relpath = res.artifacts["remake_audio"]
        plan_rel = res.artifacts.get("remake_plan")
        if plan_rel:
            plan_file = self.repo.job_dir(job_id) / plan_rel
            manifest.remake_plan = TrackRemakePlan.model_validate(
                json.loads(plan_file.read_text(encoding="utf-8"))
            )
        manifest.status = JobStatus.COMPLETED
        manifest.progress = 100.0
        await self._emit(manifest, "completed", "阶段 7 自定义分轨混音重制已完成")

    def get_review_package(self, job_id: str) -> ReviewPackage:
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        jdir = self.repo.job_dir(job_id)
        pkg_path = jdir / f"04_score_draft/round_{manifest.retry_round}/review_package.json"
        if not pkg_path.exists():
            raise PipelineError(
                ErrorCode.INVALID_STATE,
                f"第 {manifest.retry_round} 轮校验包尚未生成",
            )
        pkg = ReviewPackage.model_validate(json.loads(pkg_path.read_text(encoding="utf-8")))
        # Attach latest AI report for current round if present
        matching = [r for r in manifest.ai_reports if r.round == manifest.retry_round]
        if matching:
            pkg.ai_report = matching[-1]
        return pkg

    async def submit_human_review(
        self, job_id: str, submission: HumanReviewSubmission
    ) -> JobManifest:
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        if manifest.status != JobStatus.REVIEW_HUMAN_PENDING:
            raise PipelineError(
                ErrorCode.INVALID_STATE,
                f"任务当前状态为 {manifest.status.value}，无法提交人工审听结果",
            )

        ops = list(submission.operations)
        if submission.apply_ai_suggestions:
            matching = [r for r in manifest.ai_reports if r.round == manifest.retry_round]
            if matching and matching[-1].suggested_patch:
                ops = list(matching[-1].suggested_patch.operations) + ops

        decision = ReviewRouter.evaluate_human_submission(
            action=submission.action,
            retry_round=manifest.retry_round,
            max_retry=manifest.config.max_retry,
            has_ops=bool(ops),
        )

        review_dir = self.repo.job_dir(job_id) / f"05_review/round_{manifest.retry_round}"
        review_dir.mkdir(parents=True, exist_ok=True)
        (review_dir / "human_review.json").write_text(
            submission.model_dump_json(indent=2), encoding="utf-8"
        )

        if decision.next_action == "retry_patch":
            patch = ScorePatch(
                source="human",
                round=manifest.retry_round,
                verdict=ReviewVerdict.FAIL,
                summary=submission.summary or "人工审听标注修正",
                operations=ops,
            )
            (review_dir / "applied_patch.json").write_text(
                patch.model_dump_json(indent=2), encoding="utf-8"
            )
            manifest.status = JobStatus.PATCHING
            manifest.retry_round += 1
            await self._emit(
                manifest,
                "progress",
                f"已收到人工修正（{len(ops)} 条），正在回写并执行第 {manifest.retry_round} 轮重量化",
            )
            self._schedule(job_id, start_stage=4)
            return manifest

        # PASS -> finalize stage 5 and launch stage 6 & 7
        s5 = manifest.stages["5"]
        s5.status = "done"
        s5.finished_at = utc_now_iso()
        s5.metrics["final_round"] = manifest.retry_round
        s5.metrics["verdict"] = ReviewVerdict.PASS.value
        s5.metrics["approved_by"] = "human"
        manifest.progress = 80.0
        await self._emit(manifest, "stage_done", "人工终审已签发 PASS，正在启动导出与重制")
        self._schedule(job_id, start_stage=6)
        return manifest

    async def trigger_remake_override(
        self, job_id: str, override: RemakeOverrideRequest
    ) -> JobManifest:
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        if manifest.status not in (JobStatus.COMPLETED, JobStatus.FAILED):
            raise PipelineError(
                ErrorCode.INVALID_STATE, f"任务当前处于 {manifest.status.value}，无法触发重混"
            )

        jdir = self.repo.job_dir(job_id)
        plan = manifest.remake_plan
        if plan is None:
            # Build default plan from final note_index
            ni_path = jdir / f"04_score_draft/round_{manifest.retry_round}/note_index.json"
            if not ni_path.exists():
                raise PipelineError(ErrorCode.INVALID_STATE, "缺少最终乐谱索引，无法构建重混计划")
            note_index = NoteIndex.model_validate(json.loads(ni_path.read_text(encoding="utf-8")))
            stems = manifest.stages["2"].artifacts
            plan = RemakeRouter.build_plan(
                config=manifest.config,
                note_index=note_index,
                stem_relpaths=stems,
                available_synths=set(),
            )

        updated_plan = RemakeRouter.apply_overrides(plan, override)
        remake_dir = jdir / "07_remake"
        remake_dir.mkdir(parents=True, exist_ok=True)
        (remake_dir / "remake_plan.json").write_text(
            updated_plan.model_dump_json(indent=2), encoding="utf-8"
        )
        manifest.remake_plan = updated_plan
        manifest.config.remake.enabled = True
        manifest.status = JobStatus.REMAKING
        await self._emit(manifest, "progress", "已应用分轨策略覆写，正在仅重跑阶段 7 混音")
        self._schedule(job_id, start_stage=7, remake_only=True)
        return manifest

    async def cancel_job(self, job_id: str) -> JobManifest:
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        await self.runner.cancel_job_processes(job_id)
        task = self._tasks.get(job_id)
        if task and not task.done():
            task.cancel()
        manifest.status = JobStatus.CANCELLED
        manifest.error_code = ErrorCode.JOB_CANCELLED.value
        manifest.error_message = "任务已被用户取消"
        await self._emit(manifest, "status", "任务已取消")
        return manifest

    async def re_engrave_score(self, job_id: str, req: ReEngraveRequest) -> ReviewPackage:
        """Fast in-place re-engraving (switch clean/detailed profile, batch lyric/note/BPM edits)."""
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        if manifest.status not in (JobStatus.REVIEW_HUMAN_PENDING, JobStatus.COMPLETED):
            raise PipelineError(
                ErrorCode.INVALID_STATE,
                f"任务当前状态为 {manifest.status.value}，仅待审校或已完成任务支持即时重排",
            )

        jdir = self.repo.job_dir(job_id)
        round_num = manifest.retry_round
        round_dir = jdir / f"04_score_draft/round_{round_num}"
        pkg_path = round_dir / "review_package.json"
        if not pkg_path.exists():
            raise PipelineError(ErrorCode.INVALID_STATE, "缺少乐谱校验包，无法重排")

        pkg = ReviewPackage.model_validate(json.loads(pkg_path.read_text(encoding="utf-8")))
        ni = pkg.note_index
        title = Path(manifest.filename).stem or "Musica Score"
        stems_abs = {k: jdir / v for k, v in pkg.stem_relpaths.items()}

        # If engraving profile changed and we have Stage 3 MIDIs, re-clean from raw MIDI
        # so clean <-> detailed truly changes rhythmic granularity, then re-align lyrics!
        if req.engraving_profile and req.engraving_profile != ni.engraving_profile:
            new_prof = req.engraving_profile
            s3_artifacts = manifest.stages.get("3", StageRecord(stage=3, name="s3")).artifacts
            midi_files = {
                k: jdir / v
                for k, v in s3_artifacts.items()
                if k not in ("transcription_metrics", "lyrics_asr") and v.endswith(".mid") and (jdir / v).exists()
            }
            if midi_files:
                beat_rel = manifest.stages["1"].artifacts.get("beat_grid")
                raw_bpm = ni.bpm
                if beat_rel and (jdir / beat_rel).exists():
                    raw_bpm = BeatGrid.model_validate(
                        json.loads((jdir / beat_rel).read_text(encoding="utf-8"))
                    ).bpm
                t_metrics: dict[str, dict[str, float]] = {}
                m_rel = s3_artifacts.get("transcription_metrics")
                if m_rel and (jdir / m_rel).exists():
                    t_metrics = json.loads((jdir / m_rel).read_text(encoding="utf-8"))
                asr_spans: list[tuple[float, float]] | None = None
                asr_rel = s3_artifacts.get("lyrics_asr")
                pre_asr: ASRTranscript | None = None
                if asr_rel and (jdir / asr_rel).exists():
                    pre_asr = ASRTranscript.model_validate(
                        json.loads((jdir / asr_rel).read_text(encoding="utf-8"))
                    )
                    if pre_asr.tokens:
                        asr_spans = [(t.start_sec, t.end_sec) for t in pre_asr.tokens]
                rebuilt_ni, _, _ = await asyncio.to_thread(
                    _clean_and_merge_midis, midi_files, t_metrics, raw_bpm, new_prof, asr_spans
                )
                rebuilt_ni.round = round_num
                rebuilt_ni.key_fifths = ni.key_fifths
                rebuilt_ni.key_mode = ni.key_mode
                rebuilt_ni.chords = ni.chords
                # Re-attach lyrics from aligned JSON or ASR + soft reference
                aligned_json = round_dir / "lyrics_aligned.json"
                if aligned_json.exists():
                    from musica.domain.lyrics import LyricToken

                    toks = [
                        LyricToken.model_validate(item)
                        for item in json.loads(aligned_json.read_text(encoding="utf-8"))
                    ]
                    rebuilt_ni, _ = align_lyrics_to_notes(rebuilt_ni, toks)
                elif pre_asr is not None:
                    ref_raw = (manifest.config.lyrics.reference_lyrics or "").strip()
                    toks = (
                        reconcile_asr_with_reference(pre_asr.tokens, ref_raw)[0]
                        if parse_reference_lyrics(ref_raw)
                        else pre_asr.tokens
                    )
                    rebuilt_ni, _ = align_lyrics_to_notes(rebuilt_ni, toks)
                ni = rebuilt_ni
            else:
                ni.engraving_profile = new_prof
            manifest.config.engraving_profile = EngravingProfile(new_prof)

        if req.operations:
            patch = ScorePatch(
                source="human",
                round=round_num,
                verdict=ReviewVerdict.PASS,
                summary=req.summary or "即时重排与改词",
                operations=list(req.operations),
            )
            ni = apply_score_patch(ni, patch, new_round=round_num)

        infer_key = not any(isinstance(op, SetKeySignatureOp) for op in req.operations) and not ni.chords
        return await self._persist_engraved_package(
            manifest=manifest,
            pkg=pkg,
            ni=ni,
            round_dir=round_dir,
            jdir=jdir,
            title=title,
            stems_abs=stems_abs,
            infer_key=infer_key,
            event_msg=req.summary or f"已按 {ni.engraving_profile} 档位即时重排曲谱",
        )

    async def open_in_musescore(self, job_id: str) -> dict[str, str]:
        """Generate clean .mscz from current draft and launch desktop MuseScore when available."""
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        ms_bin = find_musescore_bin()
        if not ms_bin:
            raise PipelineError(
                ErrorCode.ENGINE_NOT_INSTALLED,
                "本机未检测到 MuseScore，请先安装 MuseScore 3/4 或下载 MusicXML 后手动打开",
            )
        jdir = self.repo.job_dir(job_id)
        round_dir = jdir / f"04_score_draft/round_{manifest.retry_round}"
        xml_path = round_dir / "score_draft.musicxml"
        if not xml_path.exists():
            raise PipelineError(ErrorCode.INVALID_STATE, "当前乐谱 MusicXML 尚未生成")
        renders_dir = round_dir / "renders"
        renders_dir.mkdir(parents=True, exist_ok=True)
        mscz_path = renders_dir / "score_draft.mscz"

        # Convert MusicXML -> .mscz via headless MuseScore CLI first
        xvfb = shutil.which("xvfb-run")
        conv_cmd = [ms_bin, "-o", str(mscz_path), str(xml_path)]
        if xvfb:
            conv_cmd = [xvfb, "-a", *conv_cmd]
        await self.runner.run(
            conv_cmd,
            job_id=job_id,
            log_path=jdir / "logs/open_musescore_convert.log",
            env={"QT_QPA_PLATFORM": "offscreen"},
        )
        if not mscz_path.exists():
            raise PipelineError(ErrorCode.ENGINE_FAILED, "MuseScore 转换 .mscz 失败")

        # Update review package mscz_relpath
        pkg_path = round_dir / "review_package.json"
        if pkg_path.exists():
            pkg = ReviewPackage.model_validate(json.loads(pkg_path.read_text(encoding="utf-8")))
            if pkg.score_renders is not None:
                pkg.score_renders.mscz_relpath = mscz_path.relative_to(jdir).as_posix()
                pkg_path.write_text(pkg.model_dump_json(indent=2), encoding="utf-8")

        launched = False
        if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
            try:
                subprocess.Popen(
                    [ms_bin, str(mscz_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                launched = True
            except Exception:
                launched = False

        return {
            "mscz_relpath": mscz_path.relative_to(jdir).as_posix(),
            "mscz_abspath": str(mscz_path),
            "launched": "true" if launched else "false",
            "message": (
                f"已在本机启动 MuseScore 打开 {mscz_path.name}，编辑保存后可直接点击“上传精修谱覆盖”"
                if launched
                else f"已生成 {mscz_path.name}（未检测到桌面显示环境，请下载后在 MuseScore 中打开）"
            ),
        }

    async def import_external_score(
        self, job_id: str, *, filename: str, file_bytes: bytes
    ) -> ReviewPackage:
        """Import a MuseScore-edited .mscz or .musicxml/.xml/.mxl back into the job & re-engrave."""
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        if manifest.status not in (JobStatus.REVIEW_HUMAN_PENDING, JobStatus.COMPLETED):
            raise PipelineError(
                ErrorCode.INVALID_STATE,
                f"任务当前状态为 {manifest.status.value}，无法导入外部曲谱",
            )
        suffix = Path(filename).suffix.lower()
        if suffix not in {".mscz", ".musicxml", ".xml", ".mxl"}:
            raise PipelineError(
                ErrorCode.INVALID_AUDIO,
                f"不支持的曲谱格式: {suffix}（仅支持 .mscz / .musicxml / .xml / .mxl）",
            )

        jdir = self.repo.job_dir(job_id)
        round_dir = jdir / f"04_score_draft/round_{manifest.retry_round}"
        pkg_path = round_dir / "review_package.json"
        if not pkg_path.exists():
            raise PipelineError(ErrorCode.INVALID_STATE, "缺少乐谱校验包，无法导入覆盖")
        pkg = ReviewPackage.model_validate(json.loads(pkg_path.read_text(encoding="utf-8")))

        imports_dir = round_dir / "imports"
        imports_dir.mkdir(parents=True, exist_ok=True)
        uploaded_path = imports_dir / f"external_edit{suffix}"
        uploaded_path.write_bytes(file_bytes)

        xml_to_parse = uploaded_path
        if suffix == ".mscz":
            ms_bin = find_musescore_bin()
            if not ms_bin:
                raise PipelineError(
                    ErrorCode.ENGINE_NOT_INSTALLED,
                    "导入 .mscz 需要本机安装 MuseScore CLI（或请在 MuseScore 中另存为 .musicxml 后上传）",
                )
            xml_to_parse = imports_dir / "external_edit.musicxml"
            xvfb = shutil.which("xvfb-run")
            cmd = [ms_bin, "-o", str(xml_to_parse), str(uploaded_path)]
            if xvfb:
                cmd = [xvfb, "-a", *cmd]
            await self.runner.run(
                cmd,
                job_id=job_id,
                log_path=jdir / "logs/import_musescore_convert.log",
                env={"QT_QPA_PLATFORM": "offscreen"},
            )
            if not xml_to_parse.exists():
                raise PipelineError(ErrorCode.ENGINE_FAILED, "MuseScore 转换导入的 .mscz 失败")

        imported_ni = await asyncio.to_thread(
            parse_musicxml_to_note_index_sync, xml_to_parse, pkg.note_index
        )
        title = Path(manifest.filename).stem or "Musica Score"
        stems_abs = {k: jdir / v for k, v in pkg.stem_relpaths.items()}
        return await self._persist_engraved_package(
            manifest=manifest,
            pkg=pkg,
            ni=imported_ni,
            round_dir=round_dir,
            jdir=jdir,
            title=title,
            stems_abs=stems_abs,
            infer_key=False,
            event_msg=f"已导入外部精修曲谱（{filename}）并重新排版",
        )

    async def _persist_engraved_package(
        self,
        *,
        manifest: JobManifest,
        pkg: ReviewPackage,
        ni: NoteIndex,
        round_dir: Path,
        jdir: Path,
        title: str,
        stems_abs: dict[str, Path],
        infer_key: bool,
        event_msg: str,
    ) -> ReviewPackage:
        out_midi = round_dir / "cleaned_multitrack.mid"
        out_xml = round_dir / "score_draft.musicxml"
        out_png = round_dir / "piano_roll.png"
        out_ni = round_dir / "note_index.json"

        ni = await asyncio.to_thread(_write_midi_and_musicxml, ni, out_midi, out_xml, infer_key, title)
        if not ni.chords:
            ni.chords = await asyncio.to_thread(
                detect_chords_from_audio_or_notes, stem_paths=stems_abs, ni=ni
            )
            if ni.chords:
                ni = await asyncio.to_thread(
                    _write_midi_and_musicxml, ni, out_midi, out_xml, False, title
                )

        await asyncio.to_thread(_render_piano_roll_png, ni, out_png)
        out_ni.write_text(ni.model_dump_json(indent=2), encoding="utf-8")

        score_renders, lp_warnings = await asyncio.to_thread(
            render_lilypond_previews_sync, ni, round_dir, jdir, title=title
        )
        if lp_warnings:
            manifest.warnings.extend(lp_warnings)

        pkg.note_index = ni
        pkg.score_renders = score_renders
        if pkg.lyrics_summary is not None:
            lyric_notes = [n.lyric for n in ni.notes if n.lyric]
            pkg.lyrics_summary = pkg.lyrics_summary.model_copy(
                update={
                    "aligned_note_count": len(lyric_notes),
                    "preview_text": format_lyric_preview(lyric_notes),
                }
            )
        (round_dir / "review_package.json").write_text(
            pkg.model_dump_json(indent=2), encoding="utf-8"
        )

        # If job was already completed, refresh Stage 6 delivery exports cleanly
        if manifest.status == JobStatus.COMPLETED:
            s6_res = await self.registry.get_stage_adapter(6, self.settings).execute(
                self._make_ctx(manifest)
            )
            if s6_res.success:
                manifest.exports.update(s6_res.artifacts)
                manifest.stages["6"].artifacts.update(s6_res.artifacts)

        await self._emit(manifest, "progress", event_msg)
        return pkg

    async def retry_job(self, job_id: str, from_stage: int | None = None) -> JobManifest:
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        if manifest.status not in (
            JobStatus.FAILED,
            JobStatus.CANCELLED,
            JobStatus.REVIEW_HUMAN_PENDING,
            JobStatus.COMPLETED,
        ):
            raise PipelineError(
                ErrorCode.INVALID_STATE,
                f"任务当前状态为 {manifest.status.value}，无法从指定阶段重试",
            )
        stage = from_stage or max(1, manifest.current_stage)
        manifest.error_code = None
        manifest.error_message = None
        if stage <= 4:
            manifest.retry_round = 0
        # Clear stale warnings from retried stages so fixed runs don't display old failure banners
        for s_num in range(stage, 8):
            st_rec = manifest.stages.get(str(s_num))
            if st_rec is not None:
                st_rec.warnings.clear()
                st_rec.error = None
        kept_warnings: list[str] = []
        for s_num in range(1, stage):
            st_rec = manifest.stages.get(str(s_num))
            if st_rec is not None:
                kept_warnings.extend(st_rec.warnings)
        manifest.warnings = kept_warnings
        manifest.status = JobStatus.QUEUED
        await self._emit(manifest, "status", f"从阶段 {stage} 断点重试任务")
        self._schedule(job_id, start_stage=stage)
        return manifest

    async def wait_until_idle(self, job_id: str, timeout: float = 30.0) -> JobManifest:
        """Helper used by tests to await current background task completion."""
        task = self._tasks.get(job_id)
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        manifest = self.repo.get(job_id)
        assert manifest is not None
        return manifest
