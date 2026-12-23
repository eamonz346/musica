"""7-stage Pipeline Orchestrator with XOR review routing, Max Retry=2 loop, and v2.0 multi-version stylized remake."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Literal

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
from musica.adapters.s7_ai_arranger import generate_ai_arrangement_plan
from musica.ai_providers import AIProviderStore
from musica.config import Settings
from musica.db.repository import JobRepository
from musica.domain.engraver import detect_chords_from_audio_or_notes
from musica.domain.enums import (
    EngravingProfile,
    ErrorCode,
    JobStatus,
    RemakeVersionStatus,
    ReviewVerdict,
    TimbreMode,
    TrackRoute,
)
from musica.domain.lyrics import (
    ASRTranscript,
    align_lyrics_to_notes,
    format_lyric_preview,
    parse_reference_lyrics,
    reconcile_asr_with_reference,
)
from musica.domain.models import (
    AIRemakeSuggestRequest,
    BeatGrid,
    CreateRemakeVersionRequest,
    JobConfig,
    JobEvent,
    JobManifest,
    MidiPreviewRequest,
    RemakeArrangementPlan,
    RemakeVersionRecord,
    ReviewPackage,
    StageRecord,
    TrackOverride,
    TrackTimbreUpdateRequest,
    UpdateRemakeVersionRequest,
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
from musica.domain.timbres import AuditionResponse
from musica.orchestrator.events import EventBus
from musica.orchestrator.router import RemakeRouter, ReviewRouter
from musica.orchestrator.runner import SubprocessRunner
from musica.timbre_service import (
    apply_gm_programs_to_midi,
    build_timbre_catalog,
    default_studio_sfz_by_track,
    detect_available_synths,
    discover_rvc_models,
    discover_vc_references,
    render_job_midi_preview,
)

if TYPE_CHECKING:
    from musica.adapters.registry import AdapterRegistry

_STAGE_NAMES: dict[int, str] = {
    1: "音频预处理与节拍切片",
    2: "前置音源分离 (Demucs v4)",
    3: "分轨定向扒谱与歌词识别",
    4: "乐理清洗、量化与校验封装",
    5: "校验闭环 (三选一 / 人机三选二)",
    6: "成品曲谱交付包导出 (五线谱 / 简谱)",
    7: "v2.0 风格化多版本重制与换声混音",
}


class PipelineOrchestrator:
    """Drives the 7-stage transcription state machine and independent multi-version Stage 7 remake jobs."""

    def __init__(
        self,
        settings: Settings,
        repo: JobRepository,
        events: EventBus,
        registry: AdapterRegistry,
        *,
        ai_store: AIProviderStore | None = None,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.events = events
        self.registry = registry
        self.ai_store = ai_store or AIProviderStore(settings.db_path)
        self.runner = SubprocessRunner(
            gpu_slots=settings.gpu_slots,
            default_timeout_sec=settings.subprocess_timeout_sec,
        )
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._version_tasks: dict[str, asyncio.Task[None]] = {}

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

    def _resolve_remake_ai_provider(
        self,
        requested: Literal["gemini", "gpt63a"] | None,
        fallback_policy_provider: str | None,
    ) -> Literal["gemini", "gpt63a"]:
        caps = self.registry.system_capabilities(self.settings)
        if requested in ("gemini", "gpt63a"):
            if not caps.ai_providers.get(requested, False):
                label = "Gemini" if requested == "gemini" else "GPT"
                raise PipelineError(
                    ErrorCode.AI_PROVIDER_UNCONFIGURED,
                    f"AI 自动配器所选模型 {label} 未配置，请先在「AI 模型配置」完成设置或改选纯手动模式",
                )
            return requested
        if fallback_policy_provider in ("gemini", "gpt63a") and caps.ai_providers.get(
            fallback_policy_provider, False
        ):
            return fallback_policy_provider  # type: ignore[return-value]
        if caps.ai_providers.get("gemini", False) and not caps.ai_providers.get("gpt63a", False):
            return "gemini"
        if caps.ai_providers.get("gpt63a", False) and not caps.ai_providers.get("gemini", False):
            return "gpt63a"
        if caps.ai_providers.get("gemini", False):
            return "gemini"
        raise PipelineError(
            ErrorCode.AI_PROVIDER_UNCONFIGURED,
            "使用 AI 自动选音色前，请先配置并冒烟测试至少一个 AI 提供商（Gemini 或 GPT）",
        )

    async def create_job(
        self,
        *,
        filename: str,
        audio_bytes: bytes,
        config: JobConfig,
    ) -> JobManifest:
        ReviewRouter.validate_policy(config.review_policy)

        provider = ReviewRouter.ai_provider_for(config.review_policy)
        if provider:
            caps = self.registry.system_capabilities(self.settings)
            if not caps.ai_providers.get(provider, False):
                label = "Gemini" if provider == "gemini" else "GPT"
                raise PipelineError(
                    ErrorCode.AI_PROVIDER_UNCONFIGURED,
                    f"所选校验策略需要 {label}，请先在「AI 模型配置」中填写 Base URL、API Key，执行冒烟测试并选择模型",
                )

        if config.remake.enabled and config.remake.timbre_mode in (
            TimbreMode.AI_AUTO,
            TimbreMode.AI_DRAFT_THEN_HUMAN,
        ):
            config.remake.ai_provider = self._resolve_remake_ai_provider(
                config.remake.ai_provider, provider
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

    def _schedule(self, job_id: str, *, start_stage: int) -> None:
        existing = self._tasks.get(job_id)
        if existing and not existing.done():
            return

        async def _runner() -> None:
            try:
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

                policy = manifest.config.review_policy
                provider = ReviewRouter.ai_provider_for(policy)
                s5_record = manifest.stages["5"]
                s5_record.status = "running"
                s5_record.started_at = s5_record.started_at or utc_now_iso()

                if provider is None:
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

                s5_record.status = "done"
                s5_record.finished_at = utc_now_iso()
                s5_record.metrics["final_round"] = manifest.retry_round
                s5_record.metrics["verdict"] = report.verdict.value
                await self._emit(manifest, "stage_done", f"{provider} 校验通过，进入导出与风格化重制")
                break

        await self._run_export_and_remake(manifest)

    def _load_note_index_and_stems(
        self, manifest: JobManifest
    ) -> tuple[NoteIndex, dict[str, str]]:
        jdir = self.repo.job_dir(manifest.job_id)
        ni_path = jdir / f"04_score_draft/round_{manifest.retry_round}/note_index.json"
        if not ni_path.exists():
            raise PipelineError(ErrorCode.INVALID_STATE, "当前任务乐谱索引尚未生成")
        ni = NoteIndex.model_validate(json.loads(ni_path.read_text(encoding="utf-8")))
        s2 = manifest.stages.get("2")
        stems = (
            {
                k: v
                for k, v in s2.artifacts.items()
                if k != "stems_meta" and v.endswith(".wav")
            }
            if s2 is not None
            else {}
        )
        if manifest.custom_vocal_relpath:
            stems["vocals"] = manifest.custom_vocal_relpath
        return ni, stems

    def _build_default_plan(self, manifest: JobManifest) -> RemakeArrangementPlan:
        ni, stems = self._load_note_index_and_stems(manifest)
        rvc_models = discover_rvc_models(self.settings)
        vc_refs = discover_vc_references(self.settings)
        return RemakeRouter.build_plan(
            config=manifest.config,
            note_index=ni,
            stem_relpaths=stems,
            available_synths=detect_available_synths(self.settings),
            track_timbres=manifest.track_timbres,
            preferred_sfz_by_track=default_studio_sfz_by_track(self.settings),
            default_rvc_model=rvc_models[0].id if rvc_models else None,
            default_vc_ref=vc_refs[0].id if vc_refs else None,
        )

    async def _run_export_and_remake(self, manifest: JobManifest) -> None:
        """Execute Stage 6 (Score Export) and initial Stage 7 version v1 in parallel."""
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
        await self._emit(
            manifest,
            "progress",
            "校验通过：并行执行阶段 6（曲谱交付包导出）与阶段 7（首版风格化重制）",
        )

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
            rcfg = manifest.config.remake
            ni, stems = self._load_note_index_and_stems(manifest)

            if rcfg.timbre_mode in (TimbreMode.AI_AUTO, TimbreMode.AI_DRAFT_THEN_HUMAN):
                ai_prov = self._resolve_remake_ai_provider(
                    rcfg.ai_provider, manifest.config.review_policy.ai_provider
                )
                catalog = build_timbre_catalog(self.settings)
                plan = await generate_ai_arrangement_plan(
                    settings=self.settings,
                    ai_store=self.ai_store,
                    ai_provider=ai_prov,
                    style_prompt=rcfg.style_prompt or "现代流行精致重制编曲，层次分明",
                    note_index=ni,
                    stem_relpaths=stems,
                    catalog=catalog,
                    timbre_mode=rcfg.timbre_mode,
                    output_format=rcfg.output_format,
                    preferred_vocal_engine=rcfg.vocal_engine,
                )
            else:
                plan = self._build_default_plan(manifest)

            vid = uuid.uuid4().hex[:10]
            initial_status = (
                RemakeVersionStatus.DRAFT
                if rcfg.timbre_mode == TimbreMode.AI_DRAFT_THEN_HUMAN
                else RemakeVersionStatus.RENDERING
            )
            record = RemakeVersionRecord(
                version_id=vid,
                job_id=manifest.job_id,
                version_name=plan.version_name or rcfg.version_name,
                timbre_mode=rcfg.timbre_mode,
                vocal_engine=plan.vocal_engine,
                vocal_model_or_ref=plan.vocal_model_or_ref,
                style_prompt=plan.style_prompt,
                ai_provider=plan.ai_provider,
                transpose_semitones=plan.transpose_semitones,
                bpm_scale=plan.bpm_scale,
                humanize_style=plan.humanize_style,
                arrangement_plan=plan,
                output_format=plan.output_format,
                status=initial_status,
            )
            self.repo.save_remake_version(record)
            manifest.active_remake_version_id = vid
            manifest.remake_plan = plan

            st7 = manifest.stages["7"]
            if initial_status == RemakeVersionStatus.DRAFT:
                elapsed = round(time.perf_counter() - t0, 3)
                st7.status = "done"
                st7.finished_at = utc_now_iso()
                st7.duration_sec = elapsed
                st7.metrics["mode"] = "ai_draft_ready"
                st7.metrics["version_id"] = vid
                return AdapterResult(success=True, artifacts={"version_id": vid})

            res = await self.registry.get_stage_adapter(7, self.settings).execute(
                self._make_ctx(manifest, version_id=vid, arrangement_plan=plan)
            )
            elapsed = round(time.perf_counter() - t0, 3)
            if not res.success:
                record.status = RemakeVersionStatus.FAILED
                record.error_message = res.error_message or "阶段 7 渲染失败"
                self.repo.save_remake_version(record)
                raise PipelineError(
                    res.error_code or ErrorCode.ENGINE_FAILED,
                    res.error_message or "阶段 7 风格化重制失败",
                )

            plan_rel = res.artifacts.get("arrangement_plan") or res.artifacts.get("remake_plan")
            if plan_rel:
                p_file = self.repo.job_dir(manifest.job_id) / plan_rel
                if p_file.exists():
                    plan = RemakeArrangementPlan.model_validate(
                        json.loads(p_file.read_text(encoding="utf-8"))
                    )
            out_rel = res.artifacts.get("remake_audio")
            lufs_val = res.metrics.get("measured_lufs")
            record.arrangement_plan = plan
            record.output_relpath = out_rel
            record.measured_lufs = float(lufs_val) if isinstance(lufs_val, int | float) else None
            record.status = RemakeVersionStatus.COMPLETED
            record.warnings = list(res.warnings)
            self.repo.save_remake_version(record)

            st7.status = "done"
            st7.finished_at = utc_now_iso()
            st7.duration_sec = elapsed
            st7.artifacts.update(res.artifacts)
            st7.metrics.update(res.metrics)
            st7.warnings.extend(res.warnings)
            manifest.warnings.extend(res.warnings)
            manifest.remake_output_relpath = out_rel
            manifest.remake_plan = plan
            return res

        await asyncio.gather(_exec_s6(), _exec_s7())

        manifest.status = JobStatus.COMPLETED
        manifest.current_stage = 7
        manifest.progress = 100.0
        await self._emit(manifest, "completed", "全流程已完成：高精度曲谱与 v2.0 风格化重制已就绪")

    async def ai_suggest_remake_plan(
        self, job_id: str, req: AIRemakeSuggestRequest
    ) -> RemakeArrangementPlan:
        """Invoke external single AI (Gemini XOR GPT) to suggest a whitelist-verified RemakeArrangementPlan."""
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        ni, stems = self._load_note_index_and_stems(manifest)
        catalog = build_timbre_catalog(self.settings)
        plan = await generate_ai_arrangement_plan(
            settings=self.settings,
            ai_store=self.ai_store,
            ai_provider=req.ai_provider,
            style_prompt=req.style_prompt,
            note_index=ni,
            stem_relpaths=stems,
            catalog=catalog,
            timbre_mode=TimbreMode.AI_DRAFT_THEN_HUMAN,
            output_format=req.output_format,
            preferred_vocal_engine=req.preferred_vocal_engine,
        )
        if req.version_name and req.version_name.strip():
            plan.version_name = req.version_name.strip()
        return plan

    def list_remake_versions(self, job_id: str) -> list[RemakeVersionRecord]:
        if self.repo.get(job_id) is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        return self.repo.list_remake_versions(job_id)

    def _schedule_version_render(self, job_id: str, version_id: str) -> None:
        task_key = f"{job_id}:{version_id}"
        existing = self._version_tasks.get(task_key)
        if existing and not existing.done():
            return

        async def _render_worker() -> None:
            record = self.repo.get_remake_version(job_id, version_id)
            manifest = self.repo.get(job_id)
            if record is None or manifest is None:
                return
            record.status = RemakeVersionStatus.RENDERING
            record.error_message = None
            record.warnings.clear()
            self.repo.save_remake_version(record)
            await self.events.publish(
                JobEvent(
                    job_id=job_id,
                    event_type="remake_version",
                    status=manifest.status,
                    stage=7,
                    progress=90.0,
                    message=f"正在渲染风格版本「{record.version_name}」…",
                    data={"version_id": version_id, "version_status": "RENDERING"},
                )
            )
            try:
                res = await self.registry.get_stage_adapter(7, self.settings).execute(
                    self._make_ctx(
                        manifest,
                        version_id=version_id,
                        arrangement_plan=record.arrangement_plan,
                    )
                )
                if not res.success:
                    raise PipelineError(
                        res.error_code or ErrorCode.ENGINE_FAILED,
                        res.error_message or "版本渲染失败",
                    )
                plan_rel = res.artifacts.get("arrangement_plan") or res.artifacts.get("remake_plan")
                plan = record.arrangement_plan
                if plan_rel:
                    p_file = self.repo.job_dir(job_id) / plan_rel
                    if p_file.exists():
                        plan = RemakeArrangementPlan.model_validate(
                            json.loads(p_file.read_text(encoding="utf-8"))
                        )
                out_rel = res.artifacts.get("remake_audio")
                lufs_val = res.metrics.get("measured_lufs")
                record.arrangement_plan = plan
                record.output_relpath = out_rel
                record.measured_lufs = (
                    float(lufs_val) if isinstance(lufs_val, int | float) else None
                )
                record.status = RemakeVersionStatus.COMPLETED
                record.warnings = list(res.warnings)
                self.repo.save_remake_version(record)

                latest_manifest = self.repo.get(job_id)
                if latest_manifest is not None:
                    latest_manifest.active_remake_version_id = version_id
                    latest_manifest.remake_output_relpath = out_rel
                    latest_manifest.remake_plan = plan
                    self.repo.save(latest_manifest)
                    await self.events.publish(
                        JobEvent(
                            job_id=job_id,
                            event_type="remake_version",
                            status=latest_manifest.status,
                            stage=7,
                            progress=100.0,
                            message=f"风格版本「{record.version_name}」渲染完成（{record.measured_lufs or -14.0} LUFS）",
                            data={
                                "version_id": version_id,
                                "version_status": "COMPLETED",
                                "output_relpath": out_rel,
                            },
                        )
                    )
            except Exception as exc:
                record.status = RemakeVersionStatus.FAILED
                record.error_message = exc.message if isinstance(exc, PipelineError) else str(exc)
                self.repo.save_remake_version(record)
                cur_manifest = self.repo.get(job_id)
                if cur_manifest is not None:
                    await self.events.publish(
                        JobEvent(
                            job_id=job_id,
                            event_type="remake_version",
                            status=cur_manifest.status,
                            stage=7,
                            progress=100.0,
                            message=f"风格版本「{record.version_name}」渲染失败：{record.error_message}",
                            data={"version_id": version_id, "version_status": "FAILED"},
                        )
                    )
            finally:
                self._version_tasks.pop(task_key, None)

        self._version_tasks[task_key] = asyncio.create_task(
            _render_worker(), name=f"musica-remake-{job_id}-{version_id}"
        )

    async def create_remake_version(
        self, job_id: str, req: CreateRemakeVersionRequest
    ) -> RemakeVersionRecord:
        """Create a new Stage 7 stylized remake version without altering COMPLETED job status."""
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        s4_done = manifest.stages.get("4") is not None and manifest.stages["4"].status == "done"
        if not s4_done and manifest.status != JobStatus.COMPLETED:
            raise PipelineError(
                ErrorCode.INVALID_STATE, "乐谱尚未生成，无法创建风格重制版本"
            )

        if req.arrangement_plan is not None:
            plan = req.arrangement_plan.model_copy(deep=True)
            plan.version_name = req.version_name or plan.version_name
            plan.timbre_mode = req.timbre_mode
            if req.style_prompt:
                plan.style_prompt = req.style_prompt
            if req.ai_provider:
                plan.ai_provider = req.ai_provider
        elif req.timbre_mode in (TimbreMode.AI_AUTO, TimbreMode.AI_DRAFT_THEN_HUMAN):
            ai_prov = self._resolve_remake_ai_provider(
                req.ai_provider, manifest.config.review_policy.ai_provider
            )
            ni, stems = self._load_note_index_and_stems(manifest)
            catalog = build_timbre_catalog(self.settings)
            plan = await generate_ai_arrangement_plan(
                settings=self.settings,
                ai_store=self.ai_store,
                ai_provider=ai_prov,
                style_prompt=req.style_prompt or "现代差异化风格重制编曲",
                note_index=ni,
                stem_relpaths=stems,
                catalog=catalog,
                timbre_mode=req.timbre_mode,
                output_format=manifest.config.remake.output_format,
            )
            if req.version_name and req.version_name != "新风格版本":
                plan.version_name = req.version_name
        else:
            plan = self._build_default_plan(manifest)
            plan.version_name = req.version_name
            plan.timbre_mode = TimbreMode.MANUAL
            plan.style_prompt = req.style_prompt

        should_render = req.auto_render and not (
            req.timbre_mode == TimbreMode.AI_DRAFT_THEN_HUMAN and req.arrangement_plan is None
        )
        vid = uuid.uuid4().hex[:10]
        record = RemakeVersionRecord(
            version_id=vid,
            job_id=job_id,
            version_name=plan.version_name,
            timbre_mode=req.timbre_mode,
            vocal_engine=plan.vocal_engine,
            vocal_model_or_ref=plan.vocal_model_or_ref,
            style_prompt=plan.style_prompt,
            ai_provider=plan.ai_provider,
            transpose_semitones=plan.transpose_semitones,
            bpm_scale=plan.bpm_scale,
            humanize_style=plan.humanize_style,
            arrangement_plan=plan,
            output_format=plan.output_format,
            status=RemakeVersionStatus.RENDERING if should_render else RemakeVersionStatus.DRAFT,
        )
        self.repo.save_remake_version(record)

        if should_render:
            self._schedule_version_render(job_id, vid)
        return record

    async def update_and_render_remake_version(
        self, job_id: str, version_id: str, req: UpdateRemakeVersionRequest
    ) -> RemakeVersionRecord:
        record = self.repo.get_remake_version(job_id, version_id)
        if record is None:
            raise PipelineError(ErrorCode.VERSION_NOT_FOUND, f"重制版本不存在: {version_id}")

        plan = req.arrangement_plan.model_copy(deep=True)
        if req.version_name:
            plan.version_name = req.version_name
            record.version_name = req.version_name
        else:
            record.version_name = plan.version_name

        record.arrangement_plan = plan
        record.vocal_engine = plan.vocal_engine
        record.vocal_model_or_ref = plan.vocal_model_or_ref
        record.style_prompt = plan.style_prompt
        record.transpose_semitones = plan.transpose_semitones
        record.bpm_scale = plan.bpm_scale
        record.humanize_style = plan.humanize_style
        record.output_format = plan.output_format
        if req.trigger_render:
            record.status = RemakeVersionStatus.RENDERING
        self.repo.save_remake_version(record)

        if req.trigger_render:
            self._schedule_version_render(job_id, version_id)
        return record

    async def delete_remake_version(self, job_id: str, version_id: str) -> None:
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        task_key = f"{job_id}:{version_id}"
        running = self._version_tasks.pop(task_key, None)
        if running and not running.done():
            running.cancel()

        deleted = self.repo.delete_remake_version(job_id, version_id)
        if not deleted:
            raise PipelineError(ErrorCode.VERSION_NOT_FOUND, f"重制版本不存在: {version_id}")

        if manifest.active_remake_version_id == version_id:
            remaining = [
                v
                for v in self.repo.list_remake_versions(job_id)
                if v.status == RemakeVersionStatus.COMPLETED
            ]
            if remaining:
                manifest.active_remake_version_id = remaining[0].version_id
                manifest.remake_output_relpath = remaining[0].output_relpath
                manifest.remake_plan = remaining[0].arrangement_plan
            else:
                manifest.active_remake_version_id = None
                manifest.remake_output_relpath = None
            self.repo.save(manifest)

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

        s5 = manifest.stages["5"]
        s5.status = "done"
        s5.finished_at = utc_now_iso()
        s5.metrics["final_round"] = manifest.retry_round
        s5.metrics["verdict"] = ReviewVerdict.PASS.value
        s5.metrics["approved_by"] = "human"
        manifest.progress = 80.0
        await self._emit(manifest, "stage_done", "人工终审已签发 PASS，正在启动导出与风格化重制")
        self._schedule(job_id, start_stage=6)
        return manifest

    @staticmethod
    def _merge_track_timbres(manifest: JobManifest, overrides: list[TrackOverride]) -> None:
        for ov in overrides:
            key = ov.track_id.lower()
            existing = manifest.track_timbres.get(key)
            if existing is None:
                manifest.track_timbres[key] = ov.model_copy(update={"track_id": key})
            else:
                merged_data = existing.model_dump()
                for field_name, val in ov.model_dump(exclude_none=True).items():
                    merged_data[field_name] = val
                merged_data["track_id"] = key
                manifest.track_timbres[key] = TrackOverride.model_validate(merged_data)

    async def update_track_timbres(
        self, job_id: str, req: TrackTimbreUpdateRequest
    ) -> JobManifest:
        """Persist default per-track timbre selections and sync exported Stage 6 MIDI."""
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        s4_done = manifest.stages.get("4") is not None and manifest.stages["4"].status == "done"
        if not s4_done and manifest.status not in (
            JobStatus.REVIEW_HUMAN_PENDING,
            JobStatus.COMPLETED,
        ):
            raise PipelineError(
                ErrorCode.INVALID_STATE,
                "阶段 4 尚未完成，暂不支持保存分轨音色配置",
            )

        self._merge_track_timbres(manifest, req.tracks)
        if manifest.remake_plan is not None and req.tracks:
            manifest.remake_plan = RemakeRouter.apply_overrides(manifest.remake_plan, req.tracks)

        jdir = self.repo.job_dir(job_id)
        exported_midi = jdir / "06_exports/final_multitrack.mid"
        if exported_midi.exists():
            prog_map = {
                tid: ov.gm_program
                for tid, ov in manifest.track_timbres.items()
                if ov.gm_program is not None
            }
            if prog_map:
                await asyncio.to_thread(apply_gm_programs_to_midi, exported_midi, prog_map)

        manifest.updated_at = utc_now_iso()
        self.repo.save(manifest)
        return manifest

    async def preview_job_midi(
        self, job_id: str, req: MidiPreviewRequest
    ) -> AuditionResponse:
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        try:
            return await render_job_midi_preview(
                self.settings,
                self.runner,
                job_id=job_id,
                job_dir=self.repo.job_dir(job_id),
                manifest=manifest,
                req=req,
            )
        except FileNotFoundError as exc:
            raise PipelineError(ErrorCode.INVALID_STATE, str(exc)) from exc
        except ValueError as exc:
            raise PipelineError(ErrorCode.INVALID_STATE, str(exc)) from exc
        except Exception as exc:
            raise PipelineError(ErrorCode.ENGINE_FAILED, f"风格试听渲染失败: {exc}") from exc

    async def import_custom_vocal_wav(
        self, job_id: str, *, filename: str, file_bytes: bytes
    ) -> JobManifest:
        """Import a user-recorded dry vocal WAV for RVC/Seed-VC conversion or manual_original mixing."""
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        suffix = Path(filename).suffix.lower()
        if suffix not in {".wav", ".flac", ".mp3", ".ogg", ".m4a"}:
            raise PipelineError(
                ErrorCode.INVALID_AUDIO,
                f"不支持的人声音频格式: {suffix}（请上传 .wav / .flac / .mp3）",
            )
        jdir = self.repo.job_dir(job_id)
        custom_dir = jdir / "05_review/custom_vocals"
        custom_dir.mkdir(parents=True, exist_ok=True)
        raw_path = custom_dir / f"imported_vocals{suffix}"
        raw_path.write_bytes(file_bytes)
        norm_wav = custom_dir / "custom_vocals_44k.wav"

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            await self.runner.run(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_path),
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s24le",
                    str(norm_wav),
                ],
                job_id=job_id,
                log_path=jdir / "logs/import_custom_vocals.log",
            )
            final_path = norm_wav if norm_wav.exists() else raw_path
        else:
            final_path = raw_path

        rel = final_path.relative_to(jdir).as_posix()
        manifest.custom_vocal_relpath = rel
        if manifest.remake_plan is not None:
            for t in manifest.remake_plan.tracks:
                if t.track_id.lower() == "vocals":
                    t.source_stem_relpath = rel
                    if t.route not in (TrackRoute.VOCAL_RVC, TrackRoute.VOCAL_SEED_VC):
                        t.route = TrackRoute.MANUAL_ORIGINAL
                        t.keep_original_stem = True
                        t.reason = f"已注入自录干声 ({filename})"
        manifest.updated_at = utc_now_iso()
        self.repo.save(manifest)
        await self._emit(
            manifest,
            "progress",
            f"已上传自录干声（{filename}），后续换声或手动混入将使用该干声源",
        )
        return manifest

    async def cancel_job(self, job_id: str) -> JobManifest:
        manifest = self.repo.get(job_id)
        if manifest is None:
            raise PipelineError(ErrorCode.INVALID_STATE, f"任务不存在: {job_id}")
        await self.runner.cancel_job_processes(job_id)
        task = self._tasks.get(job_id)
        if task and not task.done():
            task.cancel()
        for k, vtask in list(self._version_tasks.items()):
            if k.startswith(f"{job_id}:") and not vtask.done():
                vtask.cancel()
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

        if req.engraving_profile and req.engraving_profile != ni.engraving_profile:
            new_prof = req.engraving_profile
            s3_artifacts = manifest.stages.get("3", StageRecord(stage=3, name="s3")).artifacts
            midi_files = {
                k: jdir / v
                for k, v in s3_artifacts.items()
                if k not in ("transcription_metrics", "lyrics_asr")
                and v.endswith(".mid")
                and (jdir / v).exists()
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
        """Await both main job task and any active background remake version tasks for job_id."""
        task = self._tasks.get(job_id)
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        v_tasks = [
            t for k, t in self._version_tasks.items() if k.startswith(f"{job_id}:") and not t.done()
        ]
        if v_tasks:
            await asyncio.wait_for(
                asyncio.gather(*(asyncio.shield(vt) for vt in v_tasks)),
                timeout=timeout,
            )
        manifest = self.repo.get(job_id)
        assert manifest is not None
        return manifest
