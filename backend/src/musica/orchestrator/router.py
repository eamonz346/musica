"""Stage 5 Review Strategy Router (strict XOR) and Stage 7 Hybrid Remake Router."""

from __future__ import annotations

from dataclasses import dataclass

from musica.domain.enums import (
    ErrorCode,
    MaxRetryExhaustedAction,
    ReviewPolicy,
    ReviewVerdict,
    SynthBackend,
    TrackRoute,
)
from musica.domain.models import (
    JobConfig,
    RemakeOverrideRequest,
    TrackRemakeEntry,
    TrackRemakePlan,
)
from musica.domain.patch import NoteIndex

_SYNTH_TRACK_KEYWORDS = ("synth", "lead", "pad", "fm", "electronic", "arp")
_UNSYNTHESIZABLE_KEYWORDS = ("vocal", "voice", "sfx", "fx", "distort", "guitar_distort")

_DEFAULT_EQ_BY_TRACK: dict[str, str] = {
    "vocals": "vocal_presence",
    "piano": "piano_carve_vocal",
    "bass": "bass_tight",
    "drums": "drums_punch",
    "guitar": "guitar_mid",
    "other": "background_glue",
}


@dataclass(frozen=True)
class ReviewDecisionOutcome:
    next_action: str  # "export" | "retry_patch" | "wait_human"
    warning: str | None = None


class ReviewRouter:
    """Enforces 5 legal review policies (Gemini XOR gpt6.3a) and Max Retry = 2."""

    @staticmethod
    def validate_policy(policy: ReviewPolicy) -> None:
        from musica.adapters.base import PipelineError

        if policy not in set(ReviewPolicy):
            raise PipelineError(
                ErrorCode.INVALID_REVIEW_POLICY, f"Illegal review policy: {policy}"
            )

    @staticmethod
    def ai_provider_for(policy: ReviewPolicy) -> str | None:
        return policy.ai_provider

    @staticmethod
    def evaluate_ai_verdict(
        *,
        policy: ReviewPolicy,
        verdict: ReviewVerdict,
        retry_round: int,
        max_retry: int,
        on_exhausted: MaxRetryExhaustedAction,
        has_patch_ops: bool,
    ) -> ReviewDecisionOutcome:
        # Human-in-the-loop (3-choose-2): always hand over AI findings to human workbench
        if policy.includes_human:
            return ReviewDecisionOutcome(next_action="wait_human")

        # Single-AI mode (3-choose-1)
        if verdict == ReviewVerdict.PASS:
            return ReviewDecisionOutcome(next_action="export")

        if retry_round < max_retry and has_patch_ops:
            return ReviewDecisionOutcome(next_action="retry_patch")

        # Max retry exhausted (or AI failed without actionable patch)
        if on_exhausted == MaxRetryExhaustedAction.FORCE_PASS_WITH_WARNING:
            return ReviewDecisionOutcome(
                next_action="export",
                warning=f"AI 校验在第 {retry_round} 轮仍未通过（已达上限 Max Retry={max_retry}），按配置带告警放行",
            )
        return ReviewDecisionOutcome(
            next_action="wait_human",
            warning=f"AI 校验达最大重试次数（Max Retry={max_retry}），已自动转入人工审听台裁决",
        )

    @staticmethod
    def evaluate_human_submission(
        *,
        action: str,
        retry_round: int,
        max_retry: int,
        has_ops: bool,
    ) -> ReviewDecisionOutcome:
        if action == "PASS":
            return ReviewDecisionOutcome(next_action="export")
        if retry_round < max_retry and has_ops:
            return ReviewDecisionOutcome(next_action="retry_patch")
        # Even if max_retry reached, human explicitly requesting patch warns and exports or retries?
        # Respect strict Max Retry = 2 invariant: if already at limit, apply once or fail cleanly.
        from musica.adapters.base import PipelineError

        if retry_round >= max_retry:
            raise PipelineError(
                ErrorCode.INVALID_STATE,
                f"已达到最大回写重试次数 (Max Retry={max_retry})，请直接确认签发 PASS",
            )
        raise PipelineError(
            ErrorCode.PATCH_APPLY_FAILED,
            "提交 PATCH 动作时必须至少包含一条修正操作（或勾选应用 AI 建议）",
        )


class RemakeRouter:
    """Builds Stage 7 per-track Hybrid Remake routing plan & merges user overrides."""

    @staticmethod
    def build_plan(
        *,
        config: JobConfig,
        note_index: NoteIndex,
        stem_relpaths: dict[str, str],
        available_synths: set[SynthBackend],
    ) -> TrackRemakePlan:
        remake_cfg = config.remake
        force_fallback = {t.lower() for t in remake_cfg.force_fallback_tracks}
        entries: list[TrackRemakeEntry] = []
        seen_tracks: set[str] = set()

        for track in note_index.tracks:
            tid = track.track_id.lower()
            seen_tracks.add(tid)
            stem_rel = stem_relpaths.get(tid) or stem_relpaths.get("other")
            eq_preset = _DEFAULT_EQ_BY_TRACK.get(tid, "flat")

            if tid in force_fallback or any(k in tid for k in _UNSYNTHESIZABLE_KEYWORDS):
                entries.append(
                    TrackRemakeEntry(
                        track_id=tid,
                        route=TrackRoute.ORIGINAL_STEM_FALLBACK,
                        confidence=track.avg_confidence,
                        reason="不可合成音轨或配置强制保留原分轨 (Demucs 缓存)",
                        gm_program=track.gm_program,
                        is_drum=track.is_drum,
                        source_stem_relpath=stem_rel,
                        gain_db=0.0,
                        eq_preset=eq_preset,
                    )
                )
            elif track.avg_confidence < remake_cfg.confidence_threshold and stem_rel is not None:
                entries.append(
                    TrackRemakeEntry(
                        track_id=tid,
                        route=TrackRoute.ORIGINAL_STEM_FALLBACK,
                        confidence=track.avg_confidence,
                        reason=(
                            f"转录置信度偏低 ({track.avg_confidence:.2f} < "
                            f"{remake_cfg.confidence_threshold:.2f})，回退原分轨"
                        ),
                        gm_program=track.gm_program,
                        is_drum=track.is_drum,
                        source_stem_relpath=stem_rel,
                        gain_db=-1.5,
                        eq_preset=eq_preset,
                    )
                )
            elif any(k in tid for k in _SYNTH_TRACK_KEYWORDS) and available_synths:
                backend = (
                    SynthBackend.SURGE_XT
                    if SynthBackend.SURGE_XT in available_synths
                    else next(iter(available_synths))
                )
                entries.append(
                    TrackRemakeEntry(
                        track_id=tid,
                        route=TrackRoute.SYNTH_ENGINE,
                        confidence=track.avg_confidence,
                        reason=f"电子/合成器音色，路由至独立进程 {backend.value}",
                        gm_program=track.gm_program,
                        is_drum=False,
                        synth_backend=backend,
                        source_stem_relpath=stem_rel,
                        gain_db=-2.0,
                        eq_preset="synth_clean",
                    )
                )
            else:
                entries.append(
                    TrackRemakeEntry(
                        track_id=tid,
                        route=TrackRoute.FLUIDSYNTH,
                        confidence=track.avg_confidence,
                        reason="高置信度通用乐器，路由至 FluidSynth + 商用音色库",
                        gm_program=track.gm_program,
                        is_drum=track.is_drum,
                        soundfont_id=remake_cfg.soundfont_id,
                        source_stem_relpath=stem_rel,
                        gain_db=-1.0 if tid != "drums" else 0.0,
                        eq_preset=eq_preset,
                    )
                )

        # Preserve any Demucs vocal/other stem that produced zero MIDI notes as fallback
        for stem_name, stem_rel in stem_relpaths.items():
            key = stem_name.lower()
            if key not in seen_tracks and (key in force_fallback or key == "vocals"):
                entries.append(
                    TrackRemakeEntry(
                        track_id=key,
                        route=TrackRoute.ORIGINAL_STEM_FALLBACK,
                        confidence=0.0,
                        reason="保留未转录/真人原分轨 (Demucs 缓存)",
                        source_stem_relpath=stem_rel,
                        gain_db=0.0,
                        eq_preset=_DEFAULT_EQ_BY_TRACK.get(key, "flat"),
                    )
                )

        return TrackRemakePlan(
            sample_rate=44100,
            target_lufs=remake_cfg.target_lufs,
            output_format=remake_cfg.output_format,
            tracks=entries,
        )

    @staticmethod
    def apply_overrides(
        base_plan: TrackRemakePlan, override: RemakeOverrideRequest
    ) -> TrackRemakePlan:
        plan = base_plan.model_copy(deep=True)
        if override.output_format is not None:
            plan.output_format = override.output_format
        if override.target_lufs is not None:
            plan.target_lufs = override.target_lufs

        by_id = {t.track_id: t for t in plan.tracks}
        for patch in override.tracks:
            target = by_id.get(patch.track_id)
            if target is None:
                continue
            if patch.route is not None:
                target.route = patch.route
                target.reason = f"用户手动覆写路由为 {patch.route.value}"
            if patch.gm_program is not None:
                target.gm_program = patch.gm_program
            if patch.synth_backend is not None:
                target.synth_backend = patch.synth_backend
            if patch.gain_db is not None:
                target.gain_db = patch.gain_db
            if patch.eq_preset is not None:
                target.eq_preset = patch.eq_preset
            if patch.muted is not None:
                target.muted = patch.muted
        return plan
