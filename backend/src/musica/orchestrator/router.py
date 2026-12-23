"""Stage 5 Review Strategy Router (strict XOR) and v2.0 Stage 7 Stylized Remake Router."""

from __future__ import annotations

from dataclasses import dataclass

from musica.domain.enums import (
    ErrorCode,
    HumanizeStyle,
    MaxRetryExhaustedAction,
    ReverbPreset,
    ReviewPolicy,
    ReviewVerdict,
    SynthBackend,
    TrackRoute,
    VocalEngine,
)
from musica.domain.models import (
    JobConfig,
    RemakeArrangementPlan,
    TrackArrangementEntry,
    TrackOverride,
)
from musica.domain.patch import NoteIndex

_SYNTH_TRACK_KEYWORDS = ("synth", "lead", "pad", "fm", "electronic", "arp")

_DEFAULT_EQ_BY_TRACK: dict[str, str] = {
    "vocals": "vocal_presence",
    "piano": "piano_carve_vocal",
    "bass": "bass_tight",
    "drums": "drums_punch",
    "guitar": "guitar_mid",
    "other": "background_glue",
}

_DEFAULT_PAN_BY_TRACK: dict[str, float] = {
    "vocals": 0.0,
    "drums": 0.0,
    "bass": 0.0,
    "piano": -0.14,
    "guitar": 0.24,
    "other": 0.16,
}

_DEFAULT_REVERB_BY_TRACK: dict[str, tuple[ReverbPreset, float]] = {
    "vocals": (ReverbPreset.PLATE, 0.22),
    "piano": (ReverbPreset.ROOM, 0.20),
    "guitar": (ReverbPreset.ROOM, 0.18),
    "drums": (ReverbPreset.ROOM, 0.12),
    "bass": (ReverbPreset.DRY, 0.0),
    "other": (ReverbPreset.HALL, 0.26),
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
        if policy.includes_human:
            return ReviewDecisionOutcome(next_action="wait_human")

        if verdict == ReviewVerdict.PASS:
            return ReviewDecisionOutcome(next_action="export")

        if retry_round < max_retry and has_patch_ops:
            return ReviewDecisionOutcome(next_action="retry_patch")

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
    """v2.0 Stage 7 Stylized Arrangement Router: 100% score resynthesis for instruments + RVC/Seed-VC vocals."""

    @staticmethod
    def build_plan(
        *,
        config: JobConfig,
        note_index: NoteIndex,
        stem_relpaths: dict[str, str],
        available_synths: set[SynthBackend],
        track_timbres: dict[str, TrackOverride] | None = None,
        preferred_sfz_by_track: dict[str, str] | None = None,
        default_rvc_model: str | None = None,
        default_vc_ref: str | None = None,
    ) -> RemakeArrangementPlan:
        remake_cfg = config.remake
        sfz_defaults = preferred_sfz_by_track or {}
        entries: list[TrackArrangementEntry] = []
        seen_tracks: set[str] = set()

        vocal_engine = remake_cfg.vocal_engine
        chosen_vocal_asset = remake_cfg.vocal_model_or_ref
        if vocal_engine == VocalEngine.RVC_V2 and not (chosen_vocal_asset or default_rvc_model):
            # Clean auto-selection when assets/rvc_models/ is empty
            if default_vc_ref:
                vocal_engine = VocalEngine.SEED_VC
                chosen_vocal_asset = default_vc_ref
            else:
                vocal_engine = VocalEngine.INSTRUMENT_LEAD

        if vocal_engine == VocalEngine.SEED_VC and not chosen_vocal_asset:
            chosen_vocal_asset = default_vc_ref
        elif vocal_engine == VocalEngine.RVC_V2 and not chosen_vocal_asset:
            chosen_vocal_asset = default_rvc_model

        for track in note_index.tracks:
            tid = track.track_id.lower()
            seen_tracks.add(tid)
            stem_rel = stem_relpaths.get(tid) or stem_relpaths.get("other")
            eq_preset = _DEFAULT_EQ_BY_TRACK.get(tid, "flat")
            pan = _DEFAULT_PAN_BY_TRACK.get(tid, 0.0)
            rev_preset, rev_mix = _DEFAULT_REVERB_BY_TRACK.get(tid, (ReverbPreset.ROOM, 0.16))
            default_sfz = sfz_defaults.get(tid) if SynthBackend.SFIZZ in available_synths else None

            if "vocal" in tid:
                v_stem = stem_relpaths.get("vocals")
                if vocal_engine == VocalEngine.RVC_V2 and v_stem:
                    entries.append(
                        TrackArrangementEntry(
                            track_id=tid,
                            route=TrackRoute.VOCAL_RVC,
                            reason=f"RVC v2 检索式换声 ({chosen_vocal_asset or 'default'})",
                            gm_program=track.gm_program or 73,
                            soundfont_id=remake_cfg.soundfont_id,
                            vocal_model_or_ref=chosen_vocal_asset,
                            source_stem_relpath=v_stem,
                            gain_db=0.5,
                            pan=0.0,
                            reverb_preset=rev_preset,
                            reverb_mix=rev_mix,
                            eq_preset=eq_preset,
                        )
                    )
                elif vocal_engine == VocalEngine.SEED_VC and v_stem:
                    entries.append(
                        TrackArrangementEntry(
                            track_id=tid,
                            route=TrackRoute.VOCAL_SEED_VC,
                            reason=f"Seed-VC 零样本参考换声 ({chosen_vocal_asset or 'builtin'})",
                            gm_program=track.gm_program or 73,
                            soundfont_id=remake_cfg.soundfont_id,
                            vocal_model_or_ref=chosen_vocal_asset,
                            source_stem_relpath=v_stem,
                            gain_db=0.5,
                            pan=0.0,
                            reverb_preset=rev_preset,
                            reverb_mix=rev_mix,
                            eq_preset=eq_preset,
                        )
                    )
                elif vocal_engine == VocalEngine.MANUAL_ORIGINAL and v_stem:
                    entries.append(
                        TrackArrangementEntry(
                            track_id=tid,
                            route=TrackRoute.MANUAL_ORIGINAL,
                            keep_original_stem=True,
                            reason="显式手动启用保留人声干声 / 外部自录干声",
                            gm_program=track.gm_program or 73,
                            soundfont_id=remake_cfg.soundfont_id,
                            source_stem_relpath=v_stem,
                            gain_db=0.0,
                            pan=0.0,
                            reverb_preset=rev_preset,
                            reverb_mix=rev_mix * 0.5,
                            eq_preset=eq_preset,
                        )
                    )
                else:
                    # INSTRUMENT_LEAD (or vocal stem absent): perform melody with expressive lead instrument
                    lead_sfz = (
                        sfz_defaults.get("vocals_lead")
                        or sfz_defaults.get("other")
                        if SynthBackend.SFIZZ in available_synths
                        else None
                    )
                    entries.append(
                        TrackArrangementEntry(
                            track_id=tid,
                            route=TrackRoute.SYNTH_ENGINE if lead_sfz else TrackRoute.FLUIDSYNTH,
                            reason="器乐主奏改编模式（由校验后人声主旋律乐谱 100% 重合成）",
                            gm_program=73,  # Flute / solo melody GM fallback
                            soundfont_id=remake_cfg.soundfont_id,
                            synth_backend=SynthBackend.SFIZZ if lead_sfz else None,
                            synth_preset=lead_sfz,
                            source_stem_relpath=v_stem,
                            gain_db=0.5,
                            pan=0.0,
                            reverb_preset=ReverbPreset.HALL,
                            reverb_mix=0.26,
                            eq_preset="vocal_presence",
                        )
                    )
                continue

            # v2.0 Iron Rule: Instruments NEVER auto-fallback to original stems due to low confidence!
            if default_sfz is not None:
                entries.append(
                    TrackArrangementEntry(
                        track_id=tid,
                        route=TrackRoute.SYNTH_ENGINE,
                        reason=f"100% 乐谱驱动重合成 · 录音室级 SFZ 采样 ({default_sfz})",
                        gm_program=track.gm_program,
                        is_drum=track.is_drum,
                        soundfont_id=remake_cfg.soundfont_id,
                        synth_backend=SynthBackend.SFIZZ,
                        synth_preset=default_sfz,
                        source_stem_relpath=stem_rel,
                        gain_db=0.0,
                        pan=pan,
                        reverb_preset=rev_preset,
                        reverb_mix=rev_mix,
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
                    TrackArrangementEntry(
                        track_id=tid,
                        route=TrackRoute.SYNTH_ENGINE,
                        reason=f"100% 乐谱驱动重合成 · 电子合成器 ({backend.value})",
                        gm_program=track.gm_program,
                        is_drum=False,
                        soundfont_id=remake_cfg.soundfont_id,
                        synth_backend=backend,
                        source_stem_relpath=stem_rel,
                        gain_db=-1.0,
                        pan=pan,
                        reverb_preset=ReverbPreset.HALL,
                        reverb_mix=0.24,
                        eq_preset="synth_clean",
                    )
                )
            else:
                entries.append(
                    TrackArrangementEntry(
                        track_id=tid,
                        route=TrackRoute.FLUIDSYNTH,
                        reason="100% 乐谱驱动重合成 · FluidSynth GM 音色库",
                        gm_program=track.gm_program,
                        is_drum=track.is_drum,
                        soundfont_id=remake_cfg.soundfont_id,
                        source_stem_relpath=stem_rel,
                        gain_db=0.0,
                        pan=pan,
                        reverb_preset=rev_preset,
                        reverb_mix=rev_mix,
                        eq_preset=eq_preset,
                    )
                )

        # If vocals stem exists in Stage 2 even though zero vocal MIDI notes were transcribed, still include vocals VC!
        if (
            "vocals" not in seen_tracks
            and "vocals" in stem_relpaths
            and vocal_engine != VocalEngine.INSTRUMENT_LEAD
        ):
            v_route = (
                TrackRoute.VOCAL_RVC
                if vocal_engine == VocalEngine.RVC_V2
                else (
                    TrackRoute.VOCAL_SEED_VC
                    if vocal_engine == VocalEngine.SEED_VC
                    else TrackRoute.MANUAL_ORIGINAL
                )
            )
            entries.insert(
                0,
                TrackArrangementEntry(
                    track_id="vocals",
                    route=v_route,
                    keep_original_stem=(v_route == TrackRoute.MANUAL_ORIGINAL),
                    reason=f"人声干声驱动换声 ({v_route.value})",
                    vocal_model_or_ref=chosen_vocal_asset,
                    source_stem_relpath=stem_relpaths["vocals"],
                    gain_db=0.5,
                    pan=0.0,
                    reverb_preset=ReverbPreset.PLATE,
                    reverb_mix=0.22,
                    eq_preset="vocal_presence",
                ),
            )

        plan = RemakeArrangementPlan(
            version_name=remake_cfg.version_name,
            style_prompt=remake_cfg.style_prompt,
            rationale="基于 v2.0 差异化重制规范构建（乐器 100% 乐谱重合成 + 人声换声）",
            timbre_mode=remake_cfg.timbre_mode,
            ai_provider=remake_cfg.ai_provider,
            vocal_engine=vocal_engine,
            vocal_model_or_ref=chosen_vocal_asset,
            transpose_semitones=remake_cfg.transpose_semitones,
            bpm_scale=remake_cfg.bpm_scale,
            humanize_style=remake_cfg.humanize_style,
            sample_rate=44100,
            target_lufs=remake_cfg.target_lufs,
            output_format=remake_cfg.output_format,
            tracks=entries,
        )
        if track_timbres:
            plan = RemakeRouter.apply_overrides(plan, list(track_timbres.values()))
        return plan

    @staticmethod
    def apply_overrides(
        base_plan: RemakeArrangementPlan,
        overrides: list[TrackOverride],
        *,
        transpose_semitones: int | None = None,
        bpm_scale: float | None = None,
        humanize_style: HumanizeStyle | None = None,
    ) -> RemakeArrangementPlan:
        plan = base_plan.model_copy(deep=True)
        if transpose_semitones is not None:
            plan.transpose_semitones = transpose_semitones
        if bpm_scale is not None:
            plan.bpm_scale = bpm_scale
        if humanize_style is not None:
            plan.humanize_style = humanize_style

        by_id = {t.track_id.lower(): t for t in plan.tracks}
        for patch in overrides:
            target = by_id.get(patch.track_id.lower())
            if target is None:
                continue
            if patch.keep_original_stem is not None:
                target.keep_original_stem = patch.keep_original_stem
                if patch.keep_original_stem:
                    target.route = TrackRoute.MANUAL_ORIGINAL
                    target.reason = "用户显式手动开启「保留原分轨」"
            if patch.route is not None:
                target.route = patch.route
                target.keep_original_stem = patch.route == TrackRoute.MANUAL_ORIGINAL
                target.reason = f"手动指定路由为 {patch.route.value}"
            if patch.gm_program is not None:
                target.gm_program = patch.gm_program
                if patch.route is None and target.route == TrackRoute.MANUAL_ORIGINAL and not patch.keep_original_stem:
                    target.route = TrackRoute.FLUIDSYNTH
                    target.keep_original_stem = False
                    target.reason = f"手动选定 GM 音色 #{patch.gm_program}"
            if patch.soundfont_id is not None:
                target.soundfont_id = patch.soundfont_id
            if patch.synth_backend is not None:
                target.synth_backend = patch.synth_backend
                if patch.route is None and not patch.keep_original_stem:
                    target.route = TrackRoute.SYNTH_ENGINE
                    target.keep_original_stem = False
            if patch.synth_preset is not None:
                target.synth_preset = patch.synth_preset or None
                if patch.synth_preset and patch.route is None and not patch.keep_original_stem:
                    target.route = TrackRoute.SYNTH_ENGINE
                    target.keep_original_stem = False
            if patch.vocal_model_or_ref is not None:
                target.vocal_model_or_ref = patch.vocal_model_or_ref or None
            if patch.vc_params is not None:
                target.vc_params = patch.vc_params.model_copy(deep=True)
            if patch.gain_db is not None:
                target.gain_db = patch.gain_db
            if patch.pan is not None:
                target.pan = patch.pan
            if patch.reverb_preset is not None:
                target.reverb_preset = patch.reverb_preset
            if patch.reverb_mix is not None:
                target.reverb_mix = patch.reverb_mix
            if patch.eq_preset is not None:
                target.eq_preset = patch.eq_preset
            if patch.muted is not None:
                target.muted = patch.muted

        # Sync top-level vocal_engine summary from vocals track route
        v_track = by_id.get("vocals")
        if v_track is not None:
            if v_track.route == TrackRoute.VOCAL_RVC:
                plan.vocal_engine = VocalEngine.RVC_V2
                plan.vocal_model_or_ref = v_track.vocal_model_or_ref
            elif v_track.route == TrackRoute.VOCAL_SEED_VC:
                plan.vocal_engine = VocalEngine.SEED_VC
                plan.vocal_model_or_ref = v_track.vocal_model_or_ref
            elif v_track.route == TrackRoute.MANUAL_ORIGINAL:
                plan.vocal_engine = VocalEngine.MANUAL_ORIGINAL
            else:
                plan.vocal_engine = VocalEngine.INSTRUMENT_LEAD
        return plan
