"""Unit tests for Stage 5 XOR ReviewRouter, v2.0 Stage 7 RemakeRouter (zero confidence fallback), and ScorePatch."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from musica.adapters.s4_theory import apply_score_patch
from musica.domain.enums import (
    HumanizeStyle,
    MaxRetryExhaustedAction,
    ReverbPreset,
    ReviewPolicy,
    ReviewVerdict,
    SynthBackend,
    TrackRoute,
    VocalEngine,
)
from musica.domain.models import JobConfig, TrackOverride
from musica.domain.patch import (
    AddNoteOp,
    DeleteNoteOp,
    NoteEntry,
    NoteIndex,
    ScorePatch,
    SetKeySignatureOp,
    SetTempoOp,
    SetTimeSignatureOp,
    TrackIndexInfo,
    UpdateNoteOp,
)
from musica.orchestrator.router import RemakeRouter, ReviewRouter


def test_review_policy_enforces_dual_ai_xor() -> None:
    """Ensure only the 5 legal policies exist and no dual-AI combination is accepted."""
    assert len(list(ReviewPolicy)) == 5
    assert ReviewPolicy.AI_GEMINI_ONLY.ai_provider == "gemini"
    assert not ReviewPolicy.AI_GEMINI_ONLY.includes_human
    assert ReviewPolicy.AI_GPT63A_ONLY.ai_provider == "gpt63a"
    assert ReviewPolicy.GEMINI_THEN_HUMAN.ai_provider == "gemini"
    assert ReviewPolicy.GEMINI_THEN_HUMAN.includes_human
    assert ReviewPolicy.GPT63A_THEN_HUMAN.ai_provider == "gpt63a"
    assert ReviewPolicy.GPT63A_THEN_HUMAN.includes_human
    assert ReviewPolicy.HUMAN_ONLY.ai_provider is None
    assert ReviewPolicy.HUMAN_ONLY.includes_human

    with pytest.raises(ValidationError):
        JobConfig.model_validate({"review_policy": "gemini_and_gpt63a"})


def test_ai_verdict_max_retry_transitions() -> None:
    r0 = ReviewRouter.evaluate_ai_verdict(
        policy=ReviewPolicy.AI_GEMINI_ONLY,
        verdict=ReviewVerdict.FAIL,
        retry_round=0,
        max_retry=2,
        on_exhausted=MaxRetryExhaustedAction.FALLBACK_TO_HUMAN,
        has_patch_ops=True,
    )
    assert r0.next_action == "retry_patch"

    r2_human = ReviewRouter.evaluate_ai_verdict(
        policy=ReviewPolicy.AI_GPT63A_ONLY,
        verdict=ReviewVerdict.FAIL,
        retry_round=2,
        max_retry=2,
        on_exhausted=MaxRetryExhaustedAction.FALLBACK_TO_HUMAN,
        has_patch_ops=True,
    )
    assert r2_human.next_action == "wait_human"
    assert r2_human.warning is not None

    r2_force = ReviewRouter.evaluate_ai_verdict(
        policy=ReviewPolicy.AI_GEMINI_ONLY,
        verdict=ReviewVerdict.FAIL,
        retry_round=2,
        max_retry=2,
        on_exhausted=MaxRetryExhaustedAction.FORCE_PASS_WITH_WARNING,
        has_patch_ops=True,
    )
    assert r2_force.next_action == "export"
    assert r2_force.warning is not None

    r_hybrid = ReviewRouter.evaluate_ai_verdict(
        policy=ReviewPolicy.GEMINI_THEN_HUMAN,
        verdict=ReviewVerdict.PASS,
        retry_round=0,
        max_retry=2,
        on_exhausted=MaxRetryExhaustedAction.FALLBACK_TO_HUMAN,
        has_patch_ops=False,
    )
    assert r_hybrid.next_action == "wait_human"


def test_apply_score_patch_all_operations() -> None:
    base = NoteIndex(
        round=0,
        bpm=120.0,
        time_signature="4/4",
        key_fifths=0,
        key_mode="major",
        duration_sec=2.0,
        tracks=[
            TrackIndexInfo(
                track_id="piano", name="Piano", gm_program=0, note_count=2, avg_confidence=0.9
            )
        ],
        notes=[
            NoteEntry(
                note_id="piano_m1_n01",
                track_id="piano",
                measure=1,
                beat=0.0,
                start_sec=0.0,
                duration_sec=0.5,
                pitch_midi=60,
                velocity=70,
            ),
            NoteEntry(
                note_id="piano_m1_n02",
                track_id="piano",
                measure=1,
                beat=1.0,
                start_sec=0.5,
                duration_sec=0.5,
                pitch_midi=64,
                velocity=72,
            ),
        ],
    )
    patch = ScorePatch(
        source="human",
        round=0,
        verdict=ReviewVerdict.FAIL,
        summary="修正音高、删鬼音、补低音并改调性",
        operations=[
            UpdateNoteOp(track_id="piano", note_id="piano_m1_n01", pitch_midi=62, velocity=90),
            DeleteNoteOp(track_id="piano", note_id="piano_m1_n02"),
            AddNoteOp(track_id="bass", start_sec=0.0, duration_sec=1.0, pitch_midi=48, velocity=85),
            SetTempoOp(bpm=100.0),
            SetKeySignatureOp(fifths=-1, mode="minor"),
            SetTimeSignatureOp(numerator=3, denominator=4),
        ],
    )
    updated = apply_score_patch(base, patch, new_round=1)
    assert updated.round == 1
    assert updated.bpm == 100.0
    assert updated.key_fifths == -1
    assert updated.key_mode == "minor"
    assert updated.time_signature == "3/4"
    assert len(updated.notes) == 2
    pitches = {(n.track_id, n.pitch_midi) for n in updated.notes}
    assert ("piano", 62) in pitches
    assert ("bass", 48) in pitches


def test_v2_remake_router_never_auto_fallbacks_instruments_and_supports_vc() -> None:
    """v2.0: even avg_confidence=0.20 instrument tracks must resynthesize from score unless explicitly toggled."""
    cfg = JobConfig()
    ni = NoteIndex(
        round=0,
        bpm=120.0,
        duration_sec=4.0,
        tracks=[
            TrackIndexInfo(
                track_id="vocals", name="Vocals", gm_program=52, note_count=4, avg_confidence=0.9
            ),
            TrackIndexInfo(
                track_id="piano", name="Piano", gm_program=0, note_count=8, avg_confidence=0.35
            ),
            TrackIndexInfo(
                track_id="synth_lead",
                name="Synth Lead",
                gm_program=80,
                note_count=6,
                avg_confidence=0.25,
            ),
            TrackIndexInfo(
                track_id="other", name="Other", gm_program=48, note_count=3, avg_confidence=0.20
            ),
        ],
    )
    stems = {
        "vocals": "02_stems/vocals.wav",
        "other": "02_stems/other.wav",
        "bass": "02_stems/bass.wav",
    }
    plan = RemakeRouter.build_plan(
        config=cfg,
        note_index=ni,
        stem_relpaths=stems,
        available_synths={SynthBackend.SURGE_XT},
        default_vc_ref="cc0_soprano_clear",
    )
    routes = {t.track_id: t.route for t in plan.tracks}
    assert routes["vocals"] == TrackRoute.VOCAL_SEED_VC
    assert plan.vocal_engine == VocalEngine.SEED_VC
    assert routes["piano"] == TrackRoute.FLUIDSYNTH
    assert routes["synth_lead"] == TrackRoute.SYNTH_ENGINE
    assert routes["other"] == TrackRoute.FLUIDSYNTH  # NO auto fallback despite 0.20 confidence!

    # Explicit manual keep_original_stem toggle + spatial pan/reverb/transpose override
    overridden = RemakeRouter.apply_overrides(
        plan,
        [
            TrackOverride(
                track_id="piano",
                keep_original_stem=True,
                gain_db=-2.5,
                pan=-0.35,
                reverb_preset=ReverbPreset.HALL,
                reverb_mix=0.32,
                muted=True,
            )
        ],
        transpose_semitones=3,
        bpm_scale=1.10,
        humanize_style=HumanizeStyle.LOFI_SWING,
    )
    assert overridden.transpose_semitones == 3
    assert overridden.bpm_scale == 1.10
    assert overridden.humanize_style == HumanizeStyle.LOFI_SWING
    piano_entry = next(t for t in overridden.tracks if t.track_id == "piano")
    assert piano_entry.route == TrackRoute.MANUAL_ORIGINAL
    assert piano_entry.keep_original_stem is True
    assert piano_entry.pan == -0.35
    assert piano_entry.reverb_preset == ReverbPreset.HALL
    assert piano_entry.muted is True
