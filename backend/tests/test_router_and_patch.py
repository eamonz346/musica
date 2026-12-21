"""Unit tests for Stage 5 XOR ReviewRouter, Stage 7 RemakeRouter, and deterministic ScorePatch."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from musica.adapters.s4_theory import apply_score_patch
from musica.domain.enums import (
    MaxRetryExhaustedAction,
    ReviewPolicy,
    ReviewVerdict,
    SynthBackend,
    TrackRoute,
)
from musica.domain.models import JobConfig, RemakeOverrideRequest, TrackOverride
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
    # Single AI: round 0 FAIL with patch -> retry_patch
    r0 = ReviewRouter.evaluate_ai_verdict(
        policy=ReviewPolicy.AI_GEMINI_ONLY,
        verdict=ReviewVerdict.FAIL,
        retry_round=0,
        max_retry=2,
        on_exhausted=MaxRetryExhaustedAction.FALLBACK_TO_HUMAN,
        has_patch_ops=True,
    )
    assert r0.next_action == "retry_patch"

    # Single AI: round 2 FAIL -> max retry exhausted -> fallback_to_human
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

    # Single AI: round 2 FAIL with FORCE_PASS_WITH_WARNING -> export with warning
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

    # 3-choose-2 (Gemini + Human): ALWAYS hands over to human workbench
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
            TrackIndexInfo(track_id="piano", name="Piano", gm_program=0, note_count=2, avg_confidence=0.9)
        ],
        notes=[
            NoteEntry(
                note_id="piano_m1_n01", track_id="piano", measure=1, beat=0.0,
                start_sec=0.0, duration_sec=0.5, pitch_midi=60, velocity=70,
            ),
            NoteEntry(
                note_id="piano_m1_n02", track_id="piano", measure=1, beat=1.0,
                start_sec=0.5, duration_sec=0.5, pitch_midi=64, velocity=72,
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


def test_remake_router_and_overrides() -> None:
    cfg = JobConfig()
    ni = NoteIndex(
        round=0,
        bpm=120.0,
        duration_sec=4.0,
        tracks=[
            TrackIndexInfo(track_id="vocals", name="Vocals", gm_program=52, note_count=4, avg_confidence=0.9),
            TrackIndexInfo(track_id="piano", name="Piano", gm_program=0, note_count=8, avg_confidence=0.92),
            TrackIndexInfo(track_id="synth_lead", name="Synth Lead", gm_program=80, note_count=6, avg_confidence=0.88),
            TrackIndexInfo(track_id="other", name="Other", gm_program=48, note_count=3, avg_confidence=0.40),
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
    )
    routes = {t.track_id: t.route for t in plan.tracks}
    assert routes["vocals"] == TrackRoute.ORIGINAL_STEM_FALLBACK
    assert routes["piano"] == TrackRoute.FLUIDSYNTH
    assert routes["synth_lead"] == TrackRoute.SYNTH_ENGINE
    assert routes["other"] == TrackRoute.ORIGINAL_STEM_FALLBACK

    overridden = RemakeRouter.apply_overrides(
        plan,
        RemakeOverrideRequest(
            tracks=[
                TrackOverride(
                    track_id="piano",
                    route=TrackRoute.ORIGINAL_STEM_FALLBACK,
                    gain_db=-3.5,
                    muted=True,
                )
            ]
        ),
    )
    piano_entry = next(t for t in overridden.tracks if t.track_id == "piano")
    assert piano_entry.route == TrackRoute.ORIGINAL_STEM_FALLBACK
    assert piano_entry.gain_db == -3.5
    assert piano_entry.muted is True
