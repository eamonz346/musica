"""Stage 7 AI Style Arranger: Single-AI (Gemini XOR GPT) arrangement planner with strict TimbreCatalog whitelist."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

import httpx

from musica.adapters.base import PipelineError
from musica.adapters.s5_ai_review import _extract_json_object
from musica.ai_providers import (
    AIProviderId,
    AIProviderStore,
    ResolvedAIProviderConfig,
    normalize_openai_base_url,
    split_gemini_base_url,
)
from musica.config import Settings
from musica.domain.enums import (
    ErrorCode,
    HumanizeStyle,
    RemakeOutputFormat,
    ReverbPreset,
    SynthBackend,
    TimbreMode,
    TrackRoute,
    VocalEngine,
)
from musica.domain.models import (
    RemakeArrangementPlan,
    TrackArrangementEntry,
    VocalVCParams,
)
from musica.domain.patch import NoteIndex
from musica.domain.timbres import TimbreCatalog
from musica.timbre_service import EQ_FILTERS

_ARRANGER_SYSTEM_PROMPT = """你是资深编曲制作人与混音师。请根据用户的【目标风格提示词】、【乐谱结构摘要】和【实时可用音色与声线白名单 (catalog)】，设计一套与原曲明显区分的 v2.0 风格化重制配器方案。
必须输出严格合法的 JSON（不要 Markdown 代码块），严禁编造不在 catalog 白名单中的 ID！
JSON 结构：
{
  "version_name": "简短风格版本名（如：国风二胡清雅版 / 慵懒 Lo-fi 女声版）",
  "rationale": "简明中文说明整体配器思路、移调/变速/律动与空间混音设计理由",
  "vocal_engine": "seed_vc" | "rvc_v2" | "instrument_lead",
  "vocal_model_or_ref": "当 vocal_engine 为 seed_vc 时填 catalog.vc_references 中的 id；为 rvc_v2 时填 catalog.rvc_models 中的 id；为 instrument_lead 时填 null",
  "transpose_semitones": -12 到 12 的整数,
  "bpm_scale": 0.85 到 1.25 的浮点数,
  "humanize_style": "natural" | "lofi_swing" | "tight_groove" | "expressive_ballad",
  "tracks": [
    {
      "track_id": "必须覆盖乐谱中每个 track_id",
      "route": "synth_engine" | "fluidsynth" | "vocal_seed_vc" | "vocal_rvc",
      "reason": "该轨选色理由",
      "synth_backend": "sfizz" | "surge_xt" | "dexed" | null,
      "synth_preset": "当 route=synth_engine 时，必须精确等于对应 backend 下 presets 中的某个 id",
      "soundfont_id": "catalog.soundfonts 中的 id",
      "gm_program": 0 到 127 整数（鼓轨须属于 catalog.drum_kits）,
      "vocal_model_or_ref": "人声换声时填对应白名单 id，器乐轨填 null",
      "f0_up_key": -12 到 12 整数（跨性别换声可设 +12 或 -12，同性别设 0）,
      "formant_shift": -1.5 到 1.5 浮点数,
      "gain_db": -8.0 到 6.0 浮点数,
      "pan": -0.8 到 0.8 浮点数（人声/贝斯/底鼓保持 0.0）,
      "reverb_preset": "dry" | "room" | "plate" | "hall" | "lofi_ambient",
      "reverb_mix": 0.0 到 0.65 浮点数,
      "eq_preset": "flat" | "vocal_presence" | "piano_carve_vocal" | "bass_tight" | "drums_punch" | "guitar_mid" | "synth_clean" | "background_glue"
    }
  ]
}"""


def _catalog_whitelist_payload(catalog: TimbreCatalog) -> dict[str, Any]:
    return {
        "soundfonts": [s.id for s in catalog.soundfonts],
        "drum_kits": [{"program": d.program, "name": d.name_zh} for d in catalog.drum_kits],
        "gm_instruments": [
            {"program": g.program, "name": f"{g.name_zh} ({g.name_en})"}
            for g in catalog.gm_instruments
        ],
        "synth_backends": [
            {
                "backend": b.id.value,
                "available": b.available,
                "presets": [{"id": p.id, "label": p.label, "category": p.category} for p in b.presets],
            }
            for b in catalog.synth_backends
            if b.available and b.presets
        ],
        "rvc_models": (
            [{"id": m.id, "label": m.label, "gender": m.gender} for m in catalog.rvc_models]
            if catalog.rvc_available
            else []
        ),
        "vc_references": (
            [{"id": r.id, "label": r.label, "gender": r.gender} for r in catalog.vc_references]
            if catalog.seed_vc_available
            else []
        ),
    }


def validate_ai_plan_against_catalog(
    raw: dict[str, Any],
    *,
    catalog: TimbreCatalog,
    note_index: NoteIndex,
    stem_relpaths: dict[str, str],
    style_prompt: str,
    ai_provider: AIProviderId,
    timbre_mode: TimbreMode,
    output_format: RemakeOutputFormat,
) -> tuple[RemakeArrangementPlan | None, list[str]]:
    """Validate every single timbre/voice ID returned by LLM against live TimbreCatalog."""
    errors: list[str] = []
    valid_sfs = {s.id for s in catalog.soundfonts} or {"musescore_general"}
    default_sf = next(iter(valid_sfs))
    valid_presets: dict[str, set[str]] = {
        b.id.value: {p.id for p in b.presets} for b in catalog.synth_backends if b.available
    }
    valid_rvc = {m.id for m in catalog.rvc_models} if catalog.rvc_available else set()
    valid_vcref = {r.id for r in catalog.vc_references} if catalog.seed_vc_available else set()

    try:
        v_eng = VocalEngine(str(raw.get("vocal_engine", "instrument_lead")))
        hum = HumanizeStyle(str(raw.get("humanize_style", "natural")))
        tr_semi = int(raw.get("transpose_semitones", 0))
        bpm_sc = float(raw.get("bpm_scale", 1.0))
    except Exception as exc:
        return None, [f"顶层枚举或数值非法: {exc}"]

    if not (-12 <= tr_semi <= 12):
        errors.append(f"transpose_semitones={tr_semi} 超出 [-12, 12]")
    if not (0.85 <= bpm_sc <= 1.25):
        errors.append(f"bpm_scale={bpm_sc} 超出 [0.85, 1.25]")

    top_vref = raw.get("vocal_model_or_ref")
    if v_eng == VocalEngine.RVC_V2 and top_vref not in valid_rvc:
        errors.append(f"vocal_model_or_ref='{top_vref}' 不在可用 rvc_models 白名单 {sorted(valid_rvc)} 中")
    elif v_eng == VocalEngine.SEED_VC and top_vref not in valid_vcref:
        errors.append(f"vocal_model_or_ref='{top_vref}' 不在可用 vc_references 白名单 {sorted(valid_vcref)} 中")

    expected_tracks = {t.track_id.lower(): t for t in note_index.tracks}
    if "vocals" in stem_relpaths and "vocals" not in expected_tracks:
        from musica.domain.patch import TrackIndexInfo

        expected_tracks["vocals"] = TrackIndexInfo(track_id="vocals", name="Vocals", gm_program=73)

    raw_tracks = raw.get("tracks")
    if not isinstance(raw_tracks, list) or not raw_tracks:
        return None, ["tracks 数组为空"]

    entries: list[TrackArrangementEntry] = []
    seen: set[str] = set()
    for item in raw_tracks:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("track_id", "")).strip().lower()
        if tid not in expected_tracks or tid in seen:
            continue
        seen.add(tid)
        t_info = expected_tracks[tid]
        try:
            route = TrackRoute(str(item.get("route", "fluidsynth")))
            rev = ReverbPreset(str(item.get("reverb_preset", "room")))
        except ValueError as exc:
            errors.append(f"轨道 {tid} 路由或混响枚举非法: {exc}")
            continue

        sf_id = str(item.get("soundfont_id") or default_sf)
        if sf_id not in valid_sfs:
            errors.append(f"轨道 {tid} soundfont_id='{sf_id}' 不在白名单 {sorted(valid_sfs)} 中")

        sb_raw = item.get("synth_backend")
        sp_raw = item.get("synth_preset")
        sb_enum: SynthBackend | None = None
        if route == TrackRoute.SYNTH_ENGINE:
            if str(sb_raw) not in valid_presets:
                errors.append(f"轨道 {tid} synth_backend='{sb_raw}' 不可用，可用: {sorted(valid_presets)}")
            elif str(sp_raw) not in valid_presets[str(sb_raw)]:
                errors.append(f"轨道 {tid} synth_preset='{sp_raw}' 不在 {sb_raw} 预设白名单中")
            else:
                sb_enum = SynthBackend(str(sb_raw))

        v_asset = item.get("vocal_model_or_ref") or top_vref
        if route == TrackRoute.VOCAL_RVC and v_asset not in valid_rvc:
            errors.append(f"轨道 {tid} RVC 模型 '{v_asset}' 不在 rvc_models 白名单中")
        elif route == TrackRoute.VOCAL_SEED_VC and v_asset not in valid_vcref:
            errors.append(f"轨道 {tid} Seed-VC 参考 '{v_asset}' 不在 vc_references 白名单中")

        eq = str(item.get("eq_preset") or "flat")
        if eq not in EQ_FILTERS:
            errors.append(f"轨道 {tid} eq_preset='{eq}' 非法")

        gm_prog = max(0, min(127, int(item.get("gm_program", t_info.gm_program))))
        entries.append(
            TrackArrangementEntry(
                track_id=tid,
                route=route,
                reason=str(item.get("reason") or "AI 风格化选色"),
                keep_original_stem=False,
                gm_program=gm_prog,
                is_drum=t_info.is_drum,
                soundfont_id=sf_id if sf_id in valid_sfs else default_sf,
                synth_backend=sb_enum,
                synth_preset=str(sp_raw) if sb_enum and sp_raw else None,
                vocal_model_or_ref=str(v_asset) if v_asset else None,
                vc_params=VocalVCParams(
                    f0_up_key=max(-24, min(24, int(item.get("f0_up_key", 0)))),
                    formant_shift=max(-2.0, min(2.0, float(item.get("formant_shift", 0.0)))),
                ),
                source_stem_relpath=stem_relpaths.get(tid) or stem_relpaths.get("other"),
                gain_db=max(-12.0, min(8.0, float(item.get("gain_db", 0.0)))),
                pan=max(-1.0, min(1.0, float(item.get("pan", 0.0)))),
                reverb_preset=rev,
                reverb_mix=max(0.0, min(0.75, float(item.get("reverb_mix", 0.2)))),
                eq_preset=eq if eq in EQ_FILTERS else "flat",
            )
        )

    missing = set(expected_tracks.keys()) - seen
    if missing:
        errors.append(f"缺少音轨配器定义: {sorted(missing)}")
    if errors:
        return None, errors

    return (
        RemakeArrangementPlan(
            version_name=str(raw.get("version_name") or "AI 风格重制版")[:120],
            style_prompt=style_prompt,
            rationale=str(raw.get("rationale") or ""),
            timbre_mode=timbre_mode,
            ai_provider=ai_provider,
            vocal_engine=v_eng,
            vocal_model_or_ref=str(top_vref) if top_vref else None,
            transpose_semitones=tr_semi,
            bpm_scale=bpm_sc,
            humanize_style=hum,
            output_format=output_format,
            tracks=entries,
        ),
        [],
    )


async def _query_single_llm(cfg: ResolvedAIProviderConfig, user_prompt: str) -> str:
    if cfg.provider == "gemini" and cfg.resolved_protocol() == "gemini_native":
        def _sync_call() -> str:
            from google import genai
            from google.genai import types

            root_url, api_ver = split_gemini_base_url(cfg.base_url)
            client = genai.Client(
                api_key=cfg.api_key,
                http_options=types.HttpOptions(base_url=root_url, api_version=api_ver),
            )
            contents_payload: list[Any] = [_ARRANGER_SYSTEM_PROMPT, user_prompt]
            resp = client.models.generate_content(
                model=cfg.model.removeprefix("models/"),
                contents=contents_payload,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            return resp.text or "{}"

        return await asyncio.to_thread(_sync_call)

    norm_base = normalize_openai_base_url(cfg.base_url)
    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
    body: dict[str, Any] = {
        "model": cfg.model,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _ARRANGER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(f"{norm_base}/chat/completions", headers=headers, json=body)
        if resp.status_code == 400 and ("temperature" in resp.text or "response_format" in resp.text):
            resp = await client.post(
                f"{norm_base}/chat/completions",
                headers=headers,
                json={"model": cfg.model, "messages": body["messages"]},
            )
    if resp.status_code != 200:
        raise PipelineError(
            ErrorCode.AI_PROVIDER_FAILED,
            f"AI 配器接口返回错误 ({resp.status_code}): {resp.text[:240]}",
        )
    return str(resp.json()["choices"][0]["message"]["content"])


async def generate_ai_arrangement_plan(
    *,
    settings: Settings,
    ai_store: AIProviderStore,
    ai_provider: Literal["gemini", "gpt63a"],
    style_prompt: str,
    note_index: NoteIndex,
    stem_relpaths: dict[str, str],
    catalog: TimbreCatalog,
    timbre_mode: TimbreMode = TimbreMode.AI_DRAFT_THEN_HUMAN,
    output_format: RemakeOutputFormat = RemakeOutputFormat.FLAC,
    preferred_vocal_engine: VocalEngine | None = None,
) -> RemakeArrangementPlan:
    """Generate & whitelist-verify a RemakeArrangementPlan using Gemini XOR GPT (1 self-repair retry, zero local fallback)."""
    cfg = ai_store.resolve(ai_provider, settings)
    label = "Gemini" if ai_provider == "gemini" else "GPT"
    if not cfg.configured:
        raise PipelineError(
            ErrorCode.AI_PROVIDER_UNCONFIGURED,
            f"{label} 尚未完成 Base URL / API Key / 模型配置，请先配置或切换为「纯手动选色」模式",
        )

    score_brief = {
        "bpm": note_index.bpm,
        "time_signature": note_index.time_signature,
        "key_fifths": note_index.key_fifths,
        "key_mode": note_index.key_mode,
        "duration_sec": note_index.duration_sec,
        "has_vocal_stem": "vocals" in stem_relpaths,
        "tracks": [t.model_dump() for t in note_index.tracks],
    }
    base_prompt = json.dumps(
        {
            "style_prompt": style_prompt,
            "preferred_vocal_engine": preferred_vocal_engine.value if preferred_vocal_engine else None,
            "score_summary": score_brief,
            "catalog": _catalog_whitelist_payload(catalog),
        },
        ensure_ascii=False,
    )

    last_errors: list[str] = []
    prompt = f"请按以下输入生成配器 JSON：\n{base_prompt}"
    for attempt in range(2):
        raw_text = await _query_single_llm(cfg, prompt)
        try:
            parsed = _extract_json_object(raw_text)
        except Exception as exc:
            last_errors = [f"JSON 解析失败: {exc}"]
        else:
            plan, errs = validate_ai_plan_against_catalog(
                parsed,
                catalog=catalog,
                note_index=note_index,
                stem_relpaths=stem_relpaths,
                style_prompt=style_prompt,
                ai_provider=ai_provider,
                timbre_mode=timbre_mode,
                output_format=output_format,
            )
            if plan is not None and not errs:
                return plan
            last_errors = errs

        if attempt == 0:
            prompt = (
                f"你上一次返回的配器方案存在以下白名单越界或结构错误：\n{json.dumps(last_errors, ensure_ascii=False)}\n"
                f"请严格从 catalog 白名单中重新选择真实存在的 ID 并返回完整修正后的 JSON：\n{base_prompt}"
            )

    raise PipelineError(
        ErrorCode.AI_ARRANGEMENT_INVALID,
        f"{label} 连续 2 次未能生成符合本地音色库白名单的配器方案（无本地模板降级）：{'; '.join(last_errors[:4])}",
    )
