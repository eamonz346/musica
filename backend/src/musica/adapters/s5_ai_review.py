"""Stage 5 Adapter: Dual-AI XOR Reviewer (Gemini multimodal SDK XOR gpt6.3a OpenAI-compatible)."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any, Literal, cast

import httpx

from musica.adapters.base import AdapterResult, BaseAdapter, PipelineError, StageContext
from musica.ai_providers import (
    AIProviderId,
    AIProviderStore,
    ResolvedAIProviderConfig,
    normalize_openai_base_url,
    split_gemini_base_url,
)
from musica.config import Settings
from musica.domain.enums import ErrorCode, IsolationMode, ReviewVerdict
from musica.domain.models import AdapterHealth, ReviewPackage
from musica.domain.patch import AIReviewReport, ScorePatch

_SYSTEM_PROMPT = """你是资深音乐制作人、乐理审计专家与歌词校对专家。请审查自动扒谱得到的乐谱草稿，输出严格合法的 JSON（不要输出 Markdown 代码块）。
JSON 格式必须为：
{
  "verdict": "PASS" 或 "FAIL",
  "confidence": 0.0 到 1.0,
  "summary": "简明中文审听/乐理/歌词校对结论",
  "flagged_measures": [存在可疑错音、节奏或歌词错误的小节号整数数组],
  "operations": [
    // 仅在 verdict 为 FAIL 或需要微调时填写，支持 op: update_note | delete_note | add_note | set_tempo | set_key_signature | set_time_signature
    // 音高示例: {"op": "update_note", "track_id": "piano", "note_id": "piano_m1_n01", "pitch_midi": 60, "reason": "修正音高"}
    // 改词示例: {"op": "update_note", "track_id": "vocals", "note_id": "vocals_m5_n02", "lyric": "盏", "reason": "修正同音/繁体错字"}
    // 清除幻觉歌词示例: {"op": "update_note", "track_id": "vocals", "note_id": "vocals_m20_n01", "clear_lyric": true, "reason": "清除明显识别幻觉"}
  ]
}
原则：
1. 乐理审计：结合多轨抽样音符（notes_sample）与钢琴卷帘图审查调性、速度、八度异常与明显鬼音。
2. 歌词校对：若 vocal_lyrics 非空，请逐句检查是否存在明显的 ASR 同音误字、简繁混杂或乱码（例如“动风波”→“东风破”、“一盞”→“一盏”）。若有 reference_lyrics，请以参考歌词修正同音错字；若无 reference_lyrics，请结合歌曲标题 title 与上下文语境修正确定性高的同音错字，使用 vocal_lyrics 中准确的 note_id 发出 update_note 操作。严禁凭空编造未演唱的新增段落，不要修改本就正确的字。
3. 如果整体音高、节奏、调性与歌词均合理，请返回 PASS；若存在明显错音、调性偏差或较多歌词错字，返回 FAIL 并提供精准可执行的 operations。"""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"AI response does not contain a JSON object: {raw_text[:200]}")
    return cast(dict[str, Any], json.loads(text[start : end + 1]))


def _balanced_notes_sample(ni: Any, total_cap: int = 240) -> list[dict[str, Any]]:
    """Sample notes across EVERY track instead of slicing ni.notes[:240] (which only captured bass)."""
    by_track: dict[str, list[Any]] = {}
    for n in ni.notes:
        by_track.setdefault(n.track_id, []).append(n)
    if not by_track:
        return []

    # Prioritize melodic/harmonic tracks first, allocate balanced per-track quotas
    track_order = sorted(
        by_track.keys(),
        key=lambda tid: ({"vocals": 0, "piano": 1, "guitar": 2, "other": 3, "bass": 4, "drums": 5}.get(tid.lower(), 10), tid),
    )
    per_track_base = max(24, total_cap // len(track_order))
    sampled: list[dict[str, Any]] = []
    for tid in track_order:
        t_notes = sorted(by_track[tid], key=lambda x: (x.start_sec, x.pitch_midi))
        if len(t_notes) <= per_track_base:
            chosen = t_notes
        else:
            # Uniformly stride across the full timeline so early, middle, and late measures are all visible
            step = len(t_notes) / per_track_base
            chosen = [t_notes[min(len(t_notes) - 1, int(i * step))] for i in range(per_track_base)]
        sampled.extend(n.model_dump() for n in chosen)
    return sampled[:total_cap]


def _compact_note_summary(
    pkg: ReviewPackage,
    *,
    title: str | None = None,
    reference_lyrics: str | None = None,
) -> str:
    ni = pkg.note_index
    lyric_notes = sorted(
        [n for n in ni.notes if n.lyric],
        key=lambda x: (x.start_sec, x.pitch_midi),
    )
    vocal_lyrics = [
        {
            "note_id": n.note_id,
            "track_id": n.track_id,
            "m": n.measure,
            "b": n.beat,
            "t": round(n.start_sec, 2),
            "p": n.pitch_midi,
            "lyric": n.lyric,
        }
        for n in lyric_notes[:600]
    ]
    ref_clean = (reference_lyrics or "").strip()
    compact: dict[str, Any] = {
        "title": title,
        "round": ni.round,
        "bpm": ni.bpm,
        "time_signature": ni.time_signature,
        "key_fifths": ni.key_fifths,
        "key_mode": ni.key_mode,
        "duration_sec": ni.duration_sec,
        "tracks": [t.model_dump() for t in ni.tracks],
        # Balanced multi-track sample so vocals/piano/bass/drums are all visible to the reviewer
        "notes_sample": _balanced_notes_sample(ni, total_cap=240),
        "total_notes": len(ni.notes),
        "lyrics_summary": pkg.lyrics_summary.model_dump() if pkg.lyrics_summary else None,
        "vocal_lyrics": vocal_lyrics,
    }
    if ref_clean:
        compact["reference_lyrics"] = ref_clean[:4000]
    return json.dumps(compact, ensure_ascii=False)


def _build_report(
    *,
    provider: Literal["gemini", "gpt63a"],
    model: str,
    round_num: int,
    parsed: dict[str, Any],
    raw_text: str,
) -> AIReviewReport:
    verdict_str = str(parsed.get("verdict", "PASS")).upper()
    verdict = ReviewVerdict.FAIL if verdict_str == "FAIL" else ReviewVerdict.PASS
    flagged = [int(m) for m in parsed.get("flagged_measures", []) if isinstance(m, int | float)]
    ops_raw = parsed.get("operations") or []
    summary = str(parsed.get("summary") or f"{provider} 校验完成")
    confidence = float(parsed.get("confidence", 0.85))
    confidence = max(0.0, min(1.0, confidence))

    suggested_patch: ScorePatch | None = None
    if ops_raw:
        source = cast(Literal["ai_gemini", "ai_gpt63a"], f"ai_{provider}")
        suggested_patch = ScorePatch.model_validate(
            {
                "source": source,
                "round": round_num,
                "verdict": verdict,
                "summary": summary,
                "flagged_measures": flagged,
                "operations": ops_raw,
            }
        )

    return AIReviewReport(
        provider=provider,
        model=model,
        round=round_num,
        verdict=verdict,
        confidence=confidence,
        summary=summary,
        flagged_measures=flagged,
        suggested_patch=suggested_patch,
        raw_notes=raw_text[:2000],
    )


def _call_gemini_sync(
    *,
    api_key: str,
    base_url: str,
    model: str,
    pkg: ReviewPackage,
    piano_roll_path: Path,
    audio_slice_path: Path | None,
    title: str | None = None,
    reference_lyrics: str | None = None,
) -> str:
    from google import genai
    from google.genai import types

    root_url, api_ver = split_gemini_base_url(base_url)
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(base_url=root_url, api_version=api_ver),
    )
    summary_json = _compact_note_summary(pkg, title=title, reference_lyrics=reference_lyrics)
    contents: list[Any] = [
        _SYSTEM_PROMPT,
        f"请进行多模态音谱比对、歌词校对与初筛修补。当前第 {pkg.round} 轮乐谱结构摘要：\n{summary_json}",
    ]
    if piano_roll_path.exists():
        contents.append(
            types.Part.from_bytes(data=piano_roll_path.read_bytes(), mime_type="image/png")
        )
    if audio_slice_path and audio_slice_path.exists() and audio_slice_path.stat().st_size <= 15_000_000:
        contents.append(
            types.Part.from_bytes(data=audio_slice_path.read_bytes(), mime_type="audio/wav")
        )

    response = client.models.generate_content(
        model=model.removeprefix("models/"),
        contents=contents,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return response.text or "{}"


async def _call_openai_compatible_async(
    *,
    api_key: str,
    base_url: str,
    model: str,
    pkg: ReviewPackage,
    piano_roll_path: Path,
    provider_label: str = "gpt",
    title: str | None = None,
    reference_lyrics: str | None = None,
) -> str:
    summary_json = _compact_note_summary(pkg, title=title, reference_lyrics=reference_lyrics)
    user_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"请进行乐理符号审计、歌词校对与初筛修补。当前第 {pkg.round} 轮乐谱结构摘要：\n"
                f"{summary_json}"
            ),
        }
    ]
    if piano_roll_path.exists():
        b64 = base64.b64encode(piano_roll_path.read_bytes()).decode("ascii")
        user_content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        )

    norm_base = normalize_openai_base_url(base_url)
    url = f"{norm_base}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(url, headers=headers, json=body)
        if resp.status_code == 400 and (
            "temperature" in resp.text or "response_format" in resp.text
        ):
            fallback_body = {
                "model": model,
                "messages": body["messages"],
            }
            resp = await client.post(url, headers=headers, json=fallback_body)
    if resp.status_code != 200:
        raise PipelineError(
            ErrorCode.AI_PROVIDER_FAILED,
            f"{provider_label} 接口返回错误 ({resp.status_code}): {resp.text[:300]}",
        )
    data = resp.json()
    return str(data["choices"][0]["message"]["content"])


class AIReviewAdapter(BaseAdapter):
    """Single-AI reviewer supporting Gemini XOR GPT via user-configured base_url, api_key, and model."""

    name = "ai_review_xor"
    stage = 5
    license_spdx = "Apache-2.0 (google-genai) + BSD-3-Clause (httpx)"
    isolation_mode = IsolationMode.REMOTE_API

    def __init__(self, ai_store: AIProviderStore | None = None) -> None:
        self._ai_store = ai_store

    def _resolve_provider(
        self, provider: AIProviderId, settings: Settings
    ) -> ResolvedAIProviderConfig:
        store = self._ai_store or AIProviderStore(settings.db_path)
        return store.resolve(provider, settings)

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        providers: list[str] = []
        gemini_cfg = self._resolve_provider("gemini", settings)
        gpt_cfg = self._resolve_provider("gpt63a", settings)
        if gemini_cfg.configured:
            providers.append(f"gemini ({gemini_cfg.model})")
        if gpt_cfg.configured:
            providers.append(f"gpt ({gpt_cfg.model})")
        return AdapterHealth(
            name=self.name,
            stage=self.stage,
            available=bool(providers),
            license_spdx=self.license_spdx,
            isolation_mode=self.isolation_mode,
            detail=(
                ", ".join(providers)
                if providers
                else "未配置 AI Base URL / Key / 模型（仅人工校验可用）"
            ),
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        provider_str = str(ctx.extra.get("provider", ""))
        if provider_str not in ("gemini", "gpt63a"):
            raise PipelineError(ErrorCode.INVALID_REVIEW_POLICY, f"非法 AI 提供商: {provider_str}")
        provider = cast(AIProviderId, provider_str)
        round_num = int(ctx.extra.get("round", ctx.round))

        pkg_path = ctx.job_dir / f"04_score_draft/round_{round_num}/review_package.json"
        pkg = ReviewPackage.model_validate(json.loads(pkg_path.read_text(encoding="utf-8")))
        piano_roll_path = ctx.abspath(pkg.piano_roll_relpath)
        slice_path = (
            ctx.abspath(pkg.slices[0].audio_relpath)
            if pkg.slices and pkg.slices[0].audio_relpath
            else ctx.abspath(pkg.normalized_audio_relpath)
        )

        cfg = self._resolve_provider(provider, ctx.settings)
        label = "Gemini" if provider == "gemini" else "GPT"
        if not cfg.base_url:
            raise PipelineError(
                ErrorCode.AI_PROVIDER_UNCONFIGURED,
                f"未配置 {label} 的 Base URL（无默认 URL，请先在 AI 模型配置中填写）",
            )
        if not cfg.api_key:
            raise PipelineError(
                ErrorCode.AI_PROVIDER_UNCONFIGURED,
                f"未配置 {label} 的 API Key",
            )
        if not cfg.model:
            raise PipelineError(
                ErrorCode.AI_PROVIDER_UNCONFIGURED,
                f"尚未为 {label} 选择要使用的模型，请先执行冒烟测试并选择模型",
            )

        song_title = Path(ctx.manifest.filename).stem or None
        ref_lyrics = ctx.manifest.config.lyrics.reference_lyrics if ctx.manifest.config.lyrics.enabled else None

        try:
            if provider == "gemini" and cfg.resolved_protocol() == "gemini_native":
                raw_text = await asyncio.to_thread(
                    _call_gemini_sync,
                    api_key=cfg.api_key,
                    base_url=cfg.base_url,
                    model=cfg.model,
                    pkg=pkg,
                    piano_roll_path=piano_roll_path,
                    audio_slice_path=slice_path,
                    title=song_title,
                    reference_lyrics=ref_lyrics,
                )
            else:
                raw_text = await _call_openai_compatible_async(
                    api_key=cfg.api_key,
                    base_url=cfg.base_url,
                    model=cfg.model,
                    pkg=pkg,
                    piano_roll_path=piano_roll_path,
                    provider_label=label,
                    title=song_title,
                    reference_lyrics=ref_lyrics,
                )
            parsed = _extract_json_object(raw_text)
            report = _build_report(
                provider=provider,
                model=cfg.model,
                round_num=round_num,
                parsed=parsed,
                raw_text=raw_text,
            )
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(ErrorCode.AI_PROVIDER_FAILED, f"{label} 校验调用失败: {exc}") from exc

        out_dir = ctx.job_dir / f"05_review/round_{round_num}"
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "ai_report.json"
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        return AdapterResult(
            success=True,
            artifacts={"ai_report": ctx.relpath(report_path)},
            metrics={"provider": provider, "model": cfg.model, "verdict": report.verdict.value},
        )
