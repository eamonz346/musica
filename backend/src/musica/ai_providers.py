"""Runtime AI provider configuration store (SQLite) & live smoke-test engine.

Design invariants:
- NO default base URLs for Gemini or GPT; users must provide their own endpoint.
- API keys are stored locally in SQLite and always masked in public API responses.
- Smoke test probes model discovery and executes a minimal live completion ping,
  returning discovered models so the user explicitly chooses which model to use.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from musica.config import Settings
from musica.domain.models import utc_now_iso

AIProviderId = Literal["gemini", "gpt63a"]
AIProtocol = Literal["auto", "gemini_native", "openai_compatible"]
ResolvedProtocol = Literal["gemini_native", "openai_compatible"]

_AI_PROVIDER_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ai_provider_configs (
    provider TEXT PRIMARY KEY,
    base_url TEXT NOT NULL DEFAULT '',
    api_key TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    api_protocol TEXT NOT NULL DEFAULT 'auto',
    available_models_json TEXT NOT NULL DEFAULT '[]',
    last_smoke_test_json TEXT,
    updated_at TEXT NOT NULL
);
"""

_NON_CHAT_KEYWORDS = (
    "embedding",
    "embed",
    "whisper",
    "tts",
    "dall-e",
    "imagen",
    "veo",
    "moderation",
    "transcribe",
    "rerank",
    "realtime",
    "audio-preview",
    "aqa",
    "bison",
    "gecko",
    "text-babbage",
    "text-curie",
    "text-davinci",
    "davinci-002",
    "babbage-002",
)


def validate_base_url(raw_url: str) -> str:
    """Validate and normalize a user-supplied base URL (never falls back to any default)."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Base URL 不能为空（系统不提供默认 URL，请手动填写）")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Base URL 格式无效，必须以 http:// 或 https:// 开头并包含合法主机名")
    return cleaned.rstrip("/")


def normalize_openai_base_url(raw_url: str) -> str:
    """Normalize an OpenAI-compatible base URL (strips accidental endpoint suffixes)."""
    cleaned = validate_base_url(raw_url)
    for suffix in ("/chat/completions", "/models"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
    return cleaned


def split_gemini_base_url(raw_url: str) -> tuple[str, str]:
    """Split a Gemini native base URL into (root_url, api_version)."""
    cleaned = validate_base_url(raw_url)
    if cleaned.endswith("/models"):
        cleaned = cleaned[: -len("/models")].rstrip("/")
    if cleaned.endswith("/v1beta"):
        return cleaned[: -len("/v1beta")].rstrip("/"), "v1beta"
    if cleaned.endswith("/v1"):
        return cleaned[: -len("/v1")].rstrip("/"), "v1"
    return cleaned, "v1beta"


def mask_api_key(api_key: str) -> str:
    """Mask an API key for safe display in responses and UI."""
    key = api_key.strip()
    if not key:
        return ""
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:4]}••••{key[-4:]}"


def _is_non_chat_model(model_id: str) -> bool:
    low = model_id.lower()
    return any(kw in low for kw in _NON_CHAT_KEYWORDS)


def _matches_provider_family(provider: AIProviderId, model_id: str) -> bool:
    low = model_id.lower()
    if provider == "gemini":
        return "gemini" in low
    return (
        "gpt" in low
        or low.startswith(("o1", "o3", "o4", "chatgpt"))
        or "/gpt" in low
        or "/o1" in low
        or "/o3" in low
        or "/o4" in low
    )


def rank_discovered_models(provider: AIProviderId, raw_models: list[str]) -> tuple[list[str], list[str]]:
    """Deduplicate models and compute provider-relevant recommended chat models."""
    seen: set[str] = set()
    all_models: list[str] = []
    for item in raw_models:
        m = item.strip()
        if m and m not in seen:
            seen.add(m)
            all_models.append(m)

    recommended = [
        m for m in all_models if _matches_provider_family(provider, m) and not _is_non_chat_model(m)
    ]

    def _rec_sort_key(model_id: str) -> tuple[int, str]:
        low = model_id.lower()
        if provider == "gemini":
            if "2.5-pro" in low:
                return (0, low)
            if "2.5-flash" in low:
                return (1, low)
            if "2.0" in low:
                return (2, low)
            if "pro" in low:
                return (3, low)
            if "flash" in low:
                return (4, low)
            return (5, low)
        # GPT ordering
        if "gpt-4o" in low and "mini" not in low:
            return (0, low)
        if "gpt-4.1" in low and "mini" not in low:
            return (1, low)
        if "gpt-5" in low:
            return (2, low)
        if "gpt6.3" in low:
            return (3, low)
        if "mini" in low:
            return (4, low)
        return (5, low)

    recommended.sort(key=_rec_sort_key)

    # Place recommended models first in available_models while keeping every model selectable
    rec_set = set(recommended)
    others = sorted((m for m in all_models if m not in rec_set), key=str.lower)
    ordered_all = recommended + others
    return ordered_all, recommended


def _pick_probe_model(provider: AIProviderId, all_models: list[str], recommended: list[str]) -> str | None:
    """Pick a fast, sensible candidate model for the smoke-test ping when user hasn't chosen one yet."""
    if recommended:
        # Prefer lightweight flash/mini variant for quick smoke ping if present
        for m in recommended:
            low = m.lower()
            if provider == "gemini" and "flash" in low and "lite" not in low:
                return m
            if provider == "gpt63a" and "mini" in low:
                return m
        return recommended[0]
    for m in all_models:
        if not _is_non_chat_model(m):
            return m
    return all_models[0] if all_models else None


class SmokeTestResult(BaseModel):
    """Result of an AI provider connectivity + model discovery + inference smoke test."""

    provider: AIProviderId
    ok: bool
    models_discovered: bool = False
    protocol_used: ResolvedProtocol | None = None
    base_url: str
    latency_ms: int | None = None
    tested_model: str | None = None
    reply_preview: str | None = None
    available_models: list[str] = Field(default_factory=list)
    recommended_models: list[str] = Field(default_factory=list)
    detail: str = ""
    error: str | None = None
    tested_at: str = Field(default_factory=utc_now_iso)


class AIProviderPublicConfig(BaseModel):
    """Public view of an AI provider configuration (API key is always masked)."""

    provider: AIProviderId
    base_url: str = ""
    has_api_key: bool = False
    api_key_masked: str = ""
    model: str = ""
    api_protocol: AIProtocol = "auto"
    available_models: list[str] = Field(default_factory=list)
    configured: bool = False
    source: Literal["db", "env", "none"] = "none"
    last_smoke_test: SmokeTestResult | None = None
    updated_at: str | None = None


class AIProviderUpdateRequest(BaseModel):
    """Payload to save or update an AI provider's base_url, api_key, and selected model."""

    base_url: str = ""
    api_key: str | None = None
    copy_api_key_from: AIProviderId | None = None
    clear_api_key: bool = False
    model: str = ""
    api_protocol: AIProtocol | None = None
    available_models: list[str] | None = None
    last_smoke_test: SmokeTestResult | None = None


class AIProviderSmokeTestRequest(BaseModel):
    """Payload to run a live smoke test before the user picks a model."""

    base_url: str
    api_key: str | None = None
    copy_api_key_from: AIProviderId | None = None
    model: str | None = None
    api_protocol: AIProtocol = "auto"


@dataclass
class ResolvedAIProviderConfig:
    """Internal runtime config carrying raw credentials for Stage 5 execution."""

    provider: AIProviderId
    base_url: str
    api_key: str
    model: str
    api_protocol: AIProtocol
    available_models: list[str]
    source: Literal["db", "env", "none"]
    last_smoke_test: SmokeTestResult | None
    updated_at: str | None

    @property
    def configured(self) -> bool:
        return bool(self.base_url.strip() and self.api_key.strip() and self.model.strip())

    def resolved_protocol(self) -> ResolvedProtocol:
        if self.provider == "gpt63a":
            return "openai_compatible"
        if self.api_protocol in ("gemini_native", "openai_compatible"):
            return self.api_protocol
        if self.last_smoke_test and self.last_smoke_test.protocol_used:
            return self.last_smoke_test.protocol_used
        low = self.base_url.lower().rstrip("/")
        if low.endswith("/v1") and "googleapis.com" not in low:
            return "openai_compatible"
        return "gemini_native"

    def to_public(self) -> AIProviderPublicConfig:
        return AIProviderPublicConfig(
            provider=self.provider,
            base_url=self.base_url,
            has_api_key=bool(self.api_key.strip()),
            api_key_masked=mask_api_key(self.api_key),
            model=self.model,
            api_protocol=self.api_protocol if self.provider == "gemini" else "openai_compatible",
            available_models=list(self.available_models),
            configured=self.configured,
            source=self.source,
            last_smoke_test=self.last_smoke_test,
            updated_at=self.updated_at,
        )


class AIProviderStore:
    """Thread-safe SQLite store for user-configured AI provider credentials & chosen models."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_AI_PROVIDER_SCHEMA_SQL)

    def _get_row(self, provider: AIProviderId) -> sqlite3.Row | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM ai_provider_configs WHERE provider = ?", (provider,)
            ).fetchone()
        return cast(sqlite3.Row | None, row)

    def _env_fallback(self, provider: AIProviderId, settings: Settings) -> ResolvedAIProviderConfig:
        if provider == "gemini":
            base_url = (settings.gemini_base_url or "").strip().rstrip("/")
            api_key = (settings.gemini_api_key or "").strip()
            model = (settings.gemini_model or "").strip()
            protocol: AIProtocol = "auto"
        else:
            base_url = (settings.gpt63a_base_url or "").strip().rstrip("/")
            api_key = (settings.gpt63a_api_key or "").strip()
            model = (settings.gpt63a_model or "").strip()
            protocol = "openai_compatible"

        has_any = bool(base_url or api_key or model)
        return ResolvedAIProviderConfig(
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model=model,
            api_protocol=protocol,
            available_models=[model] if model else [],
            source="env" if has_any else "none",
            last_smoke_test=None,
            updated_at=None,
        )

    def resolve(self, provider: AIProviderId, settings: Settings) -> ResolvedAIProviderConfig:
        row = self._get_row(provider)
        if row is None:
            return self._env_fallback(provider, settings)

        avail_raw = row["available_models_json"] or "[]"
        try:
            available_models = [str(m) for m in json.loads(avail_raw) if str(m).strip()]
        except Exception:
            available_models = []

        smoke_raw = row["last_smoke_test_json"]
        last_smoke: SmokeTestResult | None = None
        if smoke_raw:
            try:
                last_smoke = SmokeTestResult.model_validate(json.loads(smoke_raw))
            except Exception:
                last_smoke = None

        raw_proto = str(row["api_protocol"] or "auto")
        if provider == "gpt63a":
            protocol: AIProtocol = "openai_compatible"
        elif raw_proto in ("auto", "gemini_native", "openai_compatible"):
            protocol = cast(AIProtocol, raw_proto)
        else:
            protocol = "auto"

        base_url = str(row["base_url"] or "").strip()
        api_key = str(row["api_key"] or "").strip()
        model = str(row["model"] or "").strip()
        has_any = bool(base_url or api_key or model)

        return ResolvedAIProviderConfig(
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model=model,
            api_protocol=protocol,
            available_models=available_models,
            source="db" if has_any else "none",
            last_smoke_test=last_smoke,
            updated_at=str(row["updated_at"]) if row["updated_at"] else None,
        )

    def get_public(self, provider: AIProviderId, settings: Settings) -> AIProviderPublicConfig:
        return self.resolve(provider, settings).to_public()

    def list_public(self, settings: Settings) -> dict[str, AIProviderPublicConfig]:
        return {
            "gemini": self.get_public("gemini", settings),
            "gpt63a": self.get_public("gpt63a", settings),
        }

    def upsert(
        self,
        provider: AIProviderId,
        req: AIProviderUpdateRequest,
        settings: Settings,
    ) -> AIProviderPublicConfig:
        existing = self.resolve(provider, settings)

        base_url = req.base_url.strip()
        if base_url:
            base_url = validate_base_url(base_url)

        if req.clear_api_key:
            api_key = ""
        elif req.api_key is not None and req.api_key.strip():
            api_key = req.api_key.strip()
        elif req.copy_api_key_from is not None:
            source_cfg = self.resolve(req.copy_api_key_from, settings)
            api_key = source_cfg.api_key
        else:
            api_key = existing.api_key

        model = req.model.strip()

        if provider == "gpt63a":
            protocol: AIProtocol = "openai_compatible"
        elif req.api_protocol is not None:
            protocol = req.api_protocol
        else:
            protocol = existing.api_protocol

        if req.available_models is not None:
            available_models, _ = rank_discovered_models(provider, req.available_models)
        else:
            available_models = list(existing.available_models)
        if model and model not in available_models:
            available_models = [model, *available_models]

        last_smoke = req.last_smoke_test if req.last_smoke_test is not None else existing.last_smoke_test
        smoke_json = last_smoke.model_dump_json() if last_smoke is not None else None
        now = utc_now_iso()

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ai_provider_configs (
                    provider, base_url, api_key, model, api_protocol,
                    available_models_json, last_smoke_test_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    base_url=excluded.base_url,
                    api_key=excluded.api_key,
                    model=excluded.model,
                    api_protocol=excluded.api_protocol,
                    available_models_json=excluded.available_models_json,
                    last_smoke_test_json=excluded.last_smoke_test_json,
                    updated_at=excluded.updated_at
                """,
                (
                    provider,
                    base_url,
                    api_key,
                    model,
                    protocol,
                    json.dumps(available_models, ensure_ascii=False),
                    smoke_json,
                    now,
                ),
            )

        return self.get_public(provider, settings)

    def clear(self, provider: AIProviderId, settings: Settings) -> AIProviderPublicConfig:
        """Persist an explicit empty override so the provider becomes unconfigured."""
        now = utc_now_iso()
        protocol: AIProtocol = "openai_compatible" if provider == "gpt63a" else "auto"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ai_provider_configs (
                    provider, base_url, api_key, model, api_protocol,
                    available_models_json, last_smoke_test_json, updated_at
                ) VALUES (?, '', '', '', ?, '[]', NULL, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    base_url='',
                    api_key='',
                    model='',
                    api_protocol=excluded.api_protocol,
                    available_models_json='[]',
                    last_smoke_test_json=NULL,
                    updated_at=excluded.updated_at
                """,
                (provider, protocol, now),
            )
        return self.get_public(provider, settings)


def _extract_openai_message_text(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(block.get("text", "")).strip()
            for block in content
            if isinstance(block, dict) and block.get("text")
        ]
        joined = " ".join(p for p in parts if p).strip()
        if joined:
            return joined
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    return ""


def _extract_gemini_native_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, dict):
        return ""
    content = first.get("content")
    if not isinstance(content, dict):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    texts = [str(p.get("text", "")).strip() for p in parts if isinstance(p, dict) and p.get("text")]
    return " ".join(t for t in texts if t).strip()


def _format_http_error(resp: httpx.Response) -> str:
    snippet = resp.text.strip().replace("\n", " ")[:240]
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                snippet = str(err["message"])[:240]
            elif isinstance(err, str):
                snippet = err[:240]
            elif body.get("message"):
                snippet = str(body["message"])[:240]
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {snippet}" if snippet else f"HTTP {resp.status_code}"


async def _smoke_test_openai_compatible(
    *,
    provider: AIProviderId,
    base_url: str,
    api_key: str,
    requested_model: str | None,
    client: httpx.AsyncClient,
) -> tuple[SmokeTestResult, bool]:
    """Run model discovery + chat completion smoke test against an OpenAI-compatible endpoint.

    Returns (SmokeTestResult, is_network_error).
    """
    norm_base = normalize_openai_base_url(base_url)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    available_models: list[str] = []
    recommended_models: list[str] = []
    models_discovered = False
    list_error: str | None = None

    try:
        list_resp = await client.get(f"{norm_base}/models", headers=headers, timeout=8.0)
    except httpx.HTTPError as exc:
        return (
            SmokeTestResult(
                provider=provider,
                ok=False,
                protocol_used="openai_compatible",
                base_url=norm_base,
                detail="无法连接到 Base URL",
                error=f"网络连接失败: {exc}",
            ),
            True,
        )

    if list_resp.status_code == 200:
        try:
            payload = list_resp.json()
            raw_items = payload.get("data") if isinstance(payload, dict) else None
            if isinstance(raw_items, list):
                ids = [str(item["id"]) for item in raw_items if isinstance(item, dict) and item.get("id")]
                available_models, recommended_models = rank_discovered_models(provider, ids)
                models_discovered = bool(available_models)
        except Exception as exc:
            list_error = f"模型列表解析失败: {exc}"
    elif list_resp.status_code in (401, 403):
        return (
            SmokeTestResult(
                provider=provider,
                ok=False,
                protocol_used="openai_compatible",
                base_url=norm_base,
                detail="API Key 鉴权失败",
                error=_format_http_error(list_resp),
            ),
            False,
        )
    else:
        list_error = _format_http_error(list_resp)

    target_model = (requested_model or "").strip() or _pick_probe_model(
        provider, available_models, recommended_models
    )
    if not target_model:
        return (
            SmokeTestResult(
                provider=provider,
                ok=False,
                models_discovered=models_discovered,
                protocol_used="openai_compatible",
                base_url=norm_base,
                available_models=available_models,
                recommended_models=recommended_models,
                detail="未获取到可用模型列表，请手动输入模型名称后重试冒烟测试",
                error=list_error or "模型列表为空",
            ),
            False,
        )

    chat_url = f"{norm_base}/chat/completions"
    low_model = target_model.lower()
    is_reasoning_model = (
        low_model.startswith(("o1", "o3", "o4"))
        or "/o1" in low_model
        or "/o3" in low_model
        or "/o4" in low_model
        or "gpt-5" in low_model
        or "gpt-6" in low_model
        or "gpt6" in low_model
    )
    if is_reasoning_model:
        req_body: dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": "user", "content": "Reply with OK only."}],
            "max_completion_tokens": 32,
        }
    else:
        req_body = {
            "model": target_model,
            "messages": [{"role": "user", "content": "Reply with OK only."}],
            "max_tokens": 16,
            "temperature": 0,
        }

    t0 = time.perf_counter()
    try:
        chat_resp = await client.post(chat_url, headers=headers, json=req_body, timeout=12.0)
        # Fallback if endpoint rejects max_tokens / max_completion_tokens / temperature
        if chat_resp.status_code == 400 and (
            "max_completion_tokens" in chat_resp.text
            or "max_tokens" in chat_resp.text
            or "temperature" in chat_resp.text
        ):
            retry_body: dict[str, Any] = {
                "model": target_model,
                "messages": [{"role": "user", "content": "Reply with OK only."}],
            }
            if is_reasoning_model:
                retry_body["max_tokens"] = 16
            else:
                retry_body["max_completion_tokens"] = 32
            chat_resp = await client.post(chat_url, headers=headers, json=retry_body, timeout=12.0)
    except httpx.HTTPError as exc:
        return (
            SmokeTestResult(
                provider=provider,
                ok=False,
                models_discovered=models_discovered,
                protocol_used="openai_compatible",
                base_url=norm_base,
                tested_model=target_model,
                available_models=available_models,
                recommended_models=recommended_models,
                detail=f"模型 {target_model} 冒烟请求网络失败",
                error=f"网络连接失败: {exc}",
            ),
            True,
        )

    latency_ms = max(1, int((time.perf_counter() - t0) * 1000))

    if chat_resp.status_code != 200:
        err_msg = _format_http_error(chat_resp)
        detail = (
            f"已发现 {len(available_models)} 个模型，但探测模型 {target_model} 调用失败；请在下方手动选择您有权限的模型后重试"
            if models_discovered
            else f"模型 {target_model} 冒烟测试失败"
        )
        return (
            SmokeTestResult(
                provider=provider,
                ok=False,
                models_discovered=models_discovered,
                protocol_used="openai_compatible",
                base_url=norm_base,
                latency_ms=latency_ms,
                tested_model=target_model,
                available_models=available_models,
                recommended_models=recommended_models,
                detail=detail,
                error=err_msg,
            ),
            False,
        )

    try:
        chat_data = chat_resp.json()
    except Exception as exc:
        return (
            SmokeTestResult(
                provider=provider,
                ok=False,
                models_discovered=models_discovered,
                protocol_used="openai_compatible",
                base_url=norm_base,
                latency_ms=latency_ms,
                tested_model=target_model,
                available_models=available_models,
                recommended_models=recommended_models,
                detail="接口返回了非 JSON 响应（可能不是 OpenAI 兼容端点）",
                error=str(exc),
            ),
            False,
        )

    if not isinstance(chat_data, dict) or not isinstance(chat_data.get("choices"), list):
        return (
            SmokeTestResult(
                provider=provider,
                ok=False,
                models_discovered=models_discovered,
                protocol_used="openai_compatible",
                base_url=norm_base,
                latency_ms=latency_ms,
                tested_model=target_model,
                available_models=available_models,
                recommended_models=recommended_models,
                detail="响应结构缺少 choices 字段，可能与 OpenAI 兼容协议不匹配",
                error=str(chat_data)[:240],
            ),
            False,
        )

    reply = _extract_openai_message_text(chat_data) or "(空回复，但接口返回 200)"
    if target_model not in available_models:
        available_models = [target_model, *available_models]
    detail = (
        f"冒烟测试通过（OpenAI 兼容 · {latency_ms}ms），共发现 {len(available_models)} 个模型，请选择要使用的模型"
        if models_discovered
        else f"冒烟测试通过（OpenAI 兼容 · {latency_ms}ms），模型 {target_model} 可用"
    )
    return (
        SmokeTestResult(
            provider=provider,
            ok=True,
            models_discovered=models_discovered,
            protocol_used="openai_compatible",
            base_url=norm_base,
            latency_ms=latency_ms,
            tested_model=target_model,
            reply_preview=reply[:120],
            available_models=available_models,
            recommended_models=recommended_models,
            detail=detail,
        ),
        False,
    )


async def _smoke_test_gemini_native(
    *,
    base_url: str,
    api_key: str,
    requested_model: str | None,
    client: httpx.AsyncClient,
) -> tuple[SmokeTestResult, bool]:
    """Run model discovery + generateContent smoke test against a Gemini native endpoint."""
    root, api_ver = split_gemini_base_url(base_url)
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}

    available_models: list[str] = []
    recommended_models: list[str] = []
    models_discovered = False
    list_error: str | None = None

    try:
        list_resp = await client.get(
            f"{root}/{api_ver}/models",
            params={"pageSize": 200},
            headers=headers,
            timeout=8.0,
        )
    except httpx.HTTPError as exc:
        return (
            SmokeTestResult(
                provider="gemini",
                ok=False,
                protocol_used="gemini_native",
                base_url=base_url.rstrip("/"),
                detail="无法连接到 Gemini Base URL",
                error=f"网络连接失败: {exc}",
            ),
            True,
        )

    if list_resp.status_code == 200:
        try:
            payload = list_resp.json()
            raw_items = payload.get("models") if isinstance(payload, dict) else None
            if isinstance(raw_items, list):
                ids: list[str] = []
                for item in raw_items:
                    if not isinstance(item, dict) or not item.get("name"):
                        continue
                    methods = item.get("supportedGenerationMethods")
                    if isinstance(methods, list) and "generateContent" not in methods:
                        continue
                    name = str(item["name"]).removeprefix("models/").strip()
                    if name:
                        ids.append(name)
                available_models, recommended_models = rank_discovered_models("gemini", ids)
                models_discovered = bool(available_models)
        except Exception as exc:
            list_error = f"Gemini 模型列表解析失败: {exc}"
    else:
        list_error = _format_http_error(list_resp)

    req_clean = (requested_model or "").strip().removeprefix("models/")
    target_model = req_clean or _pick_probe_model("gemini", available_models, recommended_models)
    if not target_model:
        return (
            SmokeTestResult(
                provider="gemini",
                ok=False,
                models_discovered=models_discovered,
                protocol_used="gemini_native",
                base_url=base_url.rstrip("/"),
                available_models=available_models,
                recommended_models=recommended_models,
                detail="未获取到 Gemini 原生模型列表",
                error=list_error or "模型列表为空",
            ),
            False,
        )

    gen_url = f"{root}/{api_ver}/models/{target_model}:generateContent"
    gen_body: dict[str, Any] = {
        "contents": [{"parts": [{"text": "Reply with OK only."}]}],
        "generationConfig": {"maxOutputTokens": 16},
    }

    t0 = time.perf_counter()
    try:
        gen_resp = await client.post(gen_url, headers=headers, json=gen_body, timeout=12.0)
    except httpx.HTTPError as exc:
        return (
            SmokeTestResult(
                provider="gemini",
                ok=False,
                models_discovered=models_discovered,
                protocol_used="gemini_native",
                base_url=base_url.rstrip("/"),
                tested_model=target_model,
                available_models=available_models,
                recommended_models=recommended_models,
                detail=f"Gemini 模型 {target_model} 冒烟请求网络失败",
                error=f"网络连接失败: {exc}",
            ),
            True,
        )

    latency_ms = max(1, int((time.perf_counter() - t0) * 1000))

    if gen_resp.status_code != 200:
        err_msg = _format_http_error(gen_resp)
        detail = (
            f"已发现 {len(available_models)} 个 Gemini 模型，但探测模型 {target_model} 调用失败；请在下方选择可用模型后重试"
            if models_discovered
            else f"Gemini 模型 {target_model} 冒烟测试失败"
        )
        return (
            SmokeTestResult(
                provider="gemini",
                ok=False,
                models_discovered=models_discovered,
                protocol_used="gemini_native",
                base_url=base_url.rstrip("/"),
                latency_ms=latency_ms,
                tested_model=target_model,
                available_models=available_models,
                recommended_models=recommended_models,
                detail=detail,
                error=err_msg,
            ),
            False,
        )

    try:
        gen_data = gen_resp.json()
    except Exception as exc:
        return (
            SmokeTestResult(
                provider="gemini",
                ok=False,
                models_discovered=models_discovered,
                protocol_used="gemini_native",
                base_url=base_url.rstrip("/"),
                latency_ms=latency_ms,
                tested_model=target_model,
                available_models=available_models,
                recommended_models=recommended_models,
                detail="Gemini 接口返回了非 JSON 响应",
                error=str(exc),
            ),
            False,
        )

    if not isinstance(gen_data, dict) or not isinstance(gen_data.get("candidates"), list):
        return (
            SmokeTestResult(
                provider="gemini",
                ok=False,
                models_discovered=models_discovered,
                protocol_used="gemini_native",
                base_url=base_url.rstrip("/"),
                latency_ms=latency_ms,
                tested_model=target_model,
                available_models=available_models,
                recommended_models=recommended_models,
                detail="响应缺少 candidates 字段，可能与 Gemini 原生协议不匹配",
                error=str(gen_data)[:240],
            ),
            False,
        )

    reply = _extract_gemini_native_text(gen_data) or "(空回复，但接口返回 200)"
    if target_model not in available_models:
        available_models = [target_model, *available_models]
    detail = (
        f"冒烟测试通过（Gemini 原生 · {latency_ms}ms），共发现 {len(available_models)} 个模型，请选择要使用的模型"
        if models_discovered
        else f"冒烟测试通过（Gemini 原生 · {latency_ms}ms），模型 {target_model} 可用"
    )
    return (
        SmokeTestResult(
            provider="gemini",
            ok=True,
            models_discovered=models_discovered,
            protocol_used="gemini_native",
            base_url=base_url.rstrip("/"),
            latency_ms=latency_ms,
            tested_model=target_model,
            reply_preview=reply[:120],
            available_models=available_models,
            recommended_models=recommended_models,
            detail=detail,
        ),
        False,
    )


async def run_ai_provider_smoke_test(
    *,
    provider: AIProviderId,
    base_url: str,
    api_key: str,
    model: str | None = None,
    api_protocol: AIProtocol = "auto",
    transport: httpx.AsyncBaseTransport | None = None,
) -> SmokeTestResult:
    """Execute a live smoke test for Gemini or GPT using strictly user-supplied base_url & api_key."""
    clean_url = validate_base_url(base_url)
    clean_key = api_key.strip()
    if not clean_key:
        raise ValueError("API Key 不能为空")

    client_kwargs: dict[str, Any] = {
        "follow_redirects": True,
        "timeout": httpx.Timeout(12.0, connect=5.0),
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:
        if provider == "gpt63a":
            res, _ = await _smoke_test_openai_compatible(
                provider="gpt63a",
                base_url=clean_url,
                api_key=clean_key,
                requested_model=model,
                client=client,
            )
            return res

        # Gemini supports both Gemini native and OpenAI-compatible relays
        if api_protocol == "gemini_native":
            res, _ = await _smoke_test_gemini_native(
                base_url=clean_url,
                api_key=clean_key,
                requested_model=model,
                client=client,
            )
            return res

        if api_protocol == "openai_compatible":
            res, _ = await _smoke_test_openai_compatible(
                provider="gemini",
                base_url=clean_url,
                api_key=clean_key,
                requested_model=model,
                client=client,
            )
            return res

        # Auto protocol detection for Gemini
        low = clean_url.lower()
        prefer_openai = (
            low.endswith("/v1") or low.endswith("/v1/chat/completions")
        ) and "googleapis.com" not in low

        if prefer_openai:
            primary, is_net_err = await _smoke_test_openai_compatible(
                provider="gemini",
                base_url=clean_url,
                api_key=clean_key,
                requested_model=model,
                client=client,
            )
            if primary.ok or primary.models_discovered or is_net_err:
                return primary
            secondary, _ = await _smoke_test_gemini_native(
                base_url=clean_url,
                api_key=clean_key,
                requested_model=model,
                client=client,
            )
        else:
            primary, is_net_err = await _smoke_test_gemini_native(
                base_url=clean_url,
                api_key=clean_key,
                requested_model=model,
                client=client,
            )
            if primary.ok or primary.models_discovered or is_net_err:
                return primary
            secondary, _ = await _smoke_test_openai_compatible(
                provider="gemini",
                base_url=clean_url,
                api_key=clean_key,
                requested_model=model,
                client=client,
            )

        if secondary.ok or secondary.models_discovered:
            return secondary
        return primary
