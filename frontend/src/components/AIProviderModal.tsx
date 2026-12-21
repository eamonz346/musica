import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import {
  api,
  type AIProtocol,
  type AIProviderId,
  type AIProviderPublicConfig,
  type SmokeTestResult,
} from "../api/client";

interface ProviderDraft {
  baseUrl: string;
  apiKey: string;
  copyApiKeyFrom: AIProviderId | null;
  model: string;
  apiProtocol: AIProtocol;
  availableModels: string[];
  recommendedModels: string[];
  smokeResult: SmokeTestResult | null;
  modelSearch: string;
  showAllModels: boolean;
  showKey: boolean;
  hydrated: boolean;
}

function emptyDraft(provider: AIProviderId): ProviderDraft {
  return {
    baseUrl: "",
    apiKey: "",
    copyApiKeyFrom: null,
    model: "",
    apiProtocol: provider === "gpt63a" ? "openai_compatible" : "auto",
    availableModels: [],
    recommendedModels: [],
    smokeResult: null,
    modelSearch: "",
    showAllModels: false,
    showKey: false,
    hydrated: false,
  };
}

function hydrateDraft(provider: AIProviderId, cfg?: AIProviderPublicConfig): ProviderDraft {
  if (!cfg) return emptyDraft(provider);
  const smoke = cfg.last_smoke_test ?? null;
  const available = cfg.available_models ?? [];
  const recommended = smoke?.recommended_models ?? [];
  return {
    baseUrl: cfg.base_url ?? "",
    apiKey: "",
    copyApiKeyFrom: null,
    model: cfg.model ?? "",
    apiProtocol:
      provider === "gpt63a"
        ? "openai_compatible"
        : ((cfg.api_protocol as AIProtocol | undefined) ?? "auto"),
    availableModels: available,
    recommendedModels: recommended,
    smokeResult: smoke,
    modelSearch: "",
    showAllModels: recommended.length === 0,
    showKey: false,
    hydrated: true,
  };
}

function protocolLabel(protocol?: string | null): string {
  if (protocol === "gemini_native") return "Gemini 原生协议";
  if (protocol === "openai_compatible") return "OpenAI 兼容协议";
  return "自动识别";
}

const PROVIDER_META: Record<
  AIProviderId,
  { name: string; subtitle: string; badge: string }
> = {
  gemini: {
    name: "Gemini",
    subtitle: "支持 Gemini 原生代理或 OpenAI 兼容中转站",
    badge: "多模态 / 乐理校验",
  },
  gpt63a: {
    name: "GPT",
    subtitle: "支持任意 OpenAI-Compatible 接口端点",
    badge: "OpenAI 兼容",
  },
};

interface AIProviderModalProps {
  open: boolean;
  initialProvider?: AIProviderId;
  onClose: () => void;
}

export function AIProviderModal({
  open,
  initialProvider = "gemini",
  onClose,
}: AIProviderModalProps) {
  const qc = useQueryClient();
  const [activeProvider, setActiveProvider] = useState<AIProviderId>(initialProvider);
  const [drafts, setDrafts] = useState<Record<AIProviderId, ProviderDraft>>({
    gemini: emptyDraft("gemini"),
    gpt63a: emptyDraft("gpt63a"),
  });
  const [notice, setNotice] = useState<{ type: "success" | "error"; text: string } | null>(null);

  useEffect(() => {
    if (open) {
      setActiveProvider(initialProvider);
      setNotice(null);
    }
  }, [open, initialProvider]);

  const providersQuery = useQuery({
    queryKey: ["ai-providers"],
    queryFn: api.getAIProviders,
    enabled: open,
  });

  // Hydrate drafts once when modal opens and server data arrives
  useEffect(() => {
    if (!open || !providersQuery.data) return;
    setDrafts((prev) => ({
      gemini: prev.gemini.hydrated
        ? prev.gemini
        : hydrateDraft("gemini", providersQuery.data.gemini),
      gpt63a: prev.gpt63a.hydrated
        ? prev.gpt63a
        : hydrateDraft("gpt63a", providersQuery.data.gpt63a),
    }));
  }, [open, providersQuery.data]);

  // Reset hydration flags when modal closes so next open reloads fresh server state
  useEffect(() => {
    if (!open) {
      setDrafts({
        gemini: emptyDraft("gemini"),
        gpt63a: emptyDraft("gpt63a"),
      });
      setNotice(null);
    }
  }, [open]);

  const otherProvider: AIProviderId = activeProvider === "gemini" ? "gpt63a" : "gemini";
  const draft = drafts[activeProvider];
  const otherDraft = drafts[otherProvider];
  const serverCfg = providersQuery.data?.[activeProvider];
  const otherServerCfg = providersQuery.data?.[otherProvider];

  const updateDraft = (provider: AIProviderId, patch: Partial<ProviderDraft>) => {
    setDrafts((prev) => ({
      ...prev,
      [provider]: { ...prev[provider], ...patch },
    }));
  };

  const hasUsableKey = Boolean(
    draft.apiKey.trim() ||
      serverCfg?.has_api_key ||
      (draft.copyApiKeyFrom && providersQuery.data?.[draft.copyApiKeyFrom]?.has_api_key),
  );

  const smokeTestMutation = useMutation<
    SmokeTestResult,
    Error,
    { provider: AIProviderId; explicitModel?: string | null }
  >({
    mutationFn: async ({ provider, explicitModel }) => {
      const d = drafts[provider];
      const baseUrl = d.baseUrl.trim();
      if (!baseUrl) {
        throw new Error("请先填写 Base URL（无默认 URL）");
      }
      return api.smokeTestAIProvider(provider, {
        base_url: baseUrl,
        api_key: d.apiKey.trim() || null,
        copy_api_key_from: d.apiKey.trim() ? null : d.copyApiKeyFrom,
        model: explicitModel ?? null,
        api_protocol: provider === "gpt63a" ? "openai_compatible" : d.apiProtocol,
      });
    },
    onMutate: () => {
      setNotice(null);
    },
    onSuccess: (res, vars) => {
      const prevDraft = drafts[vars.provider];
      const discovered = res.available_models ?? [];
      const recommended = res.recommended_models ?? [];
      const mergedAvailable =
        discovered.length > 0 ? discovered : prevDraft.availableModels;

      // Keep user's explicit model if they already chose one that exists (or manually tested one),
      // otherwise leave model empty so user explicitly chooses after the smoke test!
      let nextModel = prevDraft.model;
      if (vars.explicitModel) {
        nextModel = vars.explicitModel;
      } else if (
        nextModel &&
        discovered.length > 0 &&
        !discovered.includes(nextModel) &&
        res.base_url !== prevDraft.smokeResult?.base_url
      ) {
        nextModel = "";
      }

      updateDraft(vars.provider, {
        smokeResult: res,
        availableModels: mergedAvailable,
        recommendedModels: recommended,
        showAllModels: recommended.length === 0,
        model: nextModel,
      });
    },
    onError: (err) => {
      setNotice({ type: "error", text: err.message });
    },
  });

  const saveMutation = useMutation<AIProviderPublicConfig, Error, AIProviderId>({
    mutationFn: async (provider) => {
      const d = drafts[provider];
      if (!d.baseUrl.trim()) {
        throw new Error("请先填写 Base URL（无默认 URL）");
      }
      if (!d.model.trim()) {
        throw new Error("请先在冒烟测试结果中选择（或输入）要使用的模型");
      }
      const resolvedProto: AIProtocol =
        provider === "gpt63a"
          ? "openai_compatible"
          : d.apiProtocol === "auto" && d.smokeResult?.protocol_used
            ? d.smokeResult.protocol_used
            : d.apiProtocol;

      return api.updateAIProvider(provider, {
        base_url: d.baseUrl.trim(),
        api_key: d.apiKey.trim() || null,
        copy_api_key_from: d.apiKey.trim() ? null : d.copyApiKeyFrom,
        clear_api_key: false,
        model: d.model.trim(),
        api_protocol: resolvedProto,
        available_models: d.availableModels.length > 0 ? d.availableModels : [d.model.trim()],
        last_smoke_test: d.smokeResult,
      });
    },
    onSuccess: (updated, provider) => {
      updateDraft(provider, {
        baseUrl: updated.base_url ?? "",
        apiKey: "",
        copyApiKeyFrom: null,
        model: updated.model ?? "",
        apiProtocol:
          provider === "gpt63a"
            ? "openai_compatible"
            : ((updated.api_protocol as AIProtocol | undefined) ?? "auto"),
        availableModels: updated.available_models ?? [],
        smokeResult: updated.last_smoke_test ?? null,
      });
      setNotice({
        type: "success",
        text: `已保存 ${PROVIDER_META[provider].name} 配置，当前启用模型：${updated.model}`,
      });
      void qc.invalidateQueries({ queryKey: ["ai-providers"] });
      void qc.invalidateQueries({ queryKey: ["capabilities"] });
    },
    onError: (err) => {
      setNotice({ type: "error", text: err.message });
    },
  });

  const clearMutation = useMutation<AIProviderPublicConfig, Error, AIProviderId>({
    mutationFn: async (provider) => api.clearAIProvider(provider),
    onSuccess: (_res, provider) => {
      updateDraft(provider, {
        ...emptyDraft(provider),
        hydrated: true,
      });
      setNotice({
        type: "success",
        text: `已清空 ${PROVIDER_META[provider].name} 配置`,
      });
      void qc.invalidateQueries({ queryKey: ["ai-providers"] });
      void qc.invalidateQueries({ queryKey: ["capabilities"] });
    },
    onError: (err) => {
      setNotice({ type: "error", text: err.message });
    },
  });

  const canCopyFromOther = Boolean(
    otherDraft.baseUrl.trim() || otherServerCfg?.base_url?.trim(),
  );

  const handleCopyFromOther = () => {
    const srcUrl = otherDraft.baseUrl.trim() || otherServerCfg?.base_url?.trim() || "";
    const srcRawKey = otherDraft.apiKey.trim();
    const srcHasSavedKey = Boolean(otherServerCfg?.has_api_key);
    updateDraft(activeProvider, {
      baseUrl: srcUrl,
      apiKey: srcRawKey,
      copyApiKeyFrom: !srcRawKey && srcHasSavedKey ? otherProvider : null,
      smokeResult: null,
    });
    setNotice(null);
  };

  const visibleModels = useMemo(() => {
    const baseList =
      !draft.showAllModels && draft.recommendedModels.length > 0
        ? draft.recommendedModels
        : draft.availableModels;
    const q = draft.modelSearch.trim().toLowerCase();
    if (!q) return baseList;
    return draft.availableModels.filter((m) => m.toLowerCase().includes(q));
  }, [draft.availableModels, draft.recommendedModels, draft.showAllModels, draft.modelSearch]);

  if (!open) return null;

  const isBusy =
    smokeTestMutation.isPending || saveMutation.isPending || clearMutation.isPending;

  const canRunDiscoverySmoke = Boolean(draft.baseUrl.trim() && hasUsableKey && !isBusy);
  const canTestChosenModel = Boolean(
    draft.baseUrl.trim() && hasUsableKey && draft.model.trim() && !isBusy,
  );
  const canSave = Boolean(
    draft.baseUrl.trim() && hasUsableKey && draft.model.trim() && !isBusy,
  );

  const showModelPicker =
    draft.availableModels.length > 0 ||
    draft.smokeResult !== null ||
    Boolean(draft.model.trim());

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="fixed inset-0 bg-black/55 backdrop-blur-xs" onClick={onClose} />
      <div
        className="relative z-10 flex max-h-[90vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border"
        style={{
          backgroundColor: "var(--bg-surface)",
          boxShadow: "var(--shadow-popover)",
        }}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]">
              <KeyRound className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                AI 模型配置与冒烟测试
              </h3>
              <p className="text-[11px] text-[var(--text-muted)]">
                不设默认 URL，请填写 Base URL 与 API Key，冒烟测试后自行选择要使用的模型
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
            aria-label="关闭弹窗"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          {/* Provider Switcher */}
          <div className="grid grid-cols-2 gap-2.5">
            {(["gemini", "gpt63a"] as const).map((pid) => {
              const meta = PROVIDER_META[pid];
              const cfg = providersQuery.data?.[pid];
              const active = activeProvider === pid;
              const configured = Boolean(cfg?.configured);
              return (
                <button
                  key={pid}
                  type="button"
                  onClick={() => {
                    setActiveProvider(pid);
                    setNotice(null);
                  }}
                  className={`flex flex-col rounded-xl border p-3 text-left transition ${
                    active
                      ? "border-[var(--accent)] bg-[var(--accent-soft)] ring-1 ring-[var(--accent)]"
                      : "bg-[var(--bg-subtle)]/50 hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle)]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[var(--text-primary)]">
                      {meta.name}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                        configured
                          ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                          : "bg-zinc-500/12 text-[var(--text-muted)]"
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          configured ? "bg-emerald-500" : "bg-zinc-400"
                        }`}
                      />
                      {configured ? "已就绪" : "未配置"}
                    </span>
                  </div>
                  <div className="mt-1 truncate text-[11px] text-[var(--text-secondary)]">
                    {configured && cfg?.model
                      ? `当前模型：${cfg.model}`
                      : meta.subtitle}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Step 1: Connection Details (No Default URL) */}
          <div className="rounded-xl border bg-[var(--bg-subtle)]/35 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="flex h-5 w-5 items-center justify-center rounded-md bg-[var(--accent-soft)] font-mono text-[10px] font-bold text-[var(--accent)]">
                  01
                </span>
                <span className="text-xs font-semibold text-[var(--text-primary)]">
                  填写 {PROVIDER_META[activeProvider].name} 连接信息
                </span>
              </div>

              {canCopyFromOther && (
                <button
                  type="button"
                  onClick={handleCopyFromOther}
                  className="inline-flex items-center gap-1 rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                >
                  <Copy className="h-3 w-3" />
                  复用 {PROVIDER_META[otherProvider].name} 的 URL 与 Key
                </button>
              )}
            </div>

            {/* Base URL */}
            <div>
              <div className="mb-1 flex items-center justify-between">
                <label className="text-[11px] font-medium text-[var(--text-secondary)]">
                  Base URL
                </label>
                <span className="text-[10px] text-[var(--text-muted)]">
                  必填 · 不提供默认地址
                </span>
              </div>
              <input
                type="url"
                autoComplete="off"
                value={draft.baseUrl}
                onChange={(e) => {
                  updateDraft(activeProvider, { baseUrl: e.target.value });
                  setNotice(null);
                }}
                placeholder="请手动填写您的 API Base URL（必须以 http:// 或 https:// 开头）"
                className="w-full rounded-lg border bg-[var(--bg-surface)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] placeholder:font-sans placeholder:text-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none"
              />
            </div>

            {/* API Key */}
            <div>
              <div className="mb-1 flex items-center justify-between">
                <label className="text-[11px] font-medium text-[var(--text-secondary)]">
                  API Key
                </label>
                {draft.copyApiKeyFrom ? (
                  <span className="text-[10px] text-[var(--accent)]">
                    已复用 {PROVIDER_META[draft.copyApiKeyFrom].name} 已保存密钥
                  </span>
                ) : serverCfg?.has_api_key ? (
                  <span className="font-mono text-[10px] text-emerald-700 dark:text-emerald-300">
                    已保存：{serverCfg.api_key_masked}（留空则沿用）
                  </span>
                ) : (
                  <span className="text-[10px] text-[var(--text-muted)]">
                    仅保存在本地 SQLite
                  </span>
                )}
              </div>
              <div className="relative">
                <input
                  type={draft.showKey ? "text" : "password"}
                  autoComplete="new-password"
                  value={draft.apiKey}
                  onChange={(e) => {
                    updateDraft(activeProvider, {
                      apiKey: e.target.value,
                      copyApiKeyFrom: e.target.value.trim() ? null : draft.copyApiKeyFrom,
                    });
                    setNotice(null);
                  }}
                  placeholder={
                    draft.copyApiKeyFrom
                      ? `已复用 ${PROVIDER_META[draft.copyApiKeyFrom].name} 密钥（可留空，或输入新密钥覆盖）`
                      : serverCfg?.has_api_key
                        ? "留空以沿用已保存密钥，或输入新 API Key 覆盖"
                        : "请输入 API Key"
                  }
                  className="w-full rounded-lg border bg-[var(--bg-surface)] py-2 pr-9 pl-3 font-mono text-xs text-[var(--text-primary)] placeholder:font-sans placeholder:text-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => updateDraft(activeProvider, { showKey: !draft.showKey })}
                  className="absolute top-1/2 right-2 -translate-y-1/2 rounded p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  aria-label={draft.showKey ? "隐藏 API Key" : "显示 API Key"}
                >
                  {draft.showKey ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                </button>
              </div>
            </div>

            {/* Gemini Protocol Selector */}
            {activeProvider === "gemini" && (
              <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                <span className="text-[11px] font-medium text-[var(--text-secondary)]">
                  接口协议
                </span>
                <div className="inline-flex rounded-lg border bg-[var(--bg-surface)] p-0.5 text-[11px]">
                  {(
                    [
                      { id: "auto", label: "自动识别" },
                      { id: "gemini_native", label: "Gemini 原生" },
                      { id: "openai_compatible", label: "OpenAI 兼容" },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => updateDraft("gemini", { apiProtocol: opt.id })}
                      className={`rounded-md px-2.5 py-1 font-medium transition ${
                        draft.apiProtocol === opt.id
                          ? "bg-[var(--accent)] text-white"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Smoke Test Trigger */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <span className="text-[11px] text-[var(--text-muted)]">
                将拉取端点可用模型列表，并发送一次轻量真实请求验证连通性
              </span>
              <button
                type="button"
                disabled={!canRunDiscoverySmoke}
                onClick={() =>
                  smokeTestMutation.mutate({
                    provider: activeProvider,
                    explicitModel: null,
                  })
                }
                className="btn-primary inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold disabled:cursor-not-allowed disabled:opacity-45"
              >
                {smokeTestMutation.isPending ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Activity className="h-3.5 w-3.5" />
                )}
                {smokeTestMutation.isPending ? "冒烟测试中…" : "执行冒烟测试"}
              </button>
            </div>
          </div>

          {/* Smoke Test Result Banner */}
          {draft.smokeResult && (
            <div
              className={`rounded-xl border p-3.5 text-xs ${
                draft.smokeResult.ok
                  ? "border-emerald-500/30 bg-emerald-500/[0.06]"
                  : draft.smokeResult.models_discovered
                    ? "border-amber-500/35 bg-amber-500/[0.07]"
                    : "border-rose-500/30 bg-rose-500/[0.07]"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 font-semibold">
                  {draft.smokeResult.ok ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
                  ) : draft.smokeResult.models_discovered ? (
                    <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
                  ) : (
                    <AlertCircle className="h-4 w-4 shrink-0 text-rose-600 dark:text-rose-400" />
                  )}
                  <span className="text-[var(--text-primary)]">
                    {draft.smokeResult.ok
                      ? "冒烟测试通过"
                      : draft.smokeResult.models_discovered
                        ? "已获取模型列表，探测模型未通过"
                        : "冒烟测试失败"}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
                  {draft.smokeResult.protocol_used && (
                    <span className="rounded-md border bg-[var(--bg-surface)] px-2 py-0.5 text-[var(--text-secondary)]">
                      {protocolLabel(draft.smokeResult.protocol_used)}
                    </span>
                  )}
                  {draft.smokeResult.latency_ms != null && (
                    <span className="rounded-md border bg-[var(--bg-surface)] px-2 py-0.5 text-[var(--text-secondary)] tabular-nums">
                      {draft.smokeResult.latency_ms} ms
                    </span>
                  )}
                </div>
              </div>

              {draft.smokeResult.detail && (
                <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                  {draft.smokeResult.detail}
                </p>
              )}

              {draft.smokeResult.tested_model && (
                <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 rounded-lg border bg-[var(--bg-surface)]/80 px-2.5 py-1.5 text-[11px]">
                  <span>
                    <span className="text-[var(--text-muted)]">测试模型：</span>
                    <code className="font-mono font-semibold text-[var(--text-primary)]">
                      {draft.smokeResult.tested_model}
                    </code>
                  </span>
                  {draft.smokeResult.reply_preview && (
                    <span className="truncate">
                      <span className="text-[var(--text-muted)]">回复：</span>
                      <code className="font-mono text-emerald-700 dark:text-emerald-300">
                        {draft.smokeResult.reply_preview}
                      </code>
                    </span>
                  )}
                </div>
              )}

              {draft.smokeResult.error && (
                <div className="mt-2 rounded-lg border border-rose-500/25 bg-[var(--bg-surface)]/85 px-2.5 py-1.5 font-mono text-[11px] break-all text-rose-700 dark:text-rose-300">
                  {draft.smokeResult.error}
                </div>
              )}
            </div>
          )}

          {/* Step 2: User Model Selection (after smoke test or manual input) */}
          <div className="rounded-xl border bg-[var(--bg-subtle)]/35 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="flex h-5 w-5 items-center justify-center rounded-md bg-[var(--accent-soft)] font-mono text-[10px] font-bold text-[var(--accent)]">
                  02
                </span>
                <span className="text-xs font-semibold text-[var(--text-primary)]">
                  选择要使用的模型
                </span>
              </div>
              {draft.model.trim() ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-[var(--accent-soft)] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--accent)] ring-1 ring-[var(--accent-border)]">
                  <Check className="h-3 w-3" />
                  已选：{draft.model.trim()}
                </span>
              ) : (
                <span className="text-[11px] text-amber-600 dark:text-amber-400">
                  {showModelPicker ? "请从下方列表选择或手动输入模型" : "请先执行冒烟测试拉取模型列表"}
                </span>
              )}
            </div>

            {draft.availableModels.length > 0 && (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative flex-1 min-w-[180px]">
                    <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
                    <input
                      type="text"
                      value={draft.modelSearch}
                      onChange={(e) =>
                        updateDraft(activeProvider, { modelSearch: e.target.value })
                      }
                      placeholder={`搜索模型（共 ${draft.availableModels.length} 个）…`}
                      className="w-full rounded-lg border bg-[var(--bg-surface)] py-1.5 pr-3 pl-8 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none"
                    />
                  </div>

                  {draft.recommendedModels.length > 0 &&
                    draft.recommendedModels.length < draft.availableModels.length && (
                      <div className="inline-flex rounded-lg border bg-[var(--bg-surface)] p-0.5 text-[11px]">
                        <button
                          type="button"
                          onClick={() =>
                            updateDraft(activeProvider, { showAllModels: false })
                          }
                          className={`rounded-md px-2.5 py-1 font-medium transition tabular-nums ${
                            !draft.showAllModels
                              ? "bg-[var(--accent)] text-white"
                              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          推荐 ({draft.recommendedModels.length})
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            updateDraft(activeProvider, { showAllModels: true })
                          }
                          className={`rounded-md px-2.5 py-1 font-medium transition tabular-nums ${
                            draft.showAllModels
                              ? "bg-[var(--accent)] text-white"
                              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          全部 ({draft.availableModels.length})
                        </button>
                      </div>
                    )}
                </div>

                <div className="grid max-h-48 grid-cols-1 gap-1.5 overflow-y-auto pr-1 sm:grid-cols-2">
                  {visibleModels.length === 0 ? (
                    <div className="col-span-full py-4 text-center text-xs text-[var(--text-muted)]">
                      无匹配模型，可清空搜索词或在下方手动输入模型 ID
                    </div>
                  ) : (
                    visibleModels.map((modelId) => {
                      const selected = draft.model.trim() === modelId;
                      const isTestedPass =
                        draft.smokeResult?.ok &&
                        draft.smokeResult.tested_model === modelId;
                      const isTestedFail =
                        draft.smokeResult &&
                        !draft.smokeResult.ok &&
                        draft.smokeResult.tested_model === modelId;
                      return (
                        <button
                          key={modelId}
                          type="button"
                          onClick={() => {
                            updateDraft(activeProvider, { model: modelId });
                            setNotice(null);
                          }}
                          className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-2 text-left transition ${
                            selected
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] ring-1 ring-[var(--accent)]"
                              : "bg-[var(--bg-surface)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)]/50"
                          }`}
                        >
                          <div className="flex min-w-0 items-center gap-2">
                            <span
                              className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${
                                selected
                                  ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                                  : "border-[var(--border-strong)] bg-[var(--bg-surface)]"
                              }`}
                            >
                              {selected && <Check className="h-2.5 w-2.5 stroke-[3]" />}
                            </span>
                            <span
                              className="truncate font-mono text-[11px] font-medium text-[var(--text-primary)]"
                              title={modelId}
                            >
                              {modelId}
                            </span>
                          </div>

                          {isTestedPass && (
                            <span className="shrink-0 rounded bg-emerald-500/12 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                              已测通
                            </span>
                          )}
                          {isTestedFail && (
                            <span className="shrink-0 rounded bg-rose-500/12 px-1.5 py-0.5 text-[10px] font-medium text-rose-700 dark:text-rose-300">
                              未通过
                            </span>
                          )}
                        </button>
                      );
                    })
                  )}
                </div>
              </>
            )}

            {/* Manual Model ID Input (fallback if /models disabled or custom model name) */}
            <div>
              <label className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                {draft.availableModels.length > 0
                  ? "或手动指定模型名称"
                  : "手动输入模型名称（当接口未开放 /models 列表时可用）"}
              </label>
              <input
                type="text"
                value={draft.model}
                onChange={(e) => {
                  updateDraft(activeProvider, { model: e.target.value });
                  setNotice(null);
                }}
                placeholder="例如从上方冒烟结果点选，或手动输入模型 ID"
                className="w-full rounded-lg border bg-[var(--bg-surface)] px-3 py-1.5 font-mono text-xs text-[var(--text-primary)] placeholder:font-sans placeholder:text-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none"
              />
            </div>
          </div>

          {notice && (
            <div
              className={`flex items-center gap-2 rounded-xl border px-3.5 py-2.5 text-xs font-medium ${
                notice.type === "success"
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                  : "border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300"
              }`}
            >
              {notice.type === "success" ? (
                <CheckCircle2 className="h-4 w-4 shrink-0" />
              ) : (
                <AlertCircle className="h-4 w-4 shrink-0" />
              )}
              <span>{notice.text}</span>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t bg-[var(--bg-subtle)]/40 px-5 py-3.5">
          <div>
            {(serverCfg?.configured || serverCfg?.base_url || serverCfg?.has_api_key) && (
              <button
                type="button"
                disabled={isBusy}
                onClick={() => clearMutation.mutate(activeProvider)}
                className="inline-flex items-center gap-1 rounded-lg border border-rose-500/25 bg-rose-500/8 px-2.5 py-1.5 text-xs font-medium text-rose-700 transition hover:bg-rose-500/15 disabled:opacity-45 dark:text-rose-300"
              >
                <Trash2 className="h-3.5 w-3.5" />
                清空此通道
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {draft.model.trim() && (
              <button
                type="button"
                disabled={!canTestChosenModel}
                onClick={() =>
                  smokeTestMutation.mutate({
                    provider: activeProvider,
                    explicitModel: draft.model.trim(),
                  })
                }
                className="btn-secondary inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold disabled:cursor-not-allowed disabled:opacity-45"
              >
                {smokeTestMutation.isPending ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Activity className="h-3.5 w-3.5" />
                )}
                测试所选模型
              </button>
            )}

            <button
              type="button"
              disabled={!canSave}
              onClick={() => saveMutation.mutate(activeProvider)}
              className="btn-accent inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs font-semibold disabled:cursor-not-allowed disabled:opacity-45 disabled:shadow-none"
            >
              {saveMutation.isPending ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              保存并启用模型
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
