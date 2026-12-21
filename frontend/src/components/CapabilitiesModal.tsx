import { CheckCircle2, Cpu, Disc3, KeyRound, ShieldCheck, X, AlertCircle } from "lucide-react";
import type { AIProviderId, SystemCapabilities } from "../api/client";

interface CapabilitiesModalProps {
  open: boolean;
  onClose: () => void;
  capabilities?: SystemCapabilities;
  onOpenAiConfig?: (provider?: AIProviderId) => void;
}

export function CapabilitiesModal({
  open,
  onClose,
  capabilities,
  onOpenAiConfig,
}: CapabilitiesModalProps) {
  if (!open) return null;

  const adapters = capabilities?.adapters ?? [];
  const readyCount = adapters.filter((a) => a.available).length;
  const aiProviders = capabilities?.ai_providers ?? {};
  const aiModels = capabilities?.ai_provider_models ?? {};

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="fixed inset-0 bg-black/55 backdrop-blur-xs" onClick={onClose} />
      <div
        className="relative z-10 flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border"
        style={{
          backgroundColor: "var(--bg-surface)",
          boxShadow: "var(--shadow-popover)",
        }}
      >
        <div className="flex items-center justify-between border-b px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent-border)]">
              <Cpu className="h-4 w-4" />
            </div>
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              引擎与运行环境就绪度
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="overflow-y-auto p-5 space-y-4">
          {!capabilities ? (
            <div className="py-10 text-center text-xs text-[var(--text-muted)]">
              正在探测本地引擎与音色库状态…
            </div>
          ) : (
            <>
              {/* Summary Metrics */}
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div className="rounded-xl border bg-[var(--bg-subtle)]/70 p-3">
                  <div className="text-[11px] text-[var(--text-muted)]">计算加速</div>
                  <div className="mt-1 truncate text-xs font-semibold text-[var(--text-primary)]">
                    {capabilities.gpu_name ?? "CPU 模式"}
                  </div>
                </div>
                <div className="rounded-xl border bg-[var(--bg-subtle)]/70 p-3">
                  <div className="flex items-center gap-1 text-[11px] text-[var(--text-muted)]">
                    <Disc3 className="h-3 w-3" /> 音色库 (.sf2)
                  </div>
                  <div className="mt-1 truncate text-xs font-semibold text-[var(--text-primary)]">
                    {(capabilities.available_soundfonts ?? []).length > 0
                      ? (capabilities.available_soundfonts ?? []).join(", ")
                      : "未检测到（自动回退原轨）"}
                  </div>
                </div>
                <div className="rounded-xl border bg-[var(--bg-subtle)]/70 p-3">
                  <div className="flex items-center gap-1 text-[11px] text-[var(--text-muted)]">
                    <ShieldCheck className="h-3 w-3" /> 适配器就绪
                  </div>
                  <div className="mt-1 font-mono text-xs font-semibold text-[var(--text-primary)]">
                    {readyCount} / {adapters.length} 就绪
                  </div>
                </div>
              </div>

              {/* AI Providers */}
              <div className="rounded-xl border p-3.5">
                <div className="mb-2.5 flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[var(--text-primary)]">
                    阶段 5 双 AI 校验通道（严格互斥）
                  </span>
                  <div className="flex items-center gap-1.5">
                    {onOpenAiConfig && (
                      <button
                        type="button"
                        onClick={() => onOpenAiConfig("gemini")}
                        className="inline-flex items-center gap-1 rounded-full border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-0.5 text-[10px] font-semibold text-[var(--accent)] hover:brightness-95"
                      >
                        <KeyRound className="h-3 w-3" />
                        配置 / 冒烟测试
                      </button>
                    )}
                    <span className="rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
                      Gemini XOR GPT
                    </span>
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-2.5">
                  {(["gemini", "gpt63a"] as const).map((provider) => {
                    const ready = Boolean(aiProviders[provider]);
                    const model = aiModels[provider];
                    const label = provider === "gemini" ? "Gemini" : "GPT";
                    return (
                      <button
                        key={provider}
                        type="button"
                        onClick={() => onOpenAiConfig?.(provider)}
                        className="flex items-center justify-between gap-2 rounded-lg border bg-[var(--bg-subtle)]/50 px-3 py-2 text-left text-xs transition hover:border-[var(--border-strong)]"
                      >
                        <div className="min-w-0">
                          <div className="font-medium text-[var(--text-primary)]">{label}</div>
                          {model && (
                            <div className="truncate font-mono text-[10px] text-[var(--text-muted)]">
                              {model}
                            </div>
                          )}
                        </div>
                        <span
                          className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                            ready
                              ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                              : "bg-zinc-500/12 text-[var(--text-muted)]"
                          }`}
                        >
                          {ready ? "已就绪" : "未配置"}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Adapters */}
              <div>
                <div className="mb-2 text-xs font-semibold text-[var(--text-primary)]">
                  7 阶段引擎适配器明细
                </div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {adapters.map((a) => (
                    <div
                      key={a.name}
                      title={a.detail}
                      className="flex items-center justify-between rounded-xl border bg-[var(--bg-subtle)]/40 px-3 py-2.5"
                    >
                      <div className="min-w-0 pr-2">
                        <div className="flex items-center gap-1.5">
                          <span className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--text-secondary)] border">
                            S{a.stage}
                          </span>
                          <span className="truncate text-xs font-medium text-[var(--text-primary)]">
                            {a.name}
                          </span>
                        </div>
                        <div className="mt-1 truncate text-[10px] text-[var(--text-muted)]">
                          {a.license_spdx} · {a.detail || a.isolation_mode}
                        </div>
                      </div>
                      <span
                        className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                          a.available
                            ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                            : "bg-zinc-500/12 text-[var(--text-muted)]"
                        }`}
                      >
                        {a.available ? (
                          <CheckCircle2 className="h-3 w-3" />
                        ) : (
                          <AlertCircle className="h-3 w-3" />
                        )}
                        {a.available ? "就绪" : "降级"}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
