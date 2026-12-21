import { useMemo, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Disc3,
  FileAudio,
  KeyRound,
  Moon,
  Plus,
  Search,
  Sun,
  X,
} from "lucide-react";
import type { AIProviderId, JobSummary, SystemCapabilities } from "../api/client";
import { useTheme } from "../context/ThemeContext";
import { getStatusMeta, POLICY_SHORT_LABELS } from "../utils/status";

const STAGE_GUIDE: { stage: number; title: string; engine: string }[] = [
  { stage: 1, title: "预处理与节拍网格", engine: "FFmpeg · librosa" },
  { stage: 2, title: "AI 音源分轨", engine: "Demucs v4" },
  { stage: 3, title: "分轨定向扒谱", engine: "Piano · MT3 · Whisper" },
  { stage: 4, title: "乐理量化与排版", engine: "music21 · LilyPond" },
  { stage: 5, title: "AI / 人工互斥校验", engine: "Gemini XOR GPT" },
  { stage: 6, title: "多格式曲谱导出", engine: "MuseScore · 简谱" },
  { stage: 7, title: "混合重制母带", engine: "FluidSynth · -14 LUFS" },
];

interface SidebarProps {
  jobs: JobSummary[];
  selectedJobId: string | null;
  onSelectJob: (jobId: string) => void;
  onOpenNewJob: () => void;
  onOpenCapabilities: () => void;
  onOpenAiConfig: (provider?: AIProviderId) => void;
  capabilities?: SystemCapabilities;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({
  jobs,
  selectedJobId,
  onSelectJob,
  onOpenNewJob,
  onOpenCapabilities,
  onOpenAiConfig,
  capabilities,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const { theme, toggleTheme } = useTheme();
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"all" | "active" | "done">("all");

  const filteredJobs = useMemo(() => {
    const q = query.trim().toLowerCase();
    return jobs.filter((j) => {
      if (q && !j.filename.toLowerCase().includes(q) && !j.job_id.toLowerCase().includes(q)) {
        return false;
      }
      if (filter === "done") return j.status === "COMPLETED";
      if (filter === "active") {
        return j.status !== "COMPLETED" && j.status !== "FAILED" && j.status !== "CANCELLED";
      }
      return true;
    });
  }, [jobs, query, filter]);

  const adapterByStage = useMemo(() => {
    const map = new Map<number, boolean>();
    for (const a of capabilities?.adapters ?? []) {
      map.set(a.stage, a.available);
    }
    return map;
  }, [capabilities]);

  const soundfontCount = capabilities?.available_soundfonts?.length ?? 0;
  const geminiReady = Boolean(capabilities?.ai_providers?.gemini);
  const gptReady = Boolean(capabilities?.ai_providers?.gpt63a);
  const aiReadyCount = Number(geminiReady) + Number(gptReady);
  const shortGpu = capabilities?.gpu_name
    ? (capabilities.gpu_name.split(",")[0] ?? "").replace(/^NVIDIA\s+GeForce\s+/i, "")
    : "CPU 推理模式";

  const content = (
    <div
      className="flex h-full flex-col border-r"
      style={{ backgroundColor: "var(--bg-sidebar)" }}
    >
      {/* Top Action & Search */}
      <div className="border-b p-3">
        <div className="mb-2.5 flex items-center justify-between lg:hidden">
          <span className="text-[11px] font-semibold tracking-wider uppercase text-[var(--text-secondary)]">
            任务队列
          </span>
          <button
            type="button"
            onClick={onCloseMobile}
            className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <button
          type="button"
          onClick={() => {
            onOpenNewJob();
            onCloseMobile();
          }}
          className={`flex w-full items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-xs font-semibold transition ${
            selectedJobId
              ? "btn-accent"
              : "border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)] hover:brightness-95"
          }`}
        >
          <Plus className="h-3.5 w-3.5" />
          新建任务
        </button>

        {/* Search */}
        <div className="relative mt-2.5">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索音频或 Job ID…"
            className="w-full rounded-lg border bg-[var(--bg-surface)] py-1.5 pr-3 pl-8 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-border)] focus:outline-none"
          />
        </div>

        {/* Filter pills */}
        <div className="mt-2 grid grid-cols-3 gap-0.5 rounded-lg border bg-[var(--bg-subtle)] p-0.5 text-[11px]">
          {(
            [
              { id: "all", label: `全部 (${jobs.length})` },
              { id: "active", label: "进行中" },
              { id: "done", label: "已完成" },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setFilter(item.id)}
              className={`rounded-md py-1 font-medium transition tabular-nums ${
                filter === item.id
                  ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* Job List OR Empty State + Live Pipeline Readiness */}
      <div className="flex-1 overflow-y-auto px-3 py-3">
        {filteredJobs.length === 0 ? (
          <div className="space-y-3">
            <div className="rounded-xl border border-dashed bg-[var(--bg-surface)] px-3.5 py-5 text-center">
              <div className="mx-auto mb-2 flex h-9 w-9 items-center justify-center rounded-xl bg-[var(--accent-soft)] text-[var(--accent)]">
                <FileAudio className="h-4 w-4" />
              </div>
              <p className="text-xs font-semibold text-[var(--text-primary)]">
                {jobs.length === 0 ? "暂无历史任务" : "无匹配任务"}
              </p>
              <p className="mt-0.5 text-[11px] leading-relaxed text-[var(--text-muted)]">
                {jobs.length === 0
                  ? "在右侧拖入音频并启动后，实时进度与历史记录会显示在此"
                  : "尝试切换筛选或清空搜索关键词"}
              </p>
            </div>

            {jobs.length === 0 && (
              <div className="rounded-xl border bg-[var(--bg-surface)] p-3">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-[11px] font-semibold text-[var(--text-primary)]">
                    7 阶段引擎就绪度
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      onOpenCapabilities();
                      onCloseMobile();
                    }}
                    className="text-[10px] font-medium text-[var(--accent)] hover:underline"
                  >
                    详情
                  </button>
                </div>
                <div className="space-y-1.5">
                  {STAGE_GUIDE.map((item) => {
                    const ready = adapterByStage.get(item.stage);
                    const isStage5Optional = item.stage === 5 && ready === false;
                    return (
                      <div
                        key={item.stage}
                        className="flex items-center justify-between gap-2 rounded-lg bg-[var(--bg-subtle)]/70 px-2 py-1.5"
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <span className="flex h-4 w-4 shrink-0 items-center justify-center rounded bg-[var(--bg-surface)] font-mono text-[9px] font-bold text-[var(--text-secondary)] border">
                            {item.stage}
                          </span>
                          <div className="min-w-0">
                            <div className="truncate text-[11px] font-medium text-[var(--text-primary)]">
                              {item.title}
                            </div>
                            <div className="truncate text-[9px] text-[var(--text-muted)]">
                              {item.engine}
                            </div>
                          </div>
                        </div>
                        <span
                          title={
                            ready
                              ? "已就绪"
                              : isStage5Optional
                                ? "仅人工模式可用（未配 AI Key）"
                                : "降级 / 未探测"
                          }
                          className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                            ready
                              ? "bg-emerald-500"
                              : isStage5Optional
                                ? "bg-amber-400"
                                : "bg-zinc-400"
                          }`}
                        />
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="space-y-1.5">
            {filteredJobs.map((job) => {
              const selected = job.job_id === selectedJobId;
              const meta = getStatusMeta(job.status);
              const progress = Math.min(100, Math.max(0, job.progress ?? 0));
              return (
                <button
                  key={job.job_id}
                  type="button"
                  onClick={() => {
                    onSelectJob(job.job_id);
                    onCloseMobile();
                  }}
                  className={`group relative w-full rounded-xl border p-2.5 text-left transition ${
                    selected
                      ? "border-[var(--accent-border)] bg-[var(--accent-soft)] shadow-xs"
                      : "border-transparent bg-transparent hover:border-[var(--border-subtle)] hover:bg-[var(--bg-surface)]"
                  }`}
                >
                  {selected && (
                    <span
                      className="absolute top-2.5 bottom-2.5 left-0 w-[3px] rounded-r-full"
                      style={{ backgroundColor: "var(--accent)" }}
                    />
                  )}
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-xs font-semibold text-[var(--text-primary)]">
                        {job.filename}
                      </div>
                      <div className="mt-1 flex items-center gap-1.5 text-[10px] text-[var(--text-muted)]">
                        <span className="font-mono">#{job.job_id.slice(0, 8)}</span>
                        <span>·</span>
                        <span className="truncate">
                          {POLICY_SHORT_LABELS[job.review_policy] ?? job.review_policy}
                        </span>
                      </div>
                    </div>

                    <span
                      className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${meta.badgeClass}`}
                    >
                      {job.status === "COMPLETED" ? (
                        <CheckCircle2 className="h-2.5 w-2.5" />
                      ) : (
                        <span className={`h-1.5 w-1.5 rounded-full ${meta.dotClass}`} />
                      )}
                      {meta.label}
                    </span>
                  </div>

                  {meta.isActive && (
                    <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-[var(--bg-hover)]">
                      <div
                        className="h-full rounded-full transition-all duration-500"
                        style={{
                          width: `${Math.max(4, progress)}%`,
                          backgroundColor: "var(--accent)",
                        }}
                      />
                    </div>
                  )}
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Bottom-left AI Config + Theme Toggle + Hardware Status Footer */}
      <div className="space-y-2 border-t p-2.5">
        <button
          type="button"
          onClick={() => {
            onOpenAiConfig(geminiReady || !gptReady ? "gemini" : "gpt63a");
            onCloseMobile();
          }}
          className="flex w-full items-center justify-between gap-2 rounded-xl border bg-[var(--bg-surface)] px-2.5 py-2 text-left transition hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)]/50"
        >
          <div className="flex min-w-0 items-center gap-2">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[var(--accent-soft)] text-[var(--accent)]">
              <KeyRound className="h-3.5 w-3.5" />
            </div>
            <div className="min-w-0">
              <div className="truncate text-[11px] font-semibold text-[var(--text-primary)]">
                AI 模型配置与冒烟测试
              </div>
              <div className="truncate text-[10px] text-[var(--text-muted)]">
                {aiReadyCount > 0
                  ? [
                      geminiReady
                        ? `Gemini (${capabilities?.ai_provider_models?.gemini ?? "已选"})`
                        : null,
                      gptReady
                        ? `GPT (${capabilities?.ai_provider_models?.gpt63a ?? "已选"})`
                        : null,
                    ]
                      .filter(Boolean)
                      .join(" · ")
                  : "填写 Base URL & Key 解锁 AI"}
              </div>
            </div>
          </div>
          <span
            className={`h-2 w-2 shrink-0 rounded-full ${
              aiReadyCount > 0 ? "bg-emerald-500" : "bg-amber-400"
            }`}
          />
        </button>

        <div className="flex items-stretch gap-2">
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={theme === "dark" ? "切换浅色主题" : "切换深色主题"}
            title={theme === "dark" ? "切换浅色主题" : "切换深色主题"}
            className="flex w-10 shrink-0 items-center justify-center rounded-xl border bg-[var(--bg-surface)] text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
          >
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>

          <button
            type="button"
            onClick={() => {
              onOpenCapabilities();
              onCloseMobile();
            }}
            className="flex min-w-0 flex-1 items-center justify-between gap-2 rounded-xl border bg-[var(--bg-surface)] px-2.5 py-2 text-left transition hover:border-[var(--border-strong)]"
          >
            <div className="flex min-w-0 items-center gap-2">
              <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
                <Cpu className="h-3.5 w-3.5" />
              </div>
              <div className="min-w-0">
                <div className="truncate text-[11px] font-semibold text-[var(--text-primary)]">
                  {capabilities ? shortGpu : "正在探测环境…"}
                </div>
                <div className="flex items-center gap-1 text-[10px] text-[var(--text-muted)]">
                  <Disc3 className="h-2.5 w-2.5 shrink-0" />
                  <span className="truncate tabular-nums">
                    {capabilities ? `${soundfontCount} 组音色库` : "检测音色库"}
                  </span>
                </div>
              </div>
            </div>
            <span className="h-2 w-2 shrink-0 rounded-full bg-emerald-500" />
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop persistent sidebar */}
      <aside className="hidden w-[264px] shrink-0 lg:block">{content}</aside>

      {/* Mobile slide-over sidebar */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/50 backdrop-blur-xs"
            onClick={onCloseMobile}
          />
          <aside className="relative z-10 w-[264px] max-w-[85vw] shadow-2xl">{content}</aside>
        </div>
      )}
    </>
  );
}
