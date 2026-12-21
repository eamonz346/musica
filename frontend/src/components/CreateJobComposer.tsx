import { useEffect, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Check,
  ChevronDown,
  FileAudio,
  FileText,
  KeyRound,
  Mic,
  Settings2,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import {
  api,
  type AIProviderId,
  type EngravingProfile,
  type ExportFormat,
  type JobManifest,
  type MultiTrackEngine,
  type RemakeOutputFormat,
  type ReviewPolicy,
  type SeparationModel,
  type SystemCapabilities,
} from "../api/client";

interface PolicyOption {
  id: ReviewPolicy;
  group: "single" | "hybrid";
  title: string;
  shortTitle: string;
  desc: string;
  needsAi?: AIProviderId;
}

const SINGLE_POLICIES: PolicyOption[] = [
  {
    id: "human_only",
    group: "single",
    title: "仅人工检验",
    shortTitle: "仅人工检验",
    desc: "跳过 AI，直接进入审听打谱台手动终审签发",
  },
  {
    id: "ai_gemini_only",
    group: "single",
    title: "仅 Gemini",
    shortTitle: "Gemini 直出",
    desc: "多模态音谱比对与自动修补，最多重试 2 轮",
    needsAi: "gemini",
  },
  {
    id: "ai_gpt63a_only",
    group: "single",
    title: "仅 GPT",
    shortTitle: "GPT 直出",
    desc: "符号乐理审计与自动修补，最多重试 2 轮",
    needsAi: "gpt63a",
  },
];

const HYBRID_POLICIES: PolicyOption[] = [
  {
    id: "gemini_then_human",
    group: "hybrid",
    title: "Gemini + 人工终审",
    shortTitle: "Gemini + 人工",
    desc: "Gemini 初筛标注可疑小节与建议 Patch → 人工审听台终审签发",
    needsAi: "gemini",
  },
  {
    id: "gpt63a_then_human",
    group: "hybrid",
    title: "GPT + 人工终审",
    shortTitle: "GPT + 人工",
    desc: "GPT 符号乐理初筛并给出修补建议 → 人工审听台微调并签发",
    needsAi: "gpt63a",
  },
];

const ALL_POLICIES = [...SINGLE_POLICIES, ...HYBRID_POLICIES];

const EXPORT_OPTIONS: { id: ExportFormat; label: string }[] = [
  { id: "musicxml", label: "MusicXML" },
  { id: "midi", label: "多轨 MIDI" },
  { id: "pdf", label: "五线谱 PDF" },
  { id: "svg", label: "五线谱 SVG" },
  { id: "mscz", label: "MuseScore (.mscz)" },
  { id: "jianpu_pdf", label: "简谱 PDF" },
];

const WAVEFORM_BARS = [24, 48, 72, 38, 86, 62, 95, 52, 78, 42, 66, 30, 56, 82, 44, 68, 34, 22];

interface CreateJobComposerProps {
  capabilities?: SystemCapabilities;
  onJobCreated: (jobId: string) => void;
  onOpenAiConfig?: (provider?: AIProviderId) => void;
  compact?: boolean;
}

export function CreateJobComposer({
  capabilities,
  onJobCreated,
  onOpenAiConfig,
  compact = false,
}: CreateJobComposerProps) {
  const qc = useQueryClient();
  const [file, setFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [policy, setPolicy] = useState<ReviewPolicy>("human_only");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [sepModel, setSepModel] = useState<SeparationModel>("htdemucs");
  const [mtEngine, setMtEngine] = useState<MultiTrackEngine>("mr_mt3");
  const [exports, setExports] = useState<ExportFormat[]>([
    "musicxml",
    "midi",
    "pdf",
    "svg",
    "mscz",
    "jianpu_pdf",
  ]);
  const [remakeEnabled, setRemakeEnabled] = useState(true);
  const [remakeFormat, setRemakeFormat] = useState<RemakeOutputFormat>("flac");
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.65);
  const [engravingProfile, setEngravingProfile] = useState<EngravingProfile>("clean");
  const [lyricsEnabled, setLyricsEnabled] = useState(true);
  const [lyricsLanguage, setLyricsLanguage] = useState<string>("");
  const [referenceLyrics, setReferenceLyrics] = useState<string>("");
  const [showRefLyrics, setShowRefLyrics] = useState(false);

  const createMutation = useMutation<JobManifest, Error>({
    mutationFn: async () => {
      if (!file) throw new Error("请先选择或拖拽一份音频文件");
      return api.createJob(file, {
        separation_model: sepModel,
        multitrack_engine: mtEngine,
        review_policy: policy,
        max_retry: 2,
        export_formats: exports,
        engraving_profile: engravingProfile,
        lyrics: {
          enabled: lyricsEnabled,
          language: lyricsLanguage || null,
          reference_lyrics: referenceLyrics.trim() || null,
        },
        remake: {
          enabled: remakeEnabled,
          output_format: remakeFormat,
          target_lufs: -14.0,
          confidence_threshold: confidenceThreshold,
          force_fallback_tracks: ["vocals"],
          soundfont_id: capabilities?.available_soundfonts?.[0] ?? "musescore_general",
        },
      });
    },
    onSuccess: (manifest) => {
      setFile(null);
      setReferenceLyrics("");
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      onJobCreated(manifest.job_id);
    },
  });

  const handleReferenceFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const text = await f.text();
    setReferenceLyrics(text);
    setShowRefLyrics(true);
    e.target.value = "";
  };

  const toggleExport = (fmt: ExportFormat) => {
    setExports((prev) =>
      prev.includes(fmt) ? prev.filter((x) => x !== fmt) : [...prev, fmt],
    );
  };

  const geminiReady = Boolean(capabilities?.ai_providers?.gemini);
  const gptReady = Boolean(capabilities?.ai_providers?.gpt63a);
  const anyAiReady = geminiReady || gptReady;
  const activePolicyMeta = ALL_POLICIES.find((p) => p.id === policy);
  const fileExt = file?.name.includes(".") ? file.name.split(".").pop()?.toUpperCase() : "AUDIO";

  // Reset selected policy to human_only if user clears the currently selected AI provider
  useEffect(() => {
    if (!capabilities) return;
    const needed = activePolicyMeta?.needsAi;
    if (needed && !capabilities.ai_providers?.[needed]) {
      setPolicy("human_only");
    }
  }, [capabilities, activePolicyMeta?.needsAi]);

  const renderPolicyCard = (item: PolicyOption) => {
    const aiReady = !item.needsAi || Boolean(capabilities?.ai_providers?.[item.needsAi]);
    const activeModel = item.needsAi ? capabilities?.ai_provider_models?.[item.needsAi] : undefined;
    const selected = policy === item.id;

    return (
      <button
        key={item.id}
        type="button"
        onClick={() => {
          if (!aiReady && item.needsAi) {
            onOpenAiConfig?.(item.needsAi);
            return;
          }
          setPolicy(item.id);
        }}
        title={
          !aiReady
            ? `点击填写 ${item.needsAi === "gemini" ? "Gemini" : "GPT"} 的 Base URL、API Key 并执行冒烟测试选模型`
            : activeModel
              ? `${item.desc}（当前模型：${activeModel}）`
              : item.desc
        }
        className={`group relative flex h-full flex-col justify-between rounded-xl border p-3.5 text-left transition ${
          selected
            ? "border-[var(--accent)] bg-[var(--accent-soft)] shadow-xs ring-1 ring-[var(--accent)]"
            : aiReady
              ? "bg-[var(--bg-surface)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle)]/70"
              : "cursor-pointer border-dashed bg-[var(--bg-subtle)]/40 opacity-85 hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)]/40"
        }`}
      >
        <div>
          <div className="flex items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2">
              <span
                className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full border transition ${
                  selected
                    ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                    : "border-[var(--border-strong)] bg-[var(--bg-surface)]"
                }`}
              >
                {selected && <Check className="h-2.5 w-2.5 stroke-[3]" />}
              </span>
              <span className="truncate text-xs font-semibold text-[var(--text-primary)]">
                {item.title}
              </span>
            </div>

            {aiReady ? (
              selected ? (
                <span className="shrink-0 rounded-md bg-[var(--accent)] px-1.5 py-0.5 text-[10px] font-semibold text-white">
                  已选
                </span>
              ) : (
                <span className="shrink-0 rounded-md bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                  就绪
                </span>
              )
            ) : (
              <span className="inline-flex shrink-0 items-center gap-0.5 rounded-md border border-[var(--accent-border)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--accent)]">
                <KeyRound className="h-2.5 w-2.5" />
                去配置
              </span>
            )}
          </div>

          <p className="mt-2 text-[11px] leading-relaxed text-[var(--text-secondary)]">
            {item.desc}
          </p>

          {aiReady && activeModel && (
            <div className="mt-2 inline-flex max-w-full items-center gap-1 rounded-md border bg-[var(--bg-subtle)]/80 px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
              <span className="truncate" title={activeModel}>
                {activeModel}
              </span>
            </div>
          )}
        </div>
      </button>
    );
  };

  /* 1. Audio Upload Card */
  const uploadSection = (
    <section className="surface-card rounded-2xl p-4 sm:p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
          <span className="flex h-5 w-5 items-center justify-center rounded-md bg-[var(--accent-soft)] font-mono text-[10px] font-bold text-[var(--accent)]">
            01
          </span>
          上传原始音频
        </h2>
        <div className="flex items-center gap-1">
          {["WAV", "FLAC", "MP3", "M4A"].map((fmt) => (
            <span
              key={fmt}
              className="rounded border bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[var(--text-muted)]"
            >
              {fmt}
            </span>
          ))}
        </div>
      </div>

      <label
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          const dropped = e.dataTransfer.files[0];
          if (dropped) setFile(dropped);
        }}
        className={`group relative block cursor-pointer rounded-xl border-2 border-dashed transition ${
          isDragging
            ? "border-[var(--accent)] bg-[var(--accent-soft)]"
            : file
              ? "border-emerald-500/50 bg-emerald-500/[0.04] p-4"
              : "border-[var(--border-strong)] bg-[var(--bg-subtle)]/45 px-5 py-8 hover:border-[var(--accent)]/60 hover:bg-[var(--bg-subtle)]/80"
        }`}
      >
        {file ? (
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-3">
              <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-600 dark:text-emerald-400">
                <FileAudio className="h-5 w-5" />
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="truncate text-sm font-semibold text-[var(--text-primary)]">
                    {file.name}
                  </span>
                  <span className="shrink-0 rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                    {fileExt}
                  </span>
                </div>
                <div className="mt-0.5 flex items-center gap-2 text-xs text-[var(--text-secondary)]">
                  <span className="font-mono tabular-nums">
                    {(file.size / 1024 / 1024).toFixed(2)} MB
                  </span>
                  <span>·</span>
                  <span>已就绪，点击此处可替换音频文件</span>
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={(e) => {
                e.preventDefault();
                setFile(null);
              }}
              className="btn-secondary inline-flex shrink-0 items-center gap-1 rounded-lg px-2.5 py-1.5 text-[11px] font-medium"
            >
              <X className="h-3.5 w-3.5" /> 移除
            </button>
          </div>
        ) : (
          <div className="flex flex-col items-center text-center sm:flex-row sm:justify-between sm:text-left">
            <div className="flex flex-col items-center gap-3 sm:flex-row">
              <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl border bg-[var(--bg-surface)] text-[var(--accent)] shadow-xs transition group-hover:scale-105 group-hover:border-[var(--accent-border)]">
                <Upload className="h-5 w-5" />
              </div>
              <div>
                <div className="text-sm font-semibold text-[var(--text-primary)]">
                  点击选择音频文件，或直接拖拽到此处
                </div>
                <div className="mt-1 text-xs text-[var(--text-muted)]">
                  自动重采样至 44.1kHz 并提取全局节拍与速度网格，支持最长完整曲目
                </div>
              </div>
            </div>

            {/* Subtle studio waveform accent */}
            <div
              className="mt-4 hidden h-9 items-end gap-[3px] opacity-40 transition group-hover:opacity-75 sm:mt-0 sm:flex"
              aria-hidden="true"
            >
              {WAVEFORM_BARS.map((h, i) => (
                <span
                  key={i}
                  className="w-[3px] rounded-full"
                  style={{
                    height: `${Math.max(18, Math.round(h * 0.36))}px`,
                    backgroundColor: i % 3 === 0 ? "var(--accent)" : "var(--text-muted)",
                  }}
                />
              ))}
            </div>
          </div>
        )}
        <input
          type="file"
          accept=".wav,.flac,.mp3,.ogg,.m4a,audio/*"
          className="hidden"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
      </label>
    </section>
  );

  /* 2. Review Policy Card — Symmetrical 3 + 2 Grid (Zero orphan cards!) */
  const policySection = (
    <section className="surface-card flex flex-1 flex-col justify-between rounded-2xl p-4 sm:p-5">
      <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
          <span className="flex h-5 w-5 items-center justify-center rounded-md bg-[var(--accent-soft)] font-mono text-[10px] font-bold text-[var(--accent)]">
            02
          </span>
          阶段 5 校验策略
        </h2>

        <div className="flex flex-wrap items-center gap-1.5">
          {onOpenAiConfig && (
            <button
              type="button"
              onClick={() => onOpenAiConfig(geminiReady || !gptReady ? "gemini" : "gpt63a")}
              className="inline-flex items-center gap-1 rounded-full border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-0.5 text-[10px] font-semibold text-[var(--accent)] transition hover:brightness-95"
            >
              <KeyRound className="h-3 w-3" />
              {anyAiReady ? "切换 AI 模型 / 冒烟测试" : "配置 AI URL & Key"}
            </button>
          )}
          <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/10 px-2.5 py-0.5 text-[10px] font-semibold text-rose-700 dark:text-rose-300 ring-1 ring-rose-500/20">
            <ShieldCheck className="h-3 w-3" />
            Gemini XOR GPT
          </span>
        </div>
      </div>

      {/* Group 1: 三选一 (Exact 3-column symmetrical row) */}
      <div>
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[11px] font-semibold tracking-wide text-[var(--text-secondary)]">
            三选一 · 单通道校验
          </span>
          <span className="text-[10px] text-[var(--text-muted)]">独立直出或纯人工终审</span>
        </div>
        <div className={`grid grid-cols-1 gap-2.5 ${compact ? "" : "sm:grid-cols-3"}`}>
          {SINGLE_POLICIES.map(renderPolicyCard)}
        </div>
      </div>

      {/* Group 2: 人机三选二 (Exact 2-column symmetrical row) */}
      <div className="mt-3.5 border-t pt-3.5">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[11px] font-semibold tracking-wide text-[var(--text-secondary)]">
            人机三选二 · AI 初筛 + 人工终审
          </span>
          <span className="text-[10px] text-[var(--text-muted)]">高准确度推荐闭环</span>
        </div>
        <div className={`grid grid-cols-1 gap-2.5 ${compact ? "" : "sm:grid-cols-2"}`}>
          {HYBRID_POLICIES.map(renderPolicyCard)}
        </div>
      </div>
    </section>
  );

  /* 3. Engraving & Hybrid Lyrics Card — Clean structured rows */
  const lyricsSection = (
    <section className="surface-card rounded-2xl p-4 sm:p-5">
      <div className="mb-3.5 flex items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
          <span className="flex h-5 w-5 items-center justify-center rounded-md bg-[var(--accent-soft)] font-mono text-[10px] font-bold text-[var(--accent)]">
            03
          </span>
          曲谱排版与混合歌词
        </h2>

        <label className="inline-flex cursor-pointer items-center gap-2">
          <span className="text-[11px] font-medium text-[var(--text-secondary)]">
            人声歌词识别
          </span>
          <button
            type="button"
            role="switch"
            aria-checked={lyricsEnabled}
            onClick={() => setLyricsEnabled((v) => !v)}
            className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition ${
              lyricsEnabled ? "bg-[var(--accent)]" : "bg-[var(--bg-hover)]"
            }`}
          >
            <span
              className={`inline-block h-3.5 w-3.5 rounded-full bg-white shadow-xs transition-transform ${
                lyricsEnabled ? "translate-x-4.5" : "translate-x-1"
              }`}
            />
          </button>
        </label>
      </div>

      {/* Engraving Profile Selector */}
      <div className="rounded-xl border bg-[var(--bg-subtle)]/55 p-3">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[11px] font-semibold text-[var(--text-primary)]">
            LilyPond 曲谱排版风格
          </span>
          <span className="text-[10px] text-[var(--text-muted)]">
            {engravingProfile === "clean" ? "精简装饰音，适合打印演奏" : "保留微节奏与细节"}
          </span>
        </div>
        <div className="grid grid-cols-2 gap-1.5 rounded-lg border bg-[var(--bg-surface)] p-1 text-xs">
          <button
            type="button"
            onClick={() => setEngravingProfile("clean")}
            className={`rounded-md px-3 py-1.5 text-xs font-semibold transition ${
              engravingProfile === "clean"
                ? "bg-[var(--accent)] text-white shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            出版级简洁谱
          </button>
          <button
            type="button"
            onClick={() => setEngravingProfile("detailed")}
            className={`rounded-md px-3 py-1.5 text-xs font-semibold transition ${
              engravingProfile === "detailed"
                ? "bg-[var(--accent)] text-white shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            精细还原谱
          </button>
        </div>
      </div>

      {/* Hybrid Lyrics Options */}
      {lyricsEnabled ? (
        <div className="mt-3 space-y-2.5">
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div>
              <label className="mb-1 flex items-center gap-1 text-[11px] font-medium text-[var(--text-secondary)]">
                <Mic className="h-3 w-3" /> 演唱语言提示
              </label>
              <select
                value={lyricsLanguage}
                onChange={(e) => setLyricsLanguage(e.target.value)}
                aria-label="歌词语言提示"
                className="w-full rounded-lg border bg-[var(--bg-subtle)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent-border)] focus:outline-none"
              >
                <option value="">自动检测语种</option>
                <option value="zh">中文 (zh)</option>
                <option value="en">英文 (en)</option>
                <option value="ja">日文 (ja)</option>
                <option value="ko">韩文 (ko)</option>
              </select>
            </div>

            <div>
              <span className="mb-1 flex items-center gap-1 text-[11px] font-medium text-[var(--text-secondary)]">
                <FileText className="h-3 w-3" /> 软参考歌词（可选）
              </span>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => setShowRefLyrics((v) => !v)}
                  className={`inline-flex items-center justify-center gap-1 rounded-lg border px-2 py-1.5 text-xs font-medium transition ${
                    showRefLyrics || referenceLyrics.trim()
                      ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "bg-[var(--bg-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  <span className="truncate">
                    {referenceLyrics.trim()
                      ? `${referenceLyrics.trim().length} 字`
                      : showRefLyrics
                        ? "收起"
                        : "粘贴文本"}
                  </span>
                </button>
                <label className="inline-flex cursor-pointer items-center justify-center rounded-lg border bg-[var(--bg-subtle)] px-2 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]">
                  导入 .lrc
                  <input
                    type="file"
                    accept=".lrc,.txt,text/plain"
                    className="hidden"
                    onChange={(e) => void handleReferenceFile(e)}
                  />
                </label>
              </div>
            </div>
          </div>

          <p className="text-[11px] leading-relaxed text-[var(--text-muted)]">
            自动识别人声并对齐到音符下方；参考歌词仅用于纠正同音字与专有名词，时间轴始终以实际演唱为准。
          </p>

          {showRefLyrics && (
            <div className="space-y-1.5">
              <textarea
                rows={3}
                value={referenceLyrics}
                onChange={(e) => setReferenceLyrics(e.target.value)}
                placeholder="可选：粘贴纯文本歌词或带 [00:12.34] 时间戳的 LRC（自动过滤词曲信息与段落标签）…"
                className="w-full rounded-xl border bg-[var(--bg-subtle)]/60 p-2.5 text-xs leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-border)] focus:outline-none"
              />
              {referenceLyrics.trim() && (
                <div className="flex justify-end">
                  <button
                    type="button"
                    onClick={() => setReferenceLyrics("")}
                    className="text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  >
                    清空参考歌词
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      ) : (
        <p className="mt-2.5 text-[11px] text-[var(--text-muted)]">
          已关闭歌词识别，将生成纯器乐五线谱与简谱（适合纯音乐 / 伴奏轨）。
        </p>
      )}
    </section>
  );

  /* 4. Pipeline & Mixing Parameters Card (Always shows tidy 2x2 summary + expandable controls) */
  const advancedSection = (
    <section className="surface-card overflow-hidden rounded-2xl">
      <button
        type="button"
        onClick={() => setShowAdvanced((v) => !v)}
        className="flex w-full items-center justify-between px-4 py-3.5 text-left transition hover:bg-[var(--bg-subtle)]/50 sm:px-5"
      >
        <span className="flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
          <span className="flex h-5 w-5 items-center justify-center rounded-md bg-[var(--accent-soft)] font-mono text-[10px] font-bold text-[var(--accent)]">
            04
          </span>
          流水线与混音参数
        </span>
        <span className="inline-flex items-center gap-1 rounded-lg border bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-secondary)]">
          <Settings2 className="h-3 w-3" />
          {showAdvanced ? "收起" : "精调"}
          <ChevronDown
            className={`h-3.5 w-3.5 transition-transform duration-200 ${
              showAdvanced ? "rotate-180" : ""
            }`}
          />
        </span>
      </button>

      {/* Compact 2x2 Parameter Summary Grid when collapsed */}
      {!showAdvanced ? (
        <div className="grid grid-cols-2 gap-2 border-t bg-[var(--bg-subtle)]/35 px-4 py-3 sm:px-5">
          <div className="rounded-lg border bg-[var(--bg-surface)] px-2.5 py-2">
            <div className="text-[10px] text-[var(--text-muted)]">音源分轨</div>
            <div className="mt-0.5 truncate font-mono text-[11px] font-semibold text-[var(--text-primary)]">
              {sepModel === "htdemucs" ? "htdemucs · 4-Stem" : "htdemucs_6s · 6-Stem"}
            </div>
          </div>
          <div className="rounded-lg border bg-[var(--bg-surface)] px-2.5 py-2">
            <div className="text-[10px] text-[var(--text-muted)]">多轨转录引擎</div>
            <div className="mt-0.5 truncate font-mono text-[11px] font-semibold text-[var(--text-primary)]">
              {mtEngine === "mr_mt3" ? "MR-MT3 (默认)" : "Omnizart"}
            </div>
          </div>
          <div className="rounded-lg border bg-[var(--bg-surface)] px-2.5 py-2">
            <div className="text-[10px] text-[var(--text-muted)]">阶段 6 导出</div>
            <div className="mt-0.5 truncate text-[11px] font-semibold text-[var(--text-primary)] tabular-nums">
              {exports.length} 种曲谱格式
            </div>
          </div>
          <div className="rounded-lg border bg-[var(--bg-surface)] px-2.5 py-2">
            <div className="text-[10px] text-[var(--text-muted)]">阶段 7 重制</div>
            <div className="mt-0.5 truncate font-mono text-[11px] font-semibold text-[var(--text-primary)] tabular-nums">
              {remakeEnabled
                ? `${remakeFormat.toUpperCase()} · 阈值 ${confidenceThreshold.toFixed(2)}`
                : "已关闭"}
            </div>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3.5 border-t p-4 sm:grid-cols-2 sm:p-5">
          <div>
            <label className="mb-1.5 block text-[11px] font-medium text-[var(--text-secondary)]">
              Demucs 音源分离模型
            </label>
            <select
              value={sepModel}
              onChange={(e) => setSepModel(e.target.value as SeparationModel)}
              className="w-full rounded-lg border bg-[var(--bg-subtle)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent-border)] focus:outline-none"
            >
              <option value="htdemucs">htdemucs（4-Stem：人声/鼓/贝斯/伴奏）</option>
              <option value="htdemucs_6s">htdemucs_6s（6-Stem：含钢琴/吉他）</option>
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-[11px] font-medium text-[var(--text-secondary)]">
              多乐器 / 鼓点转录引擎
            </label>
            <select
              value={mtEngine}
              onChange={(e) => setMtEngine(e.target.value as MultiTrackEngine)}
              className="w-full rounded-lg border bg-[var(--bg-subtle)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent-border)] focus:outline-none"
            >
              <option value="mr_mt3">MR-MT3（MIT，推荐默认）</option>
              <option value="omnizart">Omnizart（MIT，备选）</option>
            </select>
          </div>

          <div className="sm:col-span-2">
            <label className="mb-1.5 block text-[11px] font-medium text-[var(--text-secondary)]">
              阶段 6 导出曲谱格式
            </label>
            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
              {EXPORT_OPTIONS.map((opt) => {
                const active = exports.includes(opt.id);
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => toggleExport(opt.id)}
                    className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-2 py-1.5 text-[11px] font-medium transition ${
                      active
                        ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {active && <Check className="h-3 w-3 shrink-0" />}
                    <span className="truncate">{opt.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="rounded-xl border bg-[var(--bg-subtle)]/50 p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-[var(--text-primary)]">
                混合重制 (-14 LUFS)
              </span>
              <button
                type="button"
                role="switch"
                aria-checked={remakeEnabled}
                onClick={() => setRemakeEnabled((v) => !v)}
                className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition ${
                  remakeEnabled ? "bg-[var(--accent)]" : "bg-[var(--bg-hover)]"
                }`}
              >
                <span
                  className={`inline-block h-3.5 w-3.5 rounded-full bg-white shadow-xs transition-transform ${
                    remakeEnabled ? "translate-x-4.5" : "translate-x-1"
                  }`}
                />
              </button>
            </div>
            {remakeEnabled && (
              <div className="mt-2.5 flex items-center justify-between gap-2">
                <span className="text-[11px] text-[var(--text-secondary)]">格式</span>
                <div className="inline-flex rounded-lg border bg-[var(--bg-surface)] p-0.5">
                  {(["flac", "wav", "mp3"] as RemakeOutputFormat[]).map((f) => (
                    <button
                      key={f}
                      type="button"
                      onClick={() => setRemakeFormat(f)}
                      className={`rounded-md px-2 py-0.5 text-[10px] font-semibold uppercase transition ${
                        remakeFormat === f
                          ? "bg-[var(--accent)] text-white"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {f}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="rounded-xl border bg-[var(--bg-subtle)]/50 p-3">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-xs font-medium text-[var(--text-primary)]">
                合成回退阈值
              </span>
              <span className="rounded border bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--text-primary)] tabular-nums">
                {confidenceThreshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0.3}
              max={0.95}
              step={0.05}
              value={confidenceThreshold}
              onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
              className="studio-slider w-full"
            />
            <div className="mt-1 text-[10px] text-[var(--text-muted)]">
              低于此置信度的分轨自动保留原轨
            </div>
          </div>
        </div>
      )}
    </section>
  );

  /* 5. Launch Action Card (Always above the fold in right column!) */
  const launchSection = (
    <section className="surface-card rounded-2xl p-4">
      <div className="mb-3 flex items-center justify-between gap-2 text-xs">
        <div className="flex min-w-0 items-center gap-2">
          <span
            className={`h-2 w-2 shrink-0 rounded-full ${
              file ? "bg-emerald-500" : "bg-amber-400"
            }`}
          />
          <span className="truncate font-medium text-[var(--text-primary)]">
            {file ? file.name : "等待上传音频文件"}
          </span>
        </div>
        <span className="shrink-0 rounded-md border bg-[var(--bg-subtle)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-secondary)]">
          {activePolicyMeta?.shortTitle ?? policy} ·{" "}
          {engravingProfile === "clean" ? "简洁谱" : "还原谱"}
        </span>
      </div>

      {createMutation.isError && (
        <div className="mb-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs font-medium text-rose-700 dark:text-rose-300">
          {createMutation.error.message}
        </div>
      )}

      <button
        type="button"
        disabled={!file || createMutation.isPending}
        onClick={() => createMutation.mutate()}
        className="btn-accent inline-flex w-full items-center justify-center gap-2 rounded-xl px-5 py-3 text-sm font-semibold disabled:cursor-not-allowed disabled:opacity-45 disabled:shadow-none"
      >
        <Sparkles className="h-4 w-4" />
        {createMutation.isPending ? "正在上传并入队…" : "启动 7 阶段自动扒谱与混合重制"}
      </button>
    </section>
  );

  if (compact) {
    return (
      <div className="space-y-4">
        {uploadSection}
        {policySection}
        {lyricsSection}
        {advancedSection}
        {launchSection}
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 items-stretch gap-4 xl:grid-cols-12">
      <div className="flex flex-col gap-4 xl:col-span-7">
        {uploadSection}
        {policySection}
      </div>

      <div className="flex flex-col gap-4 xl:col-span-5">
        {lyricsSection}
        {advancedSection}
        {launchSection}
      </div>
    </div>
  );
}
