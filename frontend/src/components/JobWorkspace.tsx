import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Circle,
  Download,
  FileMusic,
  Loader2,
  RefreshCw,
  RotateCcw,
  Sliders,
  Sparkles,
  VolumeX,
  XCircle,
} from "lucide-react";
import {
  api,
  artifactUrl,
  subscribeJobEvents,
  type EngravingProfile,
  type PatchOperation,
  type TrackRemakeEntry,
  type TrackRoute,
} from "../api/client";
import { LyricsPhraseEditor } from "./LyricsPhraseEditor";
import { PianoRollEditor } from "./PianoRollEditor";
import { ScoreViewer } from "./ScoreViewer";
import { WaveformPlayer, type AudioSourceOption } from "./WaveformPlayer";
import { getStatusMeta, POLICY_SHORT_LABELS } from "../utils/status";

const EXPORT_LABELS: Record<string, { title: string; ext: string }> = {
  musicxml: { title: "MusicXML 曲谱", ext: "XML" },
  midi: { title: "多轨净化 MIDI", ext: "MID" },
  pdf: { title: "主旋律带词 PDF", ext: "PDF" },
  full_pdf: { title: "完整总谱 PDF", ext: "PDF" },
  svg: { title: "主旋律带词 SVG", ext: "SVG" },
  mscz: { title: "MuseScore 工程", ext: "MSCZ" },
  jianpu_pdf: { title: "出版级简谱 PDF", ext: "PDF" },
  jianpu_svg: { title: "出版级简谱 SVG", ext: "SVG" },
  leadsheet_ly: { title: "LilyPond 源码", ext: "LY" },
  jianpu_source: { title: "简谱源码", ext: "TXT" },
  lyrics_lrc: { title: "同步歌词 LRC", ext: "LRC" },
};

const EQ_PRESETS = [
  "flat",
  "vocal_presence",
  "piano_carve_vocal",
  "bass_tight",
  "drums_punch",
  "guitar_mid",
  "synth_clean",
  "background_glue",
];

type WorkspaceTab = "studio" | "delivery" | "pipeline";

interface JobWorkspaceProps {
  jobId: string;
}

export function JobWorkspace({ jobId }: JobWorkspaceProps) {
  const qc = useQueryClient();
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("pipeline");
  const [userPickedTab, setUserPickedTab] = useState(false);
  const [stagedOps, setStagedOps] = useState<PatchOperation[]>([]);
  const [humanNote, setHumanNote] = useState("");
  const [editedTracks, setEditedTracks] = useState<TrackRemakeEntry[]>([]);
  const [renderVersion, setRenderVersion] = useState(0);
  const [musescoreNotice, setMusescoreNotice] = useState<string | null>(null);

  // Reset local editor state when switching jobs
  useEffect(() => {
    setStagedOps([]);
    setHumanNote("");
    setEditedTracks([]);
    setUserPickedTab(false);
    setRenderVersion(0);
    setMusescoreNotice(null);
  }, [jobId]);

  const jobQuery = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => api.getJob(jobId),
    refetchInterval: (q) => {
      const s = q.state.data?.status;
      if (!s) return 2000;
      if (s === "COMPLETED" || s === "FAILED" || s === "CANCELLED") return false;
      return s === "REMAKING" ? 1500 : 2500;
    },
  });

  useEffect(() => {
    const unsub = subscribeJobEvents(jobId, () => {
      void qc.invalidateQueries({ queryKey: ["job", jobId] });
      void qc.invalidateQueries({ queryKey: ["jobs"] });
    });
    return unsub;
  }, [jobId, qc]);

  const manifest = jobQuery.data;

  const canLoadReview = Boolean(
    manifest &&
      (manifest.stages?.["4"]?.status === "done" ||
        manifest.status === "REVIEW_AI" ||
        manifest.status === "REVIEW_HUMAN_PENDING" ||
        manifest.status === "PATCHING" ||
        manifest.status === "EXPORT_AND_REMAKE" ||
        manifest.status === "REMAKING" ||
        manifest.status === "COMPLETED"),
  );

  const reviewQuery = useQuery({
    queryKey: ["review", jobId, manifest?.retry_round],
    queryFn: () => api.getReviewPackage(jobId),
    enabled: canLoadReview,
    retry: false,
  });

  // Auto-select the most useful workspace tab when status changes (unless user explicitly switched)
  useEffect(() => {
    if (!manifest || userPickedTab) return;
    if (manifest.status === "REVIEW_HUMAN_PENDING") {
      setActiveTab("studio");
    } else if (manifest.status === "COMPLETED") {
      setActiveTab("studio");
    } else {
      setActiveTab("pipeline");
    }
  }, [manifest?.status, jobId, userPickedTab]);

  useEffect(() => {
    const planTracks = manifest?.remake_plan?.tracks;
    if (planTracks) {
      setEditedTracks(planTracks.map((t) => ({ ...t })));
    }
  }, [manifest?.remake_plan]);

  const cancelMutation = useMutation({
    mutationFn: () => api.cancelJob(jobId),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["job", jobId] });
      void qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const retryMutation = useMutation({
    mutationFn: (fromStage?: number) => api.retryJob(jobId, fromStage),
    onSuccess: () => {
      setUserPickedTab(false);
      void qc.invalidateQueries({ queryKey: ["job", jobId] });
      void qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const submitMutation = useMutation({
    mutationFn: (payload: { action: "PASS" | "PATCH"; applyAi: boolean }) =>
      api.submitHumanReview(jobId, {
        action: payload.action,
        summary:
          humanNote || (payload.action === "PASS" ? "人工终审签发通过" : "人工微调回写"),
        operations: stagedOps,
        apply_ai_suggestions: payload.applyAi,
      }),
    onSuccess: () => {
      setStagedOps([]);
      setHumanNote("");
      setUserPickedTab(false);
      void qc.invalidateQueries({ queryKey: ["job", jobId] });
      void qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const remakeMutation = useMutation({
    mutationFn: () =>
      api.triggerRemake(jobId, {
        tracks: editedTracks.map((t) => ({
          track_id: t.track_id,
          route: t.route,
          gain_db: t.gain_db,
          eq_preset: t.eq_preset,
          muted: t.muted,
        })),
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["job", jobId] });
      void qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const reEngraveMutation = useMutation({
    mutationFn: (payload: {
      engraving_profile?: EngravingProfile;
      operations?: PatchOperation[];
      summary?: string;
    }) => api.reEngraveScore(jobId, { ...payload, summary: payload.summary ?? "" }),
    onSuccess: (updatedPkg) => {
      setRenderVersion((v) => v + 1);
      setMusescoreNotice(null);
      qc.setQueryData(["review", jobId, manifest?.retry_round], updatedPkg);
      void qc.invalidateQueries({ queryKey: ["job", jobId] });
    },
  });

  const openMuseScoreMutation = useMutation({
    mutationFn: () => api.openInMuseScore(jobId),
    onSuccess: (res) => {
      setMusescoreNotice(res.message);
      if (res.launched !== "true" && res.mscz_relpath) {
        const a = document.createElement("a");
        a.href = artifactUrl(jobId, res.mscz_relpath);
        a.download = "";
        a.click();
      }
      void qc.invalidateQueries({ queryKey: ["review", jobId, manifest?.retry_round] });
    },
    onError: (err: Error) => {
      setMusescoreNotice(err.message);
    },
  });

  const importScoreMutation = useMutation({
    mutationFn: (file: File) => api.importExternalScore(jobId, file),
    onSuccess: (updatedPkg) => {
      setRenderVersion((v) => v + 1);
      setMusescoreNotice("已成功导入外部精修曲谱并重新生成 LilyPond 矢量谱面");
      qc.setQueryData(["review", jobId, manifest?.retry_round], updatedPkg);
      void qc.invalidateQueries({ queryKey: ["job", jobId] });
    },
    onError: (err: Error) => {
      setMusescoreNotice(`导入曲谱失败：${err.message}`);
    },
  });

  const audioSources = useMemo<AudioSourceOption[]>(() => {
    if (!manifest) return [];
    const list: AudioSourceOption[] = [];
    if (manifest.remake_output_relpath) {
      list.push({
        id: "remake",
        label: "★ 重制成品 (-14 LUFS)",
        url: artifactUrl(jobId, manifest.remake_output_relpath),
      });
    }
    const normRel =
      reviewQuery.data?.normalized_audio_relpath ??
      manifest.stages?.["1"]?.artifacts?.normalized_audio;
    if (normRel) {
      list.push({
        id: "orig",
        label: "原曲 (44.1kHz)",
        url: artifactUrl(jobId, normRel),
      });
    }

    const stemMap: Record<string, string> = reviewQuery.data?.stem_relpaths ?? {};
    if (Object.keys(stemMap).length > 0) {
      for (const [k, rel] of Object.entries(stemMap)) {
        list.push({ id: `stem_${k}`, label: `分轨: ${k}`, url: artifactUrl(jobId, rel) });
      }
    } else {
      const s2Artifacts = manifest.stages?.["2"]?.artifacts ?? {};
      for (const [k, v] of Object.entries(s2Artifacts)) {
        if (k !== "stems_meta" && v.endsWith(".wav")) {
          list.push({ id: `stem_${k}`, label: `分轨: ${k}`, url: artifactUrl(jobId, v) });
        }
      }
    }
    return list;
  }, [jobId, manifest, reviewQuery.data]);

  if (!manifest) {
    return (
      <div className="flex min-h-[320px] items-center justify-center gap-2 text-xs text-[var(--text-muted)]">
        <Loader2 className="h-4 w-4 animate-spin" />
        正在加载任务工作台…
      </div>
    );
  }

  const stages = [1, 2, 3, 4, 5, 6, 7]
    .map((n) => manifest.stages?.[String(n)])
    .filter((s): s is NonNullable<typeof s> => Boolean(s));

  const statusMeta = getStatusMeta(manifest.status);
  const pkg = reviewQuery.data;
  const isPendingHuman = manifest.status === "REVIEW_HUMAN_PENDING";
  const isCompleted = manifest.status === "COMPLETED";
  const isRemaking = manifest.status === "REMAKING";
  const isRunning =
    manifest.status !== "COMPLETED" &&
    manifest.status !== "FAILED" &&
    manifest.status !== "CANCELLED";
  const aiReport = pkg?.ai_report;
  const canRetryMore = pkg ? pkg.round < pkg.max_retry : false;

  const updateTrack = (trackId: string, patch: Partial<TrackRemakeEntry>) => {
    setEditedTracks((prev) =>
      prev.map((t) => (t.track_id === trackId ? { ...t, ...patch } : t)),
    );
  };

  const selectTab = (tab: WorkspaceTab) => {
    setUserPickedTab(true);
    setActiveTab(tab);
  };

  return (
    <div className="space-y-4">
      {/* Unified Job Header + Horizontal 7-Stage Pipeline */}
      <section className="surface-card rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="truncate text-lg font-bold tracking-tight text-[var(--text-primary)]">
                {manifest.filename}
              </h1>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${statusMeta.badgeClass}`}
              >
                <span className={`h-1.5 w-1.5 rounded-full ${statusMeta.dotClass}`} />
                {statusMeta.label}
              </span>
              <span className="rounded-full border bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
                Round {manifest.retry_round}/{manifest.config.max_retry}
              </span>
            </div>
            <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px] text-[var(--text-muted)]">
              <span className="font-mono">#{manifest.job_id}</span>
              <span>·</span>
              <span>
                策略：{POLICY_SHORT_LABELS[manifest.config.review_policy] ?? manifest.config.review_policy}
              </span>
              <span>·</span>
              <span>分轨：{manifest.config.separation_model}</span>
              <span>·</span>
              <span>转录：{manifest.config.multitrack_engine}</span>
            </div>
          </div>

          {/* Contextual Top Actions */}
          <div className="flex flex-wrap items-center gap-2">
            {(manifest.status === "FAILED" || manifest.status === "CANCELLED") && (
              <button
                type="button"
                disabled={retryMutation.isPending}
                onClick={() => retryMutation.mutate(undefined)}
                className="btn-secondary inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium"
              >
                <RotateCcw className="h-3.5 w-3.5" /> 断点重试
              </button>
            )}
            {isRunning && (
              <button
                type="button"
                disabled={cancelMutation.isPending}
                onClick={() => cancelMutation.mutate()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-700 dark:text-rose-300 hover:bg-rose-500/20"
              >
                <XCircle className="h-3.5 w-3.5" /> 取消任务
              </button>
            )}
          </div>
        </div>

        {/* Compact Progress + 7-Stage Stepper */}
        <div className="mt-4">
          <div className="mb-2.5 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
            <span>7 阶段全链路进度</span>
            <span className="font-mono font-semibold text-[var(--text-primary)]">
              {Math.round(manifest.progress ?? 0)}%
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
            <div
              className="h-full rounded-full transition-all duration-500"
              style={{
                width: `${Math.min(100, Math.max(2, manifest.progress ?? 0))}%`,
                backgroundColor:
                  manifest.status === "FAILED"
                    ? "#f43f5e"
                    : manifest.status === "COMPLETED"
                      ? "#10b981"
                      : "var(--accent)",
              }}
            />
          </div>

          <div className="mt-3 grid grid-cols-2 gap-1.5 sm:grid-cols-4 lg:grid-cols-7">
            {stages.map((st) => {
              const isWaitingHuman = st.stage === 5 && isPendingHuman;
              const isDone = st.status === "done";
              const isStageRunning = st.status === "running";
              const isFailed = st.status === "failed";
              return (
                <button
                  key={st.stage}
                  type="button"
                  onClick={() => {
                    if (st.stage === 5 && canLoadReview) selectTab("studio");
                    else if ((st.stage === 6 || st.stage === 7) && (isCompleted || isRemaking))
                      selectTab("delivery");
                    else selectTab("pipeline");
                  }}
                  title={st.error ?? `${st.name} (${st.status})`}
                  className={`flex flex-col rounded-xl border px-2.5 py-2 text-left transition ${
                    isWaitingHuman
                      ? "border-amber-500/60 bg-amber-500/10"
                      : isFailed
                        ? "border-rose-500/50 bg-rose-500/10"
                        : isStageRunning
                          ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                          : isDone
                            ? "bg-[var(--bg-subtle)]/55 hover:border-[var(--border-strong)]"
                            : "bg-transparent opacity-65 hover:opacity-100"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-[10px] font-semibold text-[var(--text-muted)]">
                      S{st.stage}
                    </span>
                    {isWaitingHuman ? (
                      <span className="h-2 w-2 rounded-full bg-amber-500 animate-pulse" />
                    ) : isDone ? (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
                    ) : isStageRunning ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--accent)]" />
                    ) : isFailed ? (
                      <XCircle className="h-3.5 w-3.5 text-rose-500" />
                    ) : (
                      <Circle className="h-3 w-3 text-[var(--text-muted)] opacity-50" />
                    )}
                  </div>
                  <div className="mt-1 truncate text-[11px] font-medium text-[var(--text-primary)]">
                    {st.name}
                  </div>
                  <div className="mt-0.5 text-[10px] font-mono text-[var(--text-muted)]">
                    {isWaitingHuman
                      ? "待签发"
                      : st.duration_sec != null
                        ? `${st.duration_sec.toFixed(1)}s`
                        : st.status}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </section>

      {/* Human Review Action Banner (Always visible when waiting for human sign-off) */}
      {isPendingHuman && (
        <section className="rounded-2xl border border-amber-500/40 bg-amber-500/[0.07] p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-xs font-semibold text-amber-800 dark:text-amber-300">
                <Sparkles className="h-4 w-4" />
                阶段 5 等待人工终审签发（Round {pkg?.round ?? manifest.retry_round}/
                {pkg?.max_retry ?? manifest.config.max_retry}）
              </div>
              <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                可直接在下方审听音频、核对五线谱/简谱并用钢琴卷帘微调，确认后点击右侧签发即可自动导出曲谱与重制混音。
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {aiReport?.suggested_patch && canRetryMore && (
                <button
                  type="button"
                  disabled={submitMutation.isPending}
                  onClick={() => submitMutation.mutate({ action: "PATCH", applyAi: true })}
                  className="btn-secondary inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium"
                >
                  <Sparkles className="h-3.5 w-3.5" /> 应用 AI 建议并重量化
                </button>
              )}
              {stagedOps.length > 0 && canRetryMore && (
                <button
                  type="button"
                  disabled={submitMutation.isPending}
                  onClick={() => submitMutation.mutate({ action: "PATCH", applyAi: false })}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-amber-500 px-3.5 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-50"
                >
                  <RefreshCw className="h-3.5 w-3.5" /> 提交 {stagedOps.length} 条修正并重量化
                </button>
              )}
              <button
                type="button"
                disabled={submitMutation.isPending}
                onClick={() => submitMutation.mutate({ action: "PASS", applyAi: false })}
                className="btn-accent inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold disabled:opacity-50"
              >
                <CheckCircle2 className="h-4 w-4" />
                {submitMutation.isPending ? "正在提交…" : "确认通过并导出成品"}
              </button>
            </div>
          </div>

          <div className="mt-3 flex flex-col gap-2 sm:flex-row sm:items-center">
            <input
              type="text"
              value={humanNote}
              onChange={(e) => setHumanNote(e.target.value)}
              placeholder="可选：填写本次人工终审备注或修正说明…"
              className="w-full rounded-xl border bg-[var(--bg-surface)] px-3.5 py-2 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--border-strong)] focus:outline-none"
            />
          </div>
          {submitMutation.isError && (
            <div className="mt-2 rounded-lg bg-rose-500/15 px-3 py-1.5 text-xs text-rose-700 dark:text-rose-300">
              {submitMutation.error.message}
            </div>
          )}
        </section>
      )}

      {/* Persistent Audio & MIDI A/B Player across tabs (zero reload while switching tabs!) */}
      {audioSources.length > 0 && (
        <WaveformPlayer
          sources={audioSources}
          midiUrl={pkg ? artifactUrl(jobId, pkg.midi_relpath) : undefined}
        />
      )}

      {/* Inline Workspace Segmented Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b pb-3">
        <div className="inline-flex rounded-xl border bg-[var(--bg-subtle)] p-1">
          <button
            type="button"
            onClick={() => selectTab("studio")}
            disabled={!canLoadReview}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
              activeTab === "studio"
                ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <FileMusic className="h-3.5 w-3.5" />
            曲谱与审听
            {isPendingHuman && (
              <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
            )}
          </button>

          <button
            type="button"
            onClick={() => selectTab("delivery")}
            disabled={!isCompleted && !isRemaking}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
              activeTab === "delivery"
                ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Sliders className="h-3.5 w-3.5" />
            导出与混音重制
            {isCompleted && (
              <span className="rounded-full bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-600 dark:text-emerald-400">
                {Object.keys(manifest.exports ?? {}).length}
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={() => selectTab("pipeline")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
              activeTab === "pipeline"
                ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Activity className="h-3.5 w-3.5" />
            流水线诊断
            {(manifest.warnings ?? []).length > 0 && (
              <span className="rounded-full bg-amber-500/15 px-1.5 font-mono text-[10px] text-amber-600 dark:text-amber-400">
                {(manifest.warnings ?? []).length}
              </span>
            )}
          </button>
        </div>

        {/* Quick Download shortcut when completed */}
        {isCompleted && manifest.remake_output_relpath && (
          <a
            href={artifactUrl(jobId, manifest.remake_output_relpath)}
            download
            className="btn-secondary inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium"
          >
            <Download className="h-3.5 w-3.5" />
            快捷下载重制成品
          </a>
        )}
      </div>

      {/* TAB 1: Score & Review Studio */}
      {activeTab === "studio" && (
        <div className="space-y-4">
          {!pkg ? (
            <div className="surface-card flex min-h-[220px] items-center justify-center gap-2 rounded-2xl text-xs text-[var(--text-muted)]">
              <Loader2 className="h-4 w-4 animate-spin" />
              正在加载曲谱与音符数据包…
            </div>
          ) : (
            <>
              {aiReport && (
                <div className="surface-card rounded-2xl p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
                      <Sparkles className="h-4 w-4 text-[var(--text-secondary)]" />
                      AI 校验报告（{aiReport.provider} · {aiReport.model}）
                      <span className="rounded-full border bg-[var(--bg-subtle)] px-2 py-0.5 text-[10px] uppercase">
                        {aiReport.verdict}
                      </span>
                    </div>
                    <span className="font-mono text-xs text-[var(--text-secondary)]">
                      置信度 {(aiReport.confidence * 100).toFixed(0)}%
                    </span>
                  </div>
                  <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)]">
                    {aiReport.summary}
                  </p>
                  {aiReport.suggested_patch && (
                    <div className="mt-2 text-[11px] font-medium text-[var(--text-muted)]">
                      附带 {aiReport.suggested_patch.operations?.length ?? 0} 条可执行 ScorePatch 建议
                    </div>
                  )}
                </div>
              )}

              <ScoreViewer
                jobId={jobId}
                musicxmlUrl={artifactUrl(jobId, pkg.musicxml_relpath)}
                noteIndex={pkg.note_index}
                flaggedMeasures={aiReport?.flagged_measures ?? []}
                lyricsSummary={pkg.lyrics_summary}
                scoreRenders={pkg.score_renders}
                renderVersion={renderVersion}
                cacheKey={`${manifest.updated_at}-${renderVersion}`}
                engravingBusy={reEngraveMutation.isPending || importScoreMutation.isPending}
                musescoreBusy={openMuseScoreMutation.isPending}
                musescoreNotice={musescoreNotice}
                onSwitchProfile={
                  isPendingHuman || isCompleted
                    ? (profile) =>
                        reEngraveMutation.mutate({
                          engraving_profile: profile,
                          summary: `切换至${profile === "clean" ? "出版级简洁谱" : "精细还原谱"}`,
                        })
                    : undefined
                }
                onOpenMuseScore={
                  isPendingHuman || isCompleted
                    ? () => openMuseScoreMutation.mutate()
                    : undefined
                }
                onImportScore={
                  isPendingHuman || isCompleted
                    ? (file) => importScoreMutation.mutate(file)
                    : undefined
                }
              />

              {(isPendingHuman || isCompleted) && (
                <LyricsPhraseEditor
                  noteIndex={pkg.note_index}
                  busy={reEngraveMutation.isPending}
                  onApplyBatchLyrics={(ops, summary) =>
                    reEngraveMutation.mutate({ operations: ops, summary })
                  }
                />
              )}

              <PianoRollEditor
                noteIndex={pkg.note_index}
                operations={stagedOps}
                onChangeOperations={setStagedOps}
                readOnly={!isPendingHuman}
              />
            </>
          )}
        </div>
      )}

      {/* TAB 2: Stage 6 Delivery & Stage 7 Hybrid Remake Mixer */}
      {activeTab === "delivery" && (isCompleted || isRemaking) && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
          {/* Stage 6 Exports */}
          <section className="surface-card rounded-2xl p-5 xl:col-span-5">
            <div className="mb-3.5 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
                <Download className="h-4 w-4 text-[var(--text-secondary)]" />
                阶段 6 · 曲谱与成品导出
              </h3>
              <span className="text-[11px] text-[var(--text-muted)]">
                {Object.keys(manifest.exports ?? {}).length} 项文件
              </span>
            </div>

            {manifest.remake_output_relpath && (
              <a
                href={artifactUrl(jobId, manifest.remake_output_relpath)}
                download
                className="btn-accent mb-3 flex items-center justify-between rounded-xl px-4 py-3 text-xs font-semibold shadow-xs"
              >
                <div>
                  <div>下载阶段 7 重制版成品音频</div>
                  <div className="mt-0.5 text-[10px] font-normal opacity-75">
                    母带响度标准 -14 LUFS · 可直接商用交付
                  </div>
                </div>
                <Download className="h-4 w-4 shrink-0" />
              </a>
            )}

            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-1">
              {Object.entries(manifest.exports ?? {}).map(([k, rel]) => {
                const info = EXPORT_LABELS[k] ?? { title: k, ext: "FILE" };
                return (
                  <a
                    key={k}
                    href={artifactUrl(jobId, rel)}
                    download
                    className="group flex items-center justify-between rounded-xl border bg-[var(--bg-subtle)]/50 px-3.5 py-2.5 text-xs transition hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle)]"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span className="rounded-md border bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--text-secondary)]">
                        {info.ext}
                      </span>
                      <span className="truncate font-medium text-[var(--text-primary)]">
                        {info.title}
                      </span>
                    </div>
                    <Download className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)] transition group-hover:text-[var(--text-primary)]" />
                  </a>
                );
              })}
            </div>
          </section>

          {/* Stage 7 Hybrid Remake Mixer Console */}
          <section className="surface-card rounded-2xl p-5 xl:col-span-7">
            <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
                  <Sliders className="h-4 w-4 text-[var(--text-secondary)]" />
                  阶段 7 · 分轨混合重制混音台
                </h3>
                <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                  自由切换音色库合成或保留原轨，微调 EQ 与电平增益后秒级重混
                </p>
              </div>
              <button
                type="button"
                disabled={remakeMutation.isPending || isRemaking}
                onClick={() => remakeMutation.mutate()}
                className="btn-accent inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold disabled:opacity-45"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${remakeMutation.isPending || isRemaking ? "animate-spin" : ""}`}
                />
                {isRemaking ? "正在重新混音…" : "仅重跑阶段 7 混音"}
              </button>
            </div>

            <div className="space-y-2.5">
              {editedTracks.map((t) => {
                const confPct = Math.round((t.confidence ?? 0) * 100);
                return (
                  <div
                    key={t.track_id}
                    className={`rounded-xl border p-3.5 transition ${
                      t.muted
                        ? "bg-[var(--bg-subtle)]/30 opacity-60"
                        : "bg-[var(--bg-subtle)]/55"
                    }`}
                  >
                    <div className="mb-2.5 flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2.5">
                        <span className="text-xs font-semibold uppercase tracking-wide text-[var(--text-primary)]">
                          {t.track_id}
                        </span>
                        <div className="flex items-center gap-1.5">
                          <div className="h-1.5 w-14 overflow-hidden rounded-full bg-[var(--bg-hover)]">
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${confPct}%`,
                                backgroundColor:
                                  confPct >= 70
                                    ? "#10b981"
                                    : confPct >= 45
                                      ? "#f59e0b"
                                      : "#f43f5e",
                              }}
                            />
                          </div>
                          <span className="font-mono text-[10px] text-[var(--text-muted)]">
                            置信度 {confPct}%
                          </span>
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={() => updateTrack(t.track_id, { muted: !t.muted })}
                        className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                          t.muted
                            ? "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300"
                            : "bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        <VolumeX className="h-3 w-3" />
                        {t.muted ? "已静音" : "静音"}
                      </button>
                    </div>

                    <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-12 sm:items-center">
                      <select
                        value={t.route}
                        onChange={(e) =>
                          updateTrack(t.track_id, { route: e.target.value as TrackRoute })
                        }
                        className="rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none sm:col-span-5"
                      >
                        <option value="fluidsynth">FluidSynth 音色库</option>
                        <option value="synth_engine">开源合成器 (Surge/sfizz)</option>
                        <option value="original_stem_fallback">Demucs 原轨回退</option>
                      </select>

                      <select
                        value={t.eq_preset ?? "flat"}
                        onChange={(e) => updateTrack(t.track_id, { eq_preset: e.target.value })}
                        className="rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none sm:col-span-3"
                      >
                        {EQ_PRESETS.map((eq) => (
                          <option key={eq} value={eq}>
                            EQ: {eq}
                          </option>
                        ))}
                      </select>

                      <div className="flex items-center gap-2 sm:col-span-4">
                        <input
                          type="range"
                          min={-12}
                          max={6}
                          step={0.5}
                          value={t.gain_db ?? 0}
                          onChange={(e) =>
                            updateTrack(t.track_id, { gain_db: Number(e.target.value) })
                          }
                          className="studio-slider w-full"
                        />
                        <span className="w-12 shrink-0 text-right font-mono text-[11px] font-medium tabular-nums text-[var(--text-primary)]">
                          {(t.gain_db ?? 0) > 0 ? "+" : ""}
                          {(t.gain_db ?? 0).toFixed(1)}dB
                        </span>
                      </div>
                    </div>
                  </div>
                );
              })}

              {editedTracks.length === 0 && (
                <div className="rounded-xl border bg-[var(--bg-subtle)]/40 py-8 text-center text-xs text-[var(--text-muted)]">
                  当前任务未启用分轨重制计划
                </div>
              )}
            </div>
          </section>
        </div>
      )}

      {/* TAB 3: Pipeline Diagnostics & Logs */}
      {activeTab === "pipeline" && (
        <div className="space-y-4">
          {manifest.error_message && (
            <div className="rounded-2xl border border-rose-500/35 bg-rose-500/10 p-4 text-xs text-rose-700 dark:text-rose-200">
              <strong className="font-semibold">
                执行异常（{manifest.error_code ?? "ERROR"}）：
              </strong>
              {manifest.error_message}
            </div>
          )}

          {(manifest.warnings ?? []).length > 0 && (
            <div className="rounded-2xl border border-amber-500/35 bg-amber-500/10 p-4 text-xs text-amber-800 dark:text-amber-200">
              <div className="mb-1.5 flex items-center gap-1.5 font-semibold">
                <AlertTriangle className="h-4 w-4" /> 流水线告警 / 降级记录
              </div>
              <ul className="list-disc space-y-1 pl-5 leading-relaxed">
                {(manifest.warnings ?? []).map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {stages.map((st) => {
              const artifactCount = Object.keys(st.artifacts ?? {}).length;
              return (
                <div key={st.stage} className="surface-card rounded-2xl p-4">
                  <div className="flex items-center justify-between">
                    <span className="rounded-md border bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--text-secondary)]">
                      STAGE {st.stage}
                    </span>
                    <span className="font-mono text-[11px] text-[var(--text-muted)]">
                      {st.duration_sec != null ? `${st.duration_sec.toFixed(2)}s` : "—"}
                    </span>
                  </div>
                  <div className="mt-2 text-sm font-semibold text-[var(--text-primary)]">
                    {st.name}
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
                    <span>状态：{st.status}</span>
                    {artifactCount > 0 && (
                      <span className="font-mono text-[var(--text-muted)]">
                        {artifactCount} 产物
                      </span>
                    )}
                  </div>
                  {st.error && (
                    <p className="mt-2 rounded-lg bg-rose-500/10 p-2 text-[11px] text-rose-700 dark:text-rose-300">
                      {st.error}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
