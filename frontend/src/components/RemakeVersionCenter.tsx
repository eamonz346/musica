import { useEffect, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  CheckCircle2,
  Download,
  Headphones,
  Layers,
  Loader2,
  Mic,
  Play,
  Plus,
  Sparkles,
  Trash2,
  Upload,
  VolumeX,
  Wand2,
} from "lucide-react";
import {
  api,
  artifactUrl,
  type AIProviderId,
  type HumanizeStyle,
  type JobManifest,
  type NoteIndex,
  type RemakeArrangementPlan,
  type RemakeOutputFormat,
  type RemakeVersionRecord,
  type ReverbPreset,
  type SystemCapabilities,
  type TimbreCatalog,
  type TimbreMode,
  type TrackArrangementEntry,
  type VocalEngine,
} from "../api/client";
import { TimbreSelector, type TimbreSelectionPatch } from "./TimbreSelector";

const EQ_PRESETS = [
  { id: "flat", label: "Flat 直通" },
  { id: "vocal_presence", label: "Vocal 人声临场" },
  { id: "piano_carve_vocal", label: "Piano 避让人声" },
  { id: "bass_tight", label: "Bass 紧致低频" },
  { id: "drums_punch", label: "Drums 冲击感" },
  { id: "guitar_mid", label: "Guitar 中频突出" },
  { id: "synth_clean", label: "Synth 清澈滤波" },
  { id: "background_glue", label: "Pad 铺底融合" },
];

const REVERB_PRESETS: { id: ReverbPreset; label: string }[] = [
  { id: "dry", label: "Dry 无混响" },
  { id: "room", label: "Room 录音室小房间" },
  { id: "plate", label: "Plate 经典板式混响" },
  { id: "hall", label: "Hall 音乐厅大空间" },
  { id: "lofi_ambient", label: "Lo-fi 温暖暗调空间" },
];

const HUMANIZE_STYLES: { id: HumanizeStyle; label: string }[] = [
  { id: "natural", label: "Natural 自然原声" },
  { id: "lofi_swing", label: "Lo-fi Swing 慵懒摇摆" },
  { id: "tight_groove", label: "Tight Groove 紧致律动" },
  { id: "expressive_ballad", label: "Expressive 抒情叙事" },
];

const STYLE_CHIPS = [
  "国风二胡主奏 + 清雅木吉他与柔和弦乐",
  "复古 Lo-fi 慵懒女声 + Rhodes 电钢摇摆律动",
  "独立摇滚清亮男声 + 真实电贝斯与强力鼓组",
  "室内古典大提琴与音乐会大钢琴抒情改编",
];

interface RemakeVersionCenterProps {
  jobId: string;
  manifest: JobManifest;
  noteIndex?: NoteIndex;
  catalog?: TimbreCatalog;
  capabilities?: SystemCapabilities;
  versions: RemakeVersionRecord[];
  previewBusy: boolean;
  onPlayVersionInTopPlayer: (ver: RemakeVersionRecord) => void;
  onPreviewPlan: (plan: RemakeArrangementPlan, soloTrackId?: string) => void;
}

function buildInitialDraftPlan(
  manifest: JobManifest,
  noteIndex: NoteIndex | undefined,
  catalog: TimbreCatalog | undefined,
  nextIdx: number,
): RemakeArrangementPlan {
  if (manifest.remake_plan && manifest.remake_plan.tracks && manifest.remake_plan.tracks.length > 0) {
    return {
      ...manifest.remake_plan,
      version_name: `v${nextIdx} · 自定义风格版`,
      tracks: manifest.remake_plan.tracks.map((t) => ({
        ...t,
        vc_params: {
          f0_up_key: t.vc_params?.f0_up_key ?? 0,
          formant_shift: t.vc_params?.formant_shift ?? 0,
          index_rate: t.vc_params?.index_rate ?? 0.75,
          protect: t.vc_params?.protect ?? 0.33,
          diffusion_steps: t.vc_params?.diffusion_steps ?? 25,
        },
      })),
    };
  }

  const sfzList =
    catalog?.synth_backends?.find((b) => b.id === "sfizz" && b.available)?.presets ?? [];
  const pickSfz = (...kws: string[]) => {
    for (const kw of kws) {
      const hit = sfzList.find((p) => p.id.toLowerCase().includes(kw.toLowerCase()));
      if (hit) return hit.id;
    }
    return null;
  };
  const firstRef = catalog?.vc_references?.[0]?.id ?? null;
  const tracks: TrackArrangementEntry[] = (noteIndex?.tracks ?? []).map((tr) => {
    const tid = tr.track_id.toLowerCase();
    if (tid.includes("vocal")) {
      return {
        track_id: tid,
        route: firstRef ? "vocal_seed_vc" : "fluidsynth",
        reason: "Seed-VC 零样本换声",
        keep_original_stem: false,
        gm_program: 73,
        is_drum: false,
        soundfont_id: "musescore_general",
        vocal_model_or_ref: firstRef,
        vc_params: {
          f0_up_key: 0,
          formant_shift: 0,
          index_rate: 0.75,
          protect: 0.33,
          diffusion_steps: 25,
        },
        gain_db: 0.5,
        pan: 0.0,
        reverb_preset: "plate",
        reverb_mix: 0.22,
        eq_preset: "vocal_presence",
        muted: false,
      };
    }
    const sfzPreset =
      tid === "piano"
        ? pickSfz("jrhodes-stereo", "salamander")
        : tid === "drums"
          ? pickSfz("02-full-kit", "virtuosity")
          : tid === "guitar"
            ? pickSfz("emily_clean")
            : tid === "bass"
              ? pickSfz("growlybass_clean")
              : pickSfz("01- bowed", "cello", "warm_analog_pad");

    return {
      track_id: tid,
      route: sfzPreset ? "synth_engine" : "fluidsynth",
      reason: "100% 乐谱驱动重合成",
      keep_original_stem: false,
      gm_program: tr.gm_program ?? 0,
      is_drum: Boolean(tr.is_drum),
      soundfont_id: "musescore_general",
      synth_backend: sfzPreset ? "sfizz" : null,
      synth_preset: sfzPreset,
      vc_params: {
        f0_up_key: 0,
        formant_shift: 0,
        index_rate: 0.75,
        protect: 0.33,
        diffusion_steps: 25,
      },
      gain_db: 0.0,
      pan: tid === "piano" ? -0.14 : tid === "guitar" ? 0.24 : 0.0,
      reverb_preset: tid === "bass" ? "dry" : "room",
      reverb_mix: tid === "bass" ? 0.0 : 0.18,
      eq_preset:
        tid === "piano"
          ? "piano_carve_vocal"
          : tid === "bass"
            ? "bass_tight"
            : tid === "drums"
              ? "drums_punch"
              : "flat",
      muted: false,
    };
  });

  return {
    version_name: `v${nextIdx} · 风格重制版`,
    style_prompt: "",
    rationale: "",
    timbre_mode: "manual",
    vocal_engine: firstRef ? "seed_vc" : "instrument_lead",
    vocal_model_or_ref: firstRef,
    transpose_semitones: 0,
    bpm_scale: 1.0,
    humanize_style: "natural",
    sample_rate: 44100,
    target_lufs: -14.0,
    output_format: "flac",
    tracks,
  };
}

export function RemakeVersionCenter({
  jobId,
  manifest,
  noteIndex,
  catalog,
  capabilities,
  versions,
  previewBusy,
  onPlayVersionInTopPlayer,
  onPreviewPlan,
}: RemakeVersionCenterProps) {
  const qc = useQueryClient();
  const [editingVersionId, setEditingVersionId] = useState<string | null>(null);
  const [mode, setMode] = useState<TimbreMode>("manual");
  const [aiProvider, setAiProvider] = useState<AIProviderId>("gemini");
  const [stylePrompt, setStylePrompt] = useState("");
  const [plan, setPlan] = useState<RemakeArrangementPlan>(() =>
    buildInitialDraftPlan(manifest, noteIndex, catalog, versions.length + 1),
  );
  const [notice, setNotice] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const geminiReady = Boolean(capabilities?.ai_providers?.gemini);
  const gptReady = Boolean(capabilities?.ai_providers?.gpt63a);
  const anyAiReady = geminiReady || gptReady;

  useEffect(() => {
    if (aiProvider === "gemini" && !geminiReady && gptReady) {
      setAiProvider("gpt63a");
    } else if (aiProvider === "gpt63a" && !gptReady && geminiReady) {
      setAiProvider("gemini");
    }
  }, [aiProvider, geminiReady, gptReady]);

  // Auto-load initial version (especially DRAFT from ai_draft_then_human!) once versions arrive
  useEffect(() => {
    if (versions.length > 0 && plan.tracks?.length === 0) {
      const first = versions[0];
      if (first) {
        setPlan(first.arrangement_plan);
        setStylePrompt(first.style_prompt);
        setMode(first.timbre_mode);
        if (first.status === "DRAFT") {
          setEditingVersionId(first.version_id);
        }
      }
    }
  }, [versions, plan.tracks?.length]);

  const loadVersionIntoEditor = (ver: RemakeVersionRecord) => {
    setErrorMsg(null);
    setPlan({
      ...ver.arrangement_plan,
      version_name:
        ver.status === "DRAFT"
          ? ver.version_name
          : `v${versions.length + 1} · 基于 ${ver.version_name}`,
    });
    setMode(ver.timbre_mode);
    setStylePrompt(ver.style_prompt);
    if (ver.ai_provider === "gemini" || ver.ai_provider === "gpt63a") {
      setAiProvider(ver.ai_provider);
    }
    setEditingVersionId(ver.status === "DRAFT" ? ver.version_id : null);
    setNotice(
      ver.status === "DRAFT"
        ? `已载入草案「${ver.version_name}」，微调后点击下方确认渲染即可出片`
        : `已复制「${ver.version_name}」的配器参数作为新版本起点`,
    );
  };

  const aiSuggestMutation = useMutation({
    mutationFn: () => {
      setErrorMsg(null);
      setNotice(null);
      return api.aiSuggestRemakePlan(jobId, {
        ai_provider: aiProvider,
        style_prompt: stylePrompt.trim() || "现代差异化风格重制，层次立体，音色耳目一新",
        version_name: `v${versions.length + 1} · ${stylePrompt.trim().slice(0, 16) || "AI 风格配器"}`,
        output_format: plan.output_format ?? "flac",
      });
    },
    onSuccess: (suggested) => {
      setPlan(suggested);
      setNotice(`AI 已按白名单生成配器草案，您可以先点「前 16s 试听」或微调任意轨道后再渲染正式版`);
    },
    onError: (err: Error) => setErrorMsg(err.message),
  });

  const createVersionMutation = useMutation({
    mutationFn: (autoDirectAi: boolean) => {
      setErrorMsg(null);
      setNotice(null);
      if (autoDirectAi) {
        return api.createRemakeVersion(jobId, {
          version_name: `v${versions.length + 1} · ${stylePrompt.trim().slice(0, 18) || "AI 自动重制版"}`,
          timbre_mode: "ai_auto",
          style_prompt: stylePrompt.trim() || "现代差异化风格重制",
          ai_provider: aiProvider,
          auto_render: true,
        });
      }
      return api.createRemakeVersion(jobId, {
        version_name: plan.version_name || `v${versions.length + 1} · 风格重制版`,
        timbre_mode: mode,
        style_prompt: stylePrompt.trim() || (plan.style_prompt ?? ""),
        ai_provider: mode === "manual" ? null : aiProvider,
        arrangement_plan: plan,
        auto_render: true,
      });
    },
    onSuccess: (ver) => {
      setEditingVersionId(null);
      setNotice(`已启动渲染新版本「${ver.version_name}」，主任务保持已完成状态可继续浏览下载`);
      void qc.invalidateQueries({ queryKey: ["remake-versions", jobId] });
      void qc.invalidateQueries({ queryKey: ["job", jobId] });
    },
    onError: (err: Error) => setErrorMsg(err.message),
  });

  const updateDraftMutation = useMutation({
    mutationFn: (versionId: string) => {
      setErrorMsg(null);
      return api.updateRemakeVersion(jobId, versionId, {
        version_name: plan.version_name,
        arrangement_plan: plan,
        trigger_render: true,
      });
    },
    onSuccess: (ver) => {
      setEditingVersionId(null);
      setNotice(`草案「${ver.version_name}」已确认并开始后台渲染`);
      void qc.invalidateQueries({ queryKey: ["remake-versions", jobId] });
    },
    onError: (err: Error) => setErrorMsg(err.message),
  });

  const deleteVersionMutation = useMutation({
    mutationFn: (versionId: string) => api.deleteRemakeVersion(jobId, versionId),
    onSuccess: (_, deletedId) => {
      if (editingVersionId === deletedId) setEditingVersionId(null);
      void qc.invalidateQueries({ queryKey: ["remake-versions", jobId] });
      void qc.invalidateQueries({ queryKey: ["job", jobId] });
    },
    onError: (err: Error) => setErrorMsg(err.message),
  });

  const uploadVcRefMutation = useMutation({
    mutationFn: (file: File) => api.uploadVCReference(file),
    onSuccess: (refInfo) => {
      void qc.invalidateQueries({ queryKey: ["timbres"] });
      setPlan((prev) => ({
        ...prev,
        vocal_engine: "seed_vc",
        vocal_model_or_ref: refInfo.id,
        tracks: (prev.tracks ?? []).map((t) =>
          t.track_id.toLowerCase().includes("vocal")
            ? {
                ...t,
                route: "vocal_seed_vc",
                keep_original_stem: false,
                vocal_model_or_ref: refInfo.id,
              }
            : t,
        ),
      }));
      setNotice(`已上传并选用 Seed-VC 参考声线：${refInfo.label}`);
    },
    onError: (err: Error) => setErrorMsg(err.message),
  });

  const importDryVocalMutation = useMutation({
    mutationFn: (file: File) => api.importCustomVocalWav(jobId, file),
    onSuccess: (updated) => {
      qc.setQueryData(["job", jobId], updated);
      setNotice("已注入自录人声干声！可继续使用 Seed-VC/RVC 换声，或切换「手动保留原干声」直接混入");
    },
    onError: (err: Error) => setErrorMsg(err.message),
  });

  const updateTrack = (trackId: string, patch: Partial<TrackArrangementEntry>) => {
    setPlan((prev) => {
      const nextTracks = (prev.tracks ?? []).map((t) =>
        t.track_id === trackId ? { ...t, ...patch } : t,
      );
      let nextVocalEng: VocalEngine = prev.vocal_engine ?? "seed_vc";
      let nextVocalRef = prev.vocal_model_or_ref ?? null;
      const vTrack = nextTracks.find((t) => t.track_id.toLowerCase().includes("vocal"));
      if (vTrack) {
        if (vTrack.route === "vocal_seed_vc") {
          nextVocalEng = "seed_vc";
          nextVocalRef = vTrack.vocal_model_or_ref ?? null;
        } else if (vTrack.route === "vocal_rvc") {
          nextVocalEng = "rvc_v2";
          nextVocalRef = vTrack.vocal_model_or_ref ?? null;
        } else if (vTrack.route === "manual_original") {
          nextVocalEng = "manual_original";
        } else {
          nextVocalEng = "instrument_lead";
        }
      }
      return {
        ...prev,
        vocal_engine: nextVocalEng,
        vocal_model_or_ref: nextVocalRef,
        tracks: nextTracks,
      };
    });
  };

  const applyTimbrePatch = (trackId: string, patch: TimbreSelectionPatch) => {
    updateTrack(trackId, {
      ...(patch.route !== undefined ? { route: patch.route } : {}),
      ...(patch.keep_original_stem !== undefined
        ? { keep_original_stem: patch.keep_original_stem }
        : {}),
      ...(patch.gm_program !== undefined ? { gm_program: patch.gm_program } : {}),
      ...(patch.soundfont_id !== undefined ? { soundfont_id: patch.soundfont_id } : {}),
      ...(patch.synth_backend !== undefined ? { synth_backend: patch.synth_backend } : {}),
      ...(patch.synth_preset !== undefined ? { synth_preset: patch.synth_preset } : {}),
      ...(patch.vocal_model_or_ref !== undefined
        ? { vocal_model_or_ref: patch.vocal_model_or_ref }
        : {}),
    });
  };

  return (
    <div className="space-y-4">
      {/* 1. Multi-Version Gallery (SQLite remake_versions) */}
      <section className="surface-card rounded-2xl p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
              <Layers className="h-4 w-4 text-[var(--accent)]" />
              多版本风格重制库（同曲多风格并存 · 一键 A/B 对比）
            </h3>
            <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">
              每个版本独立落盘于 07_remake/v_&#123;version_id&#125;/ 并持久化至 SQLite remake_versions 表
            </p>
          </div>

          <button
            type="button"
            onClick={() => {
              setEditingVersionId(null);
              setPlan(buildInitialDraftPlan(manifest, noteIndex, catalog, versions.length + 1));
              setNotice("已初始化全新空白配器版本草稿");
            }}
            className="btn-secondary inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium"
          >
            <Plus className="h-3.5 w-3.5" /> 新建空白版本配置
          </button>
        </div>

        {versions.length === 0 ? (
          <div className="rounded-xl border border-dashed bg-[var(--bg-subtle)]/40 py-6 text-center text-xs text-[var(--text-muted)]">
            暂无已保存的风格重制版本，请在下方选择音色或让 AI 自动配器后点击渲染
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {versions.map((ver) => {
              const isRendering = ver.status === "RENDERING";
              const isDone = ver.status === "COMPLETED";
              const isDraft = ver.status === "DRAFT";
              const isFailed = ver.status === "FAILED";
              return (
                <div
                  key={ver.version_id}
                  className={`flex flex-col justify-between rounded-xl border p-3.5 transition ${
                    editingVersionId === ver.version_id
                      ? "border-[var(--accent)] bg-[var(--accent-soft)]/50 ring-1 ring-[var(--accent)]"
                      : "bg-[var(--bg-subtle)]/45 hover:border-[var(--border-strong)]"
                  }`}
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="truncate text-xs font-bold text-[var(--text-primary)]">
                            {ver.version_name}
                          </span>
                          <span
                            className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                              isDone
                                ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                : isRendering
                                  ? "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                                  : isDraft
                                    ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
                                    : "bg-rose-500/15 text-rose-700 dark:text-rose-300"
                            }`}
                          >
                            {isRendering ? "渲染中…" : isDraft ? "AI 草案待确认" : ver.status}
                          </span>
                        </div>

                        <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[10px] text-[var(--text-muted)]">
                          <span className="rounded border bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono">
                            {ver.vocal_engine}
                          </span>
                          {ver.transpose_semitones !== 0 && (
                            <span className="rounded border bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono">
                              移调 {ver.transpose_semitones > 0 ? `+${ver.transpose_semitones}` : ver.transpose_semitones}
                            </span>
                          )}
                          {Math.abs(ver.bpm_scale - 1.0) > 0.01 && (
                            <span className="rounded border bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono">
                              {ver.bpm_scale.toFixed(2)}x 速度
                            </span>
                          )}
                          <span className="rounded border bg-[var(--bg-surface)] px-1.5 py-0.5">
                            {ver.humanize_style}
                          </span>
                          {ver.measured_lufs != null && (
                            <span className="font-mono text-emerald-600 dark:text-emerald-400">
                              {ver.measured_lufs.toFixed(1)} LUFS
                            </span>
                          )}
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={() => deleteVersionMutation.mutate(ver.version_id)}
                        title="删除该版本及磁盘产物"
                        className="rounded-lg p-1 text-[var(--text-muted)] hover:bg-rose-500/15 hover:text-rose-600"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    {ver.style_prompt && (
                      <p className="mt-1.5 line-clamp-1 text-[11px] text-[var(--text-secondary)]">
                        风格：{ver.style_prompt}
                      </p>
                    )}
                    {isFailed && ver.error_message && (
                      <p className="mt-1.5 text-[11px] text-rose-600 dark:text-rose-400">
                        失败：{ver.error_message}
                      </p>
                    )}
                  </div>

                  <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t pt-2.5">
                    {isDone && ver.output_relpath && (
                      <>
                        <button
                          type="button"
                          onClick={() => onPlayVersionInTopPlayer(ver)}
                          className="btn-accent inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-semibold"
                        >
                          <Play className="h-3 w-3" /> 顶部波形试听
                        </button>
                        <a
                          href={artifactUrl(jobId, ver.output_relpath)}
                          download={`${ver.version_name}.${ver.output_format}`}
                          className="btn-secondary inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-medium"
                        >
                          <Download className="h-3 w-3" /> 下载 {ver.output_format.toUpperCase()}
                        </a>
                      </>
                    )}
                    {isRendering && (
                      <span className="inline-flex items-center gap-1 text-[11px] text-[var(--accent)]">
                        <Loader2 className="h-3 w-3 animate-spin" /> 后台合成与混音中…
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={() => loadVersionIntoEditor(ver)}
                      className="btn-secondary ml-auto inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-medium"
                    >
                      {isDraft ? "载入微调并渲染" : "以此为模板改版"}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 2. v2.0 Timbre & Voice Arrangement Console */}
      <section className="surface-card rounded-2xl p-4 sm:p-5">
        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
              <Wand2 className="h-4 w-4 text-[var(--accent)]" />
              v2.0 音色与声线配器中心（告别原轨复刻 · 100% 乐谱重合成 + RVC/Seed-VC 换声）
            </h3>
            <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">
              支持纯手动挑音色、AI 按风格全自动直出、或 AI 先出草案再由您试听微调后渲染
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <label className="btn-secondary inline-flex cursor-pointer items-center gap-1 rounded-xl px-2.5 py-1.5 text-[11px] font-medium">
              {uploadVcRefMutation.isPending ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Mic className="h-3.5 w-3.5 text-[var(--accent)]" />
              )}
              上传 5~15s Seed-VC 参考声线
              <input
                type="file"
                accept=".wav,.flac,.mp3,.ogg,.m4a,audio/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) uploadVcRefMutation.mutate(f);
                  e.target.value = "";
                }}
              />
            </label>

            <label className="btn-secondary inline-flex cursor-pointer items-center gap-1 rounded-xl px-2.5 py-1.5 text-[11px] font-medium">
              {importDryVocalMutation.isPending ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Upload className="h-3.5 w-3.5" />
              )}
              {manifest.custom_vocal_relpath ? "替换自录人声干声" : "注入自录人声干声"}
              <input
                type="file"
                accept=".wav,.flac,.mp3,.ogg,.m4a,audio/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) importDryVocalMutation.mutate(f);
                  e.target.value = "";
                }}
              />
            </label>
          </div>
        </div>

        {notice && (
          <div className="mb-3 flex items-center gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-800 dark:text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{notice}</span>
          </div>
        )}
        {errorMsg && (
          <div className="mb-3 rounded-xl border border-rose-500/35 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-200">
            {errorMsg}
          </div>
        )}

        {/* Mode Switcher */}
        <div className="mb-3.5 grid grid-cols-1 gap-2 sm:grid-cols-3">
          {(
            [
              {
                id: "manual",
                title: "① 纯手动选色配器",
                sub: "逐轨自由挑 SFZ / GM / VST3 与换声声线",
              },
              {
                id: "ai_draft_then_human",
                title: "② AI 出草案 → 人工微调",
                sub: "外部大模型按风格选音色并给理由，可改可试听",
              },
              {
                id: "ai_auto",
                title: "③ AI 全自动配器直出",
                sub: "输入目标风格一键由大模型选色并后台直接出片",
              },
            ] as { id: TimbreMode; title: string; sub: string }[]
          ).map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setMode(m.id)}
              className={`rounded-xl border p-3 text-left transition ${
                mode === m.id
                  ? "border-[var(--accent)] bg-[var(--accent-soft)] ring-1 ring-[var(--accent)]"
                  : "bg-[var(--bg-subtle)]/45 hover:border-[var(--border-strong)]"
              }`}
            >
              <div className="text-xs font-semibold text-[var(--text-primary)]">{m.title}</div>
              <div className="mt-0.5 text-[10px] text-[var(--text-secondary)]">{m.sub}</div>
            </button>
          ))}
        </div>

        {/* AI Style Prompt & Strict Single-AI Selector */}
        {mode !== "manual" && (
          <div className="mb-4 space-y-2.5 rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)]/35 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[var(--text-primary)]">
                外部大模型选音色（读取实时 TimbreCatalog 白名单 · 无本地静态模板降级）
              </span>
              <div className="inline-flex items-center gap-1 rounded-lg border bg-[var(--bg-surface)] p-0.5 text-xs">
                <button
                  type="button"
                  disabled={!geminiReady}
                  onClick={() => setAiProvider("gemini")}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition disabled:opacity-40 ${
                    aiProvider === "gemini"
                      ? "bg-[var(--accent)] text-white"
                      : "text-[var(--text-secondary)]"
                  }`}
                >
                  Gemini
                </button>
                <button
                  type="button"
                  disabled={!gptReady}
                  onClick={() => setAiProvider("gpt63a")}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition disabled:opacity-40 ${
                    aiProvider === "gpt63a"
                      ? "bg-[var(--accent)] text-white"
                      : "text-[var(--text-secondary)]"
                  }`}
                >
                  GPT
                </button>
              </div>
            </div>

            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                type="text"
                value={stylePrompt}
                onChange={(e) => setStylePrompt(e.target.value)}
                placeholder="描述目标风格、情绪、主奏乐器或男女声转换要求…"
                className="flex-1 rounded-xl border bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none"
              />
              {mode === "ai_draft_then_human" ? (
                <button
                  type="button"
                  disabled={!anyAiReady || aiSuggestMutation.isPending}
                  onClick={() => aiSuggestMutation.mutate()}
                  className="btn-accent inline-flex shrink-0 items-center justify-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold disabled:opacity-45"
                >
                  {aiSuggestMutation.isPending ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5" />
                  )}
                  {aiSuggestMutation.isPending ? "AI 正在编曲选色…" : "生成 AI 配器草案"}
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!anyAiReady || createVersionMutation.isPending}
                  onClick={() => createVersionMutation.mutate(true)}
                  className="btn-accent inline-flex shrink-0 items-center justify-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold disabled:opacity-45"
                >
                  {createVersionMutation.isPending ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5" />
                  )}
                  AI 一键自动配器并直接渲染新版本
                </button>
              )}
            </div>

            <div className="flex flex-wrap gap-1.5">
              {STYLE_CHIPS.map((chip) => (
                <button
                  key={chip}
                  type="button"
                  onClick={() => setStylePrompt(chip)}
                  className="rounded-full border bg-[var(--bg-surface)] px-2.5 py-0.5 text-[10px] text-[var(--text-secondary)] transition hover:border-[var(--accent)] hover:text-[var(--accent)]"
                >
                  {chip}
                </button>
              ))}
            </div>

            {plan.rationale && (
              <div className="rounded-lg border bg-[var(--bg-surface)]/90 p-2.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                <strong className="text-[var(--text-primary)]">AI 配器思路：</strong>
                {plan.rationale}
              </div>
            )}
          </div>
        )}

        {/* Global Arrangement Controls (Version Name, Transpose, BPM Scale, Humanize Style, Format) */}
        <div className="mb-4 grid grid-cols-1 gap-3 rounded-xl border bg-[var(--bg-subtle)]/45 p-3.5 sm:grid-cols-2 lg:grid-cols-5">
          <div>
            <label className="mb-1 block text-[10px] font-medium text-[var(--text-muted)]">
              版本名称
            </label>
            <input
              type="text"
              value={plan.version_name ?? ""}
              onChange={(e) => setPlan((p) => ({ ...p, version_name: e.target.value }))}
              className="w-full rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-primary)]"
            />
          </div>

          <div>
            <label className="mb-1 flex items-center justify-between text-[10px] font-medium text-[var(--text-muted)]">
              <span>全局移调 (±12 半音)</span>
              <span className="font-mono text-[var(--text-primary)]">
                {(plan.transpose_semitones ?? 0) > 0
                  ? `+${plan.transpose_semitones}`
                  : plan.transpose_semitones ?? 0}{" "}
                st
              </span>
            </label>
            <input
              type="range"
              min={-12}
              max={12}
              step={1}
              value={plan.transpose_semitones ?? 0}
              onChange={(e) =>
                setPlan((p) => ({ ...p, transpose_semitones: Number(e.target.value) }))
              }
              className="studio-slider mt-1.5 w-full"
            />
          </div>

          <div>
            <label className="mb-1 flex items-center justify-between text-[10px] font-medium text-[var(--text-muted)]">
              <span>速度缩放 (0.85x~1.25x)</span>
              <span className="font-mono text-[var(--text-primary)]">
                {(plan.bpm_scale ?? 1.0).toFixed(2)}x
              </span>
            </label>
            <input
              type="range"
              min={0.85}
              max={1.25}
              step={0.05}
              value={plan.bpm_scale ?? 1.0}
              onChange={(e) => setPlan((p) => ({ ...p, bpm_scale: Number(e.target.value) }))}
              className="studio-slider mt-1.5 w-full"
            />
          </div>

          <div>
            <label className="mb-1 block text-[10px] font-medium text-[var(--text-muted)]">
              演奏律动风格 (Humanize)
            </label>
            <select
              value={plan.humanize_style ?? "natural"}
              onChange={(e) =>
                setPlan((p) => ({ ...p, humanize_style: e.target.value as HumanizeStyle }))
              }
              className="w-full rounded-lg border bg-[var(--bg-surface)] px-2 py-1.5 text-xs text-[var(--text-primary)]"
            >
              {HUMANIZE_STYLES.map((h) => (
                <option key={h.id} value={h.id}>
                  {h.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-[10px] font-medium text-[var(--text-muted)]">
              母带导出格式 (-14 LUFS)
            </label>
            <div className="grid grid-cols-3 rounded-lg border bg-[var(--bg-surface)] p-0.5">
              {(["flac", "wav", "mp3"] as RemakeOutputFormat[]).map((fmt) => (
                <button
                  key={fmt}
                  type="button"
                  onClick={() => setPlan((p) => ({ ...p, output_format: fmt }))}
                  className={`rounded-md py-1 text-[11px] font-semibold uppercase transition ${
                    (plan.output_format ?? "flac") === fmt
                      ? "bg-[var(--accent)] text-white"
                      : "text-[var(--text-secondary)]"
                  }`}
                >
                  {fmt}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Per-Track Timbre, VC Formant/Octave, Explicit Keep-Original, Pan, Reverb, EQ & Gain */}
        <div className="space-y-2.5">
          {(plan.tracks ?? []).map((t) => {
            const isVc = t.route === "vocal_seed_vc" || t.route === "vocal_rvc";
            const vcParams = t.vc_params ?? {
              f0_up_key: 0,
              formant_shift: 0,
              index_rate: 0.75,
              protect: 0.33,
              diffusion_steps: 25,
            };
            return (
              <div
                key={t.track_id}
                className={`rounded-xl border p-3.5 transition ${
                  t.muted ? "bg-[var(--bg-subtle)]/25 opacity-60" : "bg-[var(--bg-subtle)]/55"
                }`}
              >
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-bold uppercase tracking-wide text-[var(--text-primary)]">
                      {t.track_id}
                    </span>
                    {t.reason && (
                      <span className="rounded-md border bg-[var(--bg-surface)] px-2 py-0.5 text-[10px] text-[var(--text-secondary)]">
                        {t.reason}
                      </span>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border bg-[var(--bg-surface)] px-2 py-1 text-[11px] text-[var(--text-secondary)]">
                      <input
                        type="checkbox"
                        checked={Boolean(t.keep_original_stem || t.route === "manual_original")}
                        onChange={(e) => {
                          const keep = e.target.checked;
                          updateTrack(t.track_id, {
                            keep_original_stem: keep,
                            route: keep
                              ? "manual_original"
                              : t.track_id.includes("vocal")
                                ? "vocal_seed_vc"
                                : t.synth_preset
                                  ? "synth_engine"
                                  : "fluidsynth",
                            reason: keep ? "显式手动保留原分轨" : "100% 乐谱/换声重合成",
                          });
                        }}
                      />
                      保留原轨
                    </label>

                    <button
                      type="button"
                      disabled={previewBusy}
                      onClick={() => onPreviewPlan(plan, t.track_id)}
                      className="btn-secondary inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium disabled:opacity-45"
                    >
                      <Headphones className="h-3 w-3" /> 单轨试听
                    </button>

                    <button
                      type="button"
                      onClick={() => updateTrack(t.track_id, { muted: !t.muted })}
                      className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                        t.muted
                          ? "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300"
                          : "bg-[var(--bg-surface)] text-[var(--text-secondary)]"
                      }`}
                    >
                      <VolumeX className="h-3 w-3" />
                      {t.muted ? "已静音" : "静音"}
                    </button>
                  </div>
                </div>

                <TimbreSelector
                  catalog={catalog}
                  trackId={t.track_id}
                  route={t.route}
                  gmProgram={t.gm_program ?? 0}
                  isDrum={Boolean(t.is_drum)}
                  soundfontId={t.soundfont_id ?? "musescore_general"}
                  synthBackend={t.synth_backend ?? null}
                  synthPreset={t.synth_preset ?? null}
                  vocalModelOrRef={t.vocal_model_or_ref ?? null}
                  f0UpKey={vcParams.f0_up_key}
                  onChange={(patch) => applyTimbrePatch(t.track_id, patch)}
                />

                {/* Extra RVC / Seed-VC Octave & Formant Controls when Vocal VC is active */}
                {isVc && (
                  <div className="mt-2.5 grid grid-cols-1 gap-2 rounded-lg border bg-[var(--bg-surface)]/80 p-2.5 sm:grid-cols-3">
                    <div>
                      <label className="mb-1 flex justify-between text-[10px] text-[var(--text-muted)]">
                        <span>人声跨性别八度补偿</span>
                        <span className="font-mono text-[var(--text-primary)]">
                          {(vcParams.f0_up_key ?? 0) > 0
                            ? `+${vcParams.f0_up_key}`
                            : vcParams.f0_up_key ?? 0}{" "}
                          半音
                        </span>
                      </label>
                      <select
                        value={vcParams.f0_up_key ?? 0}
                        onChange={(e) =>
                          updateTrack(t.track_id, {
                            vc_params: { ...vcParams, f0_up_key: Number(e.target.value) },
                          })
                        }
                        className="w-full rounded border bg-[var(--bg-subtle)] px-2 py-1 text-xs text-[var(--text-primary)]"
                      >
                        <option value={-12}>-12（女声转男声降八度）</option>
                        <option value={0}>0（同音域原高，随全局移调）</option>
                        <option value={12}>+12（男声转女声升八度）</option>
                      </select>
                    </div>

                    <div>
                      <label className="mb-1 flex justify-between text-[10px] text-[var(--text-muted)]">
                        <span>共振峰质感偏移 (Formant)</span>
                        <span className="font-mono text-[var(--text-primary)]">
                          {(vcParams.formant_shift ?? 0).toFixed(1)}
                        </span>
                      </label>
                      <input
                        type="range"
                        min={-1.5}
                        max={1.5}
                        step={0.1}
                        value={vcParams.formant_shift ?? 0}
                        onChange={(e) =>
                          updateTrack(t.track_id, {
                            vc_params: { ...vcParams, formant_shift: Number(e.target.value) },
                          })
                        }
                        className="studio-slider mt-1.5 w-full"
                      />
                    </div>

                    <div>
                      {t.route === "vocal_rvc" ? (
                        <>
                          <label className="mb-1 flex justify-between text-[10px] text-[var(--text-muted)]">
                            <span>特征索引率 (Index Rate)</span>
                            <span className="font-mono text-[var(--text-primary)]">
                              {(vcParams.index_rate ?? 0.75).toFixed(2)}
                            </span>
                          </label>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={vcParams.index_rate ?? 0.75}
                            onChange={(e) =>
                              updateTrack(t.track_id, {
                                vc_params: { ...vcParams, index_rate: Number(e.target.value) },
                              })
                            }
                            className="studio-slider mt-1.5 w-full"
                          />
                        </>
                      ) : (
                        <>
                          <label className="mb-1 flex justify-between text-[10px] text-[var(--text-muted)]">
                            <span>Seed-VC 扩散精细步数</span>
                            <span className="font-mono text-[var(--text-primary)]">
                              {vcParams.diffusion_steps ?? 25} steps
                            </span>
                          </label>
                          <input
                            type="range"
                            min={10}
                            max={45}
                            step={5}
                            value={vcParams.diffusion_steps ?? 25}
                            onChange={(e) =>
                              updateTrack(t.track_id, {
                                vc_params: { ...vcParams, diffusion_steps: Number(e.target.value) },
                              })
                            }
                            className="studio-slider mt-1.5 w-full"
                          />
                        </>
                      )}
                    </div>
                  </div>
                )}

                {/* Spatial Mixing Strip: EQ + Reverb + Reverb Mix + Pan + Gain */}
                <div className="mt-2.5 grid grid-cols-1 gap-2.5 pt-1 sm:grid-cols-12 sm:items-center">
                  <select
                    value={t.eq_preset ?? "flat"}
                    onChange={(e) => updateTrack(t.track_id, { eq_preset: e.target.value })}
                    className="rounded-lg border bg-[var(--bg-surface)] px-2 py-1.5 text-[11px] text-[var(--text-primary)] sm:col-span-3"
                  >
                    {EQ_PRESETS.map((eq) => (
                      <option key={eq.id} value={eq.id}>
                        EQ: {eq.label}
                      </option>
                    ))}
                  </select>

                  <div className="flex items-center gap-1.5 sm:col-span-4">
                    <select
                      value={t.reverb_preset ?? "room"}
                      onChange={(e) =>
                        updateTrack(t.track_id, {
                          reverb_preset: e.target.value as ReverbPreset,
                        })
                      }
                      className="min-w-0 flex-1 rounded-lg border bg-[var(--bg-surface)] px-2 py-1.5 text-[11px] text-[var(--text-primary)]"
                    >
                      {REVERB_PRESETS.map((rv) => (
                        <option key={rv.id} value={rv.id}>
                          {rv.label}
                        </option>
                      ))}
                    </select>
                    {(t.reverb_preset ?? "room") !== "dry" && (
                      <input
                        type="range"
                        min={0}
                        max={0.65}
                        step={0.05}
                        title={`混响湿度 ${Math.round((t.reverb_mix ?? 0.18) * 100)}%`}
                        value={t.reverb_mix ?? 0.18}
                        onChange={(e) =>
                          updateTrack(t.track_id, { reverb_mix: Number(e.target.value) })
                        }
                        className="studio-slider w-16 shrink-0"
                      />
                    )}
                  </div>

                  <div className="flex items-center gap-1.5 sm:col-span-2">
                    <span className="text-[10px] text-[var(--text-muted)]">Pan</span>
                    <input
                      type="range"
                      min={-0.85}
                      max={0.85}
                      step={0.05}
                      value={t.pan ?? 0}
                      onChange={(e) => updateTrack(t.track_id, { pan: Number(e.target.value) })}
                      className="studio-slider w-full"
                    />
                    <span className="w-8 shrink-0 text-right font-mono text-[10px] text-[var(--text-secondary)]">
                      {Math.abs(t.pan ?? 0) < 0.03
                        ? "C"
                        : (t.pan ?? 0) < 0
                          ? `L${Math.round(Math.abs(t.pan ?? 0) * 100)}`
                          : `R${Math.round((t.pan ?? 0) * 100)}`}
                    </span>
                  </div>

                  <div className="flex items-center gap-1.5 sm:col-span-3">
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
        </div>

        {/* Bottom Render & 16s Fast Preview Action Bar */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2.5 border-t pt-4">
          <button
            type="button"
            disabled={previewBusy || (plan.tracks ?? []).length === 0}
            onClick={() => onPreviewPlan(plan)}
            className="btn-secondary inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold disabled:opacity-45"
          >
            {previewBusy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Headphones className="h-3.5 w-3.5 text-[var(--accent)]" />
            )}
            {previewBusy ? "正在渲染试听片段…" : "前 16s 快速混合试听（当前配器与混响）"}
          </button>

          <div className="flex flex-wrap items-center gap-2">
            {editingVersionId && (
              <button
                type="button"
                disabled={updateDraftMutation.isPending}
                onClick={() => updateDraftMutation.mutate(editingVersionId)}
                className="btn-accent inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold disabled:opacity-45"
              >
                {updateDraftMutation.isPending ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <CheckCircle2 className="h-3.5 w-3.5" />
                )}
                确认草案并渲染此版本
              </button>
            )}

            <button
              type="button"
              disabled={createVersionMutation.isPending || (plan.tracks ?? []).length === 0}
              onClick={() => createVersionMutation.mutate(false)}
              className="btn-accent inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold disabled:opacity-45"
            >
              {createVersionMutation.isPending ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Plus className="h-3.5 w-3.5" />
              )}
              渲染并保存为新风格版本
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
