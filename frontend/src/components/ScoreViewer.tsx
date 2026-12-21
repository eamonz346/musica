import { useEffect, useMemo, useRef, useState } from "react";
import { OpenSheetMusicDisplay } from "opensheetmusicdisplay";
import {
  AlertTriangle,
  Contrast,
  ExternalLink,
  FileMusic,
  Hash,
  Layers,
  Loader2,
  Mic,
  Sparkles,
  Upload,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import {
  artifactUrl,
  type EngravingProfile,
  type LyricsAlignmentSummary,
  type NoteIndex,
  type ScoreRenderArtifacts,
} from "../api/client";
import { useTheme } from "../context/ThemeContext";

const SEMITONE_TO_JIANPU = ["1", "#1", "2", "#2", "3", "4", "#4", "5", "#5", "6", "b7", "7"];
const FIFTHS_KEY: Record<number, string> = {
  [-7]: "Cb",
  [-6]: "Gb",
  [-5]: "Db",
  [-4]: "Ab",
  [-3]: "Eb",
  [-2]: "Bb",
  [-1]: "F",
  0: "C",
  1: "G",
  2: "D",
  3: "A",
  4: "E",
  5: "B",
  6: "F#",
  7: "C#",
};

const LYRICS_MODE_LABELS: Record<string, string> = {
  hybrid_ref: "混合对齐（人声 ASR + 软参考歌词）",
  asr_only: "人声自动识别 (ASR)",
  lrc_fallback: "LRC 参考对齐（未启用 ASR）",
  none: "无歌词",
};

type ScoreViewMode = "leadsheet" | "jianpu" | "full" | "osmd";

interface ScoreViewerProps {
  jobId: string;
  musicxmlUrl: string;
  noteIndex: NoteIndex;
  flaggedMeasures: number[];
  lyricsSummary?: LyricsAlignmentSummary | null;
  scoreRenders?: ScoreRenderArtifacts | null;
  renderVersion?: number;
  cacheKey?: string;
  engravingBusy?: boolean;
  musescoreBusy?: boolean;
  musescoreNotice?: string | null;
  onSwitchProfile?: (profile: EngravingProfile) => void;
  onOpenMuseScore?: () => void;
  onImportScore?: (file: File) => void;
}

export function ScoreViewer({
  jobId,
  musicxmlUrl,
  noteIndex,
  flaggedMeasures,
  lyricsSummary,
  scoreRenders,
  renderVersion = 0,
  cacheKey = "",
  engravingBusy = false,
  musescoreBusy = false,
  musescoreNotice = null,
  onSwitchProfile,
  onOpenMuseScore,
  onImportScore,
}: ScoreViewerProps) {
  const { theme } = useTheme();
  const osmdHostRef = useRef<HTMLDivElement | null>(null);
  const osmdInstanceRef = useRef<OpenSheetMusicDisplay | null>(null);

  const hasLeadsheetSvg = (scoreRenders?.leadsheet_svgs?.length ?? 0) > 0;
  const hasFullSvg = (scoreRenders?.full_staff_svgs?.length ?? 0) > 0;
  const hasJianpuSvg = (scoreRenders?.jianpu_svgs?.length ?? 0) > 0;

  const [mode, setMode] = useState<ScoreViewMode>(hasLeadsheetSvg ? "leadsheet" : "osmd");
  const [zoom, setZoom] = useState(1.0);
  const [invertStaffInDark, setInvertStaffInDark] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Switch automatically to LilyPond Lead Sheet when SVGs become available
  useEffect(() => {
    if (hasLeadsheetSvg && mode === "osmd") {
      setMode("leadsheet");
    }
  }, [hasLeadsheetSvg]);

  // OSMD fallback/compatibility renderer
  useEffect(() => {
    if (mode !== "osmd" || !osmdHostRef.current) return;
    let cancelled = false;
    const host = osmdHostRef.current;
    host.innerHTML = "";
    setLoading(true);
    setError(null);

    const osmd = new OpenSheetMusicDisplay(host, {
      autoResize: true,
      drawTitle: false,
      drawCredits: false,
      drawLyrics: true,
      drawingParameters: "compacttight",
    });
    osmdInstanceRef.current = osmd;

    const bust = cacheKey || (renderVersion ? String(renderVersion) : "");
    const url = bust ? `${musicxmlUrl}?v=${encodeURIComponent(bust)}` : musicxmlUrl;
    fetch(url)
      .then((r) => {
        if (!r.ok) throw new Error(`加载 MusicXML 失败 (${r.status})`);
        return r.text();
      })
      .then((xml) => {
        if (cancelled) return;
        return osmd.load(xml);
      })
      .then(() => {
        if (cancelled) return;
        osmd.zoom = Math.min(1.4, Math.max(0.6, zoom));
        osmd.render();
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "曲谱渲染异常");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
      osmdInstanceRef.current = null;
      host.innerHTML = "";
    };
  }, [musicxmlUrl, mode, renderVersion]);

  const applyZoom = (nextZoom: number) => {
    const clamped = Math.max(0.6, Math.min(1.6, Number(nextZoom.toFixed(2))));
    setZoom(clamped);
    const osmd = osmdInstanceRef.current;
    if (mode === "osmd" && osmd && osmd.IsReadyToRender()) {
      osmd.zoom = clamped;
      osmd.render();
    }
  };

  // Fallback lightweight card Jianpu preview when LilyPond SVG is unavailable
  const jianpuMeasures = useMemo(() => {
    const tracks = noteIndex.tracks ?? [];
    const notes = noteIndex.notes ?? [];
    const melodicTrack =
      tracks.find((t) => !t.is_drum && (t.track_id === "vocals" || t.track_id === "piano")) ??
      tracks.find((t) => !t.is_drum);
    if (!melodicTrack) return [];

    const tonicPc = (((noteIndex.key_fifths ?? 0) * 7) % 12 + 12) % 12;
    const byMeasure = new Map<number, { sym: string; lyric: string | null }[]>();
    const filtered = notes
      .filter((n) => n.track_id === melodicTrack.track_id)
      .sort(
        (a, b) =>
          a.start_sec - b.start_sec ||
          Number(Boolean(b.lyric)) - Number(Boolean(a.lyric)) ||
          b.pitch_midi - a.pitch_midi,
      );

    const seenOnset = new Set<string>();
    for (const n of filtered) {
      const k = `${n.measure}:${n.beat}`;
      if (seenOnset.has(k)) continue;
      seenOnset.add(k);
      const rel = n.pitch_midi - (60 + tonicPc);
      const deg = SEMITONE_TO_JIANPU[((rel % 12) + 12) % 12] ?? "1";
      const oct = Math.floor(rel / 12);
      const sym =
        oct > 0
          ? `${deg}${"̇".repeat(Math.min(2, oct))}`
          : oct < 0
            ? `${deg}${"̣".repeat(Math.min(2, -oct))}`
            : deg;
      const arr = byMeasure.get(n.measure) ?? [];
      arr.push({ sym, lyric: n.lyric ?? null });
      byMeasure.set(n.measure, arr);
    }
    return Array.from(byMeasure.entries()).sort((a, b) => a[0] - b[0]);
  }, [noteIndex]);

  const flaggedSet = new Set(flaggedMeasures);
  const useInvertedCanvas = theme === "dark" && invertStaffInDark;
  const activeProfile: EngravingProfile =
    (noteIndex.engraving_profile as EngravingProfile | undefined) ??
    scoreRenders?.engraving_profile ??
    "clean";

  const activeSvgList: string[] =
    mode === "leadsheet"
      ? (scoreRenders?.leadsheet_svgs ?? [])
      : mode === "full"
        ? (scoreRenders?.full_staff_svgs ?? [])
        : mode === "jianpu"
          ? (scoreRenders?.jianpu_svgs ?? [])
          : [];

  return (
    <div className="surface-card rounded-2xl p-4">
      {/* Row 1: Mode Switcher + Engraving Profile + MuseScore Round-Trip */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5">
        <div className="inline-flex flex-wrap rounded-xl border bg-[var(--bg-subtle)] p-1">
          <button
            type="button"
            onClick={() => setMode("leadsheet")}
            disabled={!hasLeadsheetSvg}
            title={hasLeadsheetSvg ? "LilyPond 出版级主旋律 + 歌词 + 和弦谱" : "暂无 LilyPond 渲染"}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition disabled:opacity-40 ${
              mode === "leadsheet"
                ? "bg-[var(--solid-bg)] text-[var(--solid-fg)] shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            主旋律带词谱
          </button>
          <button
            type="button"
            onClick={() => setMode("jianpu")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              mode === "jianpu"
                ? "bg-[var(--solid-bg)] text-[var(--solid-fg)] shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Hash className="h-3.5 w-3.5" />
            {hasJianpuSvg ? "出版级简谱" : "实时简谱"}
          </button>
          <button
            type="button"
            onClick={() => setMode("full")}
            disabled={!hasFullSvg}
            title={hasFullSvg ? "LilyPond 多轨总谱（人声+伴奏+贝斯+标准鼓谱）" : "暂无总谱渲染"}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition disabled:opacity-40 ${
              mode === "full"
                ? "bg-[var(--solid-bg)] text-[var(--solid-fg)] shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            完整总谱
          </button>
          <button
            type="button"
            onClick={() => setMode("osmd")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
              mode === "osmd"
                ? "bg-[var(--solid-bg)] text-[var(--solid-fg)] shadow-xs"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <FileMusic className="h-3.5 w-3.5" />
            OSMD
          </button>
        </div>

        {/* Profile Toggle + MuseScore Round-Trip */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {onSwitchProfile && (
            <div className="inline-flex items-center rounded-lg border bg-[var(--bg-subtle)] p-0.5 text-[11px]">
              <button
                type="button"
                disabled={engravingBusy}
                onClick={() => onSwitchProfile("clean")}
                className={`rounded-md px-2 py-1 font-medium transition ${
                  activeProfile === "clean"
                    ? "bg-[var(--solid-bg)] text-[var(--solid-fg)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                简洁谱
              </button>
              <button
                type="button"
                disabled={engravingBusy}
                onClick={() => onSwitchProfile("detailed")}
                className={`rounded-md px-2 py-1 font-medium transition ${
                  activeProfile === "detailed"
                    ? "bg-[var(--solid-bg)] text-[var(--solid-fg)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                精细谱
              </button>
            </div>
          )}

          {onOpenMuseScore && (
            <button
              type="button"
              disabled={musescoreBusy}
              onClick={onOpenMuseScore}
              title="生成干净 .mscz 并调用本机 MuseScore 精修排版"
              className="btn-secondary inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px] font-medium disabled:opacity-45"
            >
              {musescoreBusy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <ExternalLink className="h-3.5 w-3.5" />
              )}
              MuseScore 精修
            </button>
          )}

          {onImportScore && (
            <label className="btn-secondary inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px] font-medium">
              <Upload className="h-3.5 w-3.5" />
              上传精修谱覆盖
              <input
                type="file"
                accept=".mscz,.musicxml,.xml,.mxl"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onImportScore(f);
                  e.target.value = "";
                }}
              />
            </label>
          )}
        </div>
      </div>

      {/* Row 2: Theory Metadata + Zoom Controls */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center gap-2 rounded-lg border bg-[var(--bg-subtle)] px-2.5 py-1 font-mono text-[11px] text-[var(--text-secondary)]">
            <span className="font-semibold text-[var(--text-primary)]">
              1={FIFTHS_KEY[noteIndex.key_fifths ?? 0] ?? "C"}
            </span>
            <span className="opacity-40">|</span>
            <span>{noteIndex.key_mode}</span>
            <span className="opacity-40">|</span>
            <span>{noteIndex.time_signature}</span>
            <span className="opacity-40">|</span>
            <span>{Math.round(noteIndex.bpm)} BPM</span>
            {(noteIndex.chords?.length ?? 0) > 0 && (
              <>
                <span className="opacity-40">|</span>
                <span>{noteIndex.chords?.length} 和弦标记</span>
              </>
            )}
          </div>

          {engravingBusy && (
            <span className="inline-flex items-center gap-1 text-[11px] text-[var(--text-secondary)]">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              正在用 LilyPond 重新排版…
            </span>
          )}

          {flaggedMeasures.length > 0 && (
            <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/12 px-2.5 py-1 text-[11px] font-medium text-amber-700 dark:text-amber-300 ring-1 ring-amber-500/30">
              <AlertTriangle className="h-3 w-3" />
              AI 标记小节：{flaggedMeasures.join(", ")}
            </span>
          )}
        </div>

        <div className="inline-flex items-center gap-1 rounded-lg border bg-[var(--bg-subtle)] p-0.5">
          <button
            type="button"
            onClick={() => applyZoom(zoom - 0.1)}
            className="rounded-md p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            title="缩小曲谱"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="w-10 text-center font-mono text-[11px] text-[var(--text-secondary)]">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => applyZoom(zoom + 0.1)}
            className="rounded-md p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            title="放大曲谱"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          {theme === "dark" && (
            <button
              type="button"
              onClick={() => setInvertStaffInDark((v) => !v)}
              className={`ml-0.5 inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition ${
                invertStaffInDark
                  ? "bg-[var(--solid-bg)] text-[var(--solid-fg)]"
                  : "text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
              }`}
              title="切换夜间护眼反色谱面"
            >
              <Contrast className="h-3 w-3" />
              {invertStaffInDark ? "夜间谱面" : "纸张白"}
            </button>
          )}
        </div>
      </div>

      {musescoreNotice && (
        <div className="mb-3 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-[11px] text-emerald-700 dark:text-emerald-300">
          {musescoreNotice}
        </div>
      )}

      {/* Lyrics Status Summary Bar */}
      {lyricsSummary && lyricsSummary.enabled && lyricsSummary.mode !== "none" && (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border bg-[var(--bg-subtle)]/70 px-3 py-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-2 text-[var(--text-secondary)]">
            <span className="inline-flex items-center gap-1 font-semibold text-[var(--text-primary)]">
              <Mic className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
              {LYRICS_MODE_LABELS[lyricsSummary.mode] ?? lyricsSummary.mode}
            </span>
            {lyricsSummary.language && (
              <span className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[10px] uppercase border">
                {lyricsSummary.language}
              </span>
            )}
            <span>已对齐 {lyricsSummary.aligned_note_count ?? 0} 个音符</span>
            {lyricsSummary.reference_provided && lyricsSummary.mode === "hybrid_ref" && (
              <span className="font-mono text-[10px] text-[var(--text-muted)]">
                参考匹配 {Math.round((lyricsSummary.reference_match_ratio ?? 0) * 100)}%
              </span>
            )}
          </div>
          {lyricsSummary.preview_text && (
            <div className="max-w-md truncate text-[11px] text-[var(--text-muted)]">
              “{lyricsSummary.preview_text}”
            </div>
          )}
        </div>
      )}

      {/* Main Sheet Canvas */}
      {mode === "osmd" ? (
        <div
          className={`min-h-[260px] max-h-[560px] overflow-auto rounded-xl border p-4 transition-colors ${
            useInvertedCanvas
              ? "osmd-inverted bg-[#141418] text-zinc-100"
              : "bg-white text-zinc-900"
          }`}
        >
          {loading && (
            <div className="flex items-center justify-center gap-2 py-16 text-xs text-zinc-500">
              <Loader2 className="h-4 w-4 animate-spin" />
              正在排版渲染 MusicXML 五线谱…
            </div>
          )}
          {error && <div className="py-10 text-center text-xs text-rose-600">{error}</div>}
          <div ref={osmdHostRef} />
        </div>
      ) : activeSvgList.length > 0 ? (
        <div className="max-h-[680px] space-y-4 overflow-auto rounded-xl border bg-[var(--bg-subtle)]/60 p-4">
          {activeSvgList.map((rel, idx) => {
            const bust = cacheKey || (renderVersion ? String(renderVersion) : "");
            const src = `${artifactUrl(jobId, rel)}${bust ? `?v=${encodeURIComponent(bust)}` : ""}`;
            return (
              <div
                key={`${rel}-${bust}`}
                className="mx-auto flex flex-col items-center"
                style={{ width: `${Math.round(zoom * 100)}%`, maxWidth: "100%" }}
              >
                <div className="mb-1 flex w-full items-center justify-between px-1 text-[10px] font-mono text-[var(--text-muted)]">
                  <span>
                    {mode === "leadsheet"
                      ? "LilyPond 主旋律带词谱"
                      : mode === "full"
                        ? "LilyPond 完整总谱"
                        : "LilyPond 出版级简谱"}
                  </span>
                  <span>
                    第 {idx + 1} / {activeSvgList.length} 页
                  </span>
                </div>
                <div
                  className={`w-full overflow-hidden rounded-xl border shadow-sm transition-colors ${
                    useInvertedCanvas ? "osmd-inverted bg-[#141418]" : "bg-white"
                  }`}
                >
                  <img
                    src={src}
                    alt={`Score page ${idx + 1}`}
                    className="block h-auto w-full select-none"
                    loading={idx === 0 ? "eager" : "lazy"}
                  />
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="min-h-[240px] rounded-xl border bg-[var(--bg-subtle)]/50 p-4">
          <div className="mb-3 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
            <span>主旋律实时简谱 · 第 {noteIndex.round} 轮量化草稿</span>
            {flaggedMeasures.length > 0 && (
              <span className="text-amber-600 dark:text-amber-400">橙色边框为 AI 标记可疑小节</span>
            )}
          </div>
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-5">
            {jianpuMeasures.map(([measure, symbols]) => {
              const isFlagged = flaggedSet.has(measure);
              return (
                <div
                  key={measure}
                  className={`rounded-xl border p-3 transition ${
                    isFlagged
                      ? "border-amber-500/70 bg-amber-500/10"
                      : "bg-[var(--bg-surface)]"
                  }`}
                >
                  <div className="mb-1.5 flex items-center justify-between text-[10px] font-mono text-[var(--text-muted)]">
                    <span>M{measure}</span>
                    {isFlagged && (
                      <span className="font-sans font-medium text-amber-600 dark:text-amber-400">
                        可疑
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap gap-2.5 text-[var(--text-primary)]">
                    {symbols.map((item, i) => (
                      <div key={i} className="flex flex-col items-center leading-tight">
                        <span className="font-mono text-lg font-medium tracking-wider">
                          {item.sym}
                        </span>
                        {item.lyric && (
                          <span className="mt-0.5 max-w-[3.5rem] truncate text-[11px] font-normal text-[var(--text-secondary)]">
                            {item.lyric}
                          </span>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
            {jianpuMeasures.length === 0 && (
              <div className="col-span-full py-10 text-center text-xs text-[var(--text-muted)]">
                当前草稿无可预览的旋律音符
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
