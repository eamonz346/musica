import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import { Loader2, Music, Pause, Play, Square, Volume2 } from "lucide-react";
import { useTheme } from "../context/ThemeContext";

export interface AudioSourceOption {
  id: string;
  label: string;
  url: string;
}

interface WaveformPlayerProps {
  sources: AudioSourceOption[];
  preferredSourceId?: string | null;
  autoPlayNonce?: number;
  canPreviewMidi?: boolean;
  midiPreviewBusy?: boolean;
  midiPreviewError?: string | null;
  onRequestMidiPreview?: () => void;
}

export function WaveformPlayer({
  sources,
  preferredSourceId,
  autoPlayNonce = 0,
  canPreviewMidi = false,
  midiPreviewBusy = false,
  midiPreviewError = null,
  onRequestMidiPreview,
}: WaveformPlayerProps) {
  const { theme } = useTheme();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const resumeStateRef = useRef<{ time: number; shouldPlay: boolean }>({
    time: 0,
    shouldPlay: false,
  });

  const [activeId, setActiveId] = useState<string>(sources[0]?.id ?? "");
  const [isPlaying, setIsPlaying] = useState(false);
  const [isReady, setIsReady] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  const activeSource = sources.find((s) => s.id === activeId) ?? sources[0];

  // Keep activeId valid when sources change
  useEffect(() => {
    const first = sources[0];
    if (first && !sources.some((s) => s.id === activeId)) {
      setActiveId(first.id);
    }
  }, [sources, activeId]);

  // Switch to newly rendered preview source & auto-play when triggered
  useEffect(() => {
    if (!preferredSourceId || autoPlayNonce === 0) return;
    if (sources.some((s) => s.id === preferredSourceId)) {
      resumeStateRef.current = { time: 0, shouldPlay: true };
      setActiveId(preferredSourceId);
    }
  }, [preferredSourceId, autoPlayNonce, sources]);

  useEffect(() => {
    if (!containerRef.current || !activeSource) return;

    setIsReady(false);
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(0);

    const isDark = theme === "dark";
    const ws = WaveSurfer.create({
      container: containerRef.current,
      waveColor: isDark ? "#3f3f46" : "#d4d4d8",
      progressColor: isDark ? "#fafafa" : "#18181b",
      cursorColor: isDark ? "#f59e0b" : "#d97706",
      cursorWidth: 2,
      height: 72,
      barWidth: 2,
      barGap: 2,
      barRadius: 2,
      normalize: true,
    });
    wsRef.current = ws;
    ws.load(activeSource.url).catch(() => {
      // Ignore expected AbortError when switching audio source or unmounting
    });

    ws.on("ready", () => {
      const dur = ws.getDuration();
      setDuration(dur);
      setIsReady(true);
      const pending = resumeStateRef.current;
      resumeStateRef.current = { time: 0, shouldPlay: false };
      if (pending.time > 0 && dur > 0 && pending.time < dur - 0.3) {
        ws.setTime(pending.time);
        setCurrentTime(pending.time);
      }
      if (pending.shouldPlay) {
        void ws.play().catch(() => {
          // Autoplay may be blocked by browser policy; user can press Play
        });
      }
    });
    ws.on("timeupdate", (t) => setCurrentTime(t));
    ws.on("play", () => setIsPlaying(true));
    ws.on("pause", () => setIsPlaying(false));
    ws.on("finish", () => setIsPlaying(false));

    return () => {
      ws.destroy();
      wsRef.current = null;
    };
  }, [activeSource?.url]);

  // Dynamically update WaveSurfer palette on theme switch without reloading audio
  useEffect(() => {
    const ws = wsRef.current;
    if (!ws) return;
    const isDark = theme === "dark";
    ws.setOptions({
      waveColor: isDark ? "#3f3f46" : "#d4d4d8",
      progressColor: isDark ? "#fafafa" : "#18181b",
      cursorColor: isDark ? "#f59e0b" : "#d97706",
    });
  }, [theme]);

  const handleSelectSource = (id: string) => {
    if (id === activeSource?.id) return;
    const ws = wsRef.current;
    // Preserve current position & play state for seamless A/B timbre comparison
    resumeStateRef.current = {
      time: ws ? ws.getCurrentTime() : 0,
      shouldPlay: Boolean(ws?.isPlaying()),
    };
    setActiveId(id);
  };

  const togglePlay = () => {
    wsRef.current?.playPause();
  };

  const stopAll = () => {
    wsRef.current?.stop();
  };

  const fmt = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
  };

  return (
    <div className="surface-card rounded-2xl p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5">
        {/* Source A/B Switcher */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
            <Volume2 className="h-4 w-4 text-[var(--text-secondary)]" />
            多轨 A/B 审听
          </span>
          <div className="flex flex-wrap items-center gap-1 rounded-xl border bg-[var(--bg-subtle)] p-1">
            {sources.map((src) => {
              const active = activeSource?.id === src.id;
              return (
                <button
                  key={src.id}
                  type="button"
                  onClick={() => handleSelectSource(src.id)}
                  className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                    active
                      ? "bg-[var(--solid-bg)] text-[var(--solid-fg)] shadow-xs"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {src.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Transport Controls */}
        <div className="flex flex-wrap items-center gap-2">
          {canPreviewMidi && onRequestMidiPreview && (
            <button
              type="button"
              disabled={midiPreviewBusy}
              onClick={onRequestMidiPreview}
              title="严格按每条轨当前路由实时混合试听（原轨保留 + 高精度 SFZ + DiffSinger AI 歌声），所听即阶段 7 成品"
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition disabled:opacity-50 ${
                activeSource?.id === "midi_preview"
                  ? "border-emerald-500/40 bg-emerald-500 text-white shadow-xs"
                  : "border-[var(--border-subtle)] bg-[var(--bg-subtle)] text-[var(--text-primary)] hover:border-[var(--border-strong)]"
              }`}
            >
              {midiPreviewBusy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Music className="h-3.5 w-3.5" />
              )}
              {midiPreviewBusy ? "混合试听渲染中…" : "混合试听（当前音色）"}
            </button>
          )}

          <div className="inline-flex items-center gap-1">
            <button
              type="button"
              onClick={togglePlay}
              disabled={!isReady}
              className="btn-primary inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-semibold disabled:opacity-45"
            >
              {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {isPlaying ? "暂停" : "播放"}
            </button>
            <button
              type="button"
              onClick={stopAll}
              className="btn-secondary rounded-xl p-1.5"
              title="停止播放"
            >
              <Square className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="rounded-lg border bg-[var(--bg-subtle)] px-2.5 py-1 font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
            <span className="font-semibold text-[var(--text-primary)]">{fmt(currentTime)}</span>
            <span className="mx-1 opacity-50">/</span>
            <span>{fmt(duration)}</span>
          </div>
        </div>
      </div>

      {midiPreviewError && (
        <div className="mb-2.5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-[11px] text-rose-700 dark:text-rose-300">
          混合试听渲染失败：{midiPreviewError}
        </div>
      )}

      <div className="relative overflow-hidden rounded-xl border bg-[var(--bg-subtle)]/70 px-3 py-2">
        {!isReady && (
          <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center gap-2 text-xs text-[var(--text-muted)]">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            正在解码波形…
          </div>
        )}
        <div ref={containerRef} className="w-full" />
      </div>
    </div>
  );
}
