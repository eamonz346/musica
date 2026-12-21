import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import * as Tone from "tone";
import { Midi } from "@tonejs/midi";
import { Loader2, Music, Pause, Play, Square, Volume2 } from "lucide-react";
import { useTheme } from "../context/ThemeContext";

export interface AudioSourceOption {
  id: string;
  label: string;
  url: string;
}

interface WaveformPlayerProps {
  sources: AudioSourceOption[];
  midiUrl?: string;
}

export function WaveformPlayer({ sources, midiUrl }: WaveformPlayerProps) {
  const { theme } = useTheme();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const synthRef = useRef<Tone.PolySynth | null>(null);

  const [activeId, setActiveId] = useState<string>(sources[0]?.id ?? "");
  const [isPlaying, setIsPlaying] = useState(false);
  const [isReady, setIsReady] = useState(false);
  const [midiPlaying, setMidiPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  const activeSource = sources.find((s) => s.id === activeId) ?? sources[0];

  // Keep activeId valid when sources change (e.g. switching jobs or remake finishes)
  useEffect(() => {
    const first = sources[0];
    if (first && !sources.some((s) => s.id === activeId)) {
      setActiveId(first.id);
    }
  }, [sources, activeId]);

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
      setDuration(ws.getDuration());
      setIsReady(true);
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

  useEffect(() => {
    return () => {
      Tone.getTransport().stop();
      Tone.getTransport().cancel();
      synthRef.current?.dispose();
    };
  }, []);

  const togglePlay = () => {
    wsRef.current?.playPause();
  };

  const stopAll = () => {
    wsRef.current?.stop();
    Tone.getTransport().stop();
    Tone.getTransport().cancel();
    setMidiPlaying(false);
  };

  const toggleMidiAudition = async () => {
    if (!midiUrl) return;
    if (midiPlaying) {
      Tone.getTransport().stop();
      Tone.getTransport().cancel();
      setMidiPlaying(false);
      return;
    }
    await Tone.start();
    const res = await fetch(midiUrl);
    const buf = await res.arrayBuffer();
    const midi = new Midi(buf);

    Tone.getTransport().stop();
    Tone.getTransport().cancel();
    synthRef.current?.dispose();
    const synth = new Tone.PolySynth(Tone.Synth).toDestination();
    synth.volume.value = -8;
    synthRef.current = synth;

    let maxEnd = 0;
    for (const track of midi.tracks) {
      for (const note of track.notes) {
        maxEnd = Math.max(maxEnd, note.time + note.duration);
        Tone.getTransport().schedule((time) => {
          synth.triggerAttackRelease(
            note.name,
            Math.max(0.05, note.duration),
            time,
            note.velocity,
          );
        }, note.time);
      }
    }
    Tone.getTransport().schedule(() => {
      setMidiPlaying(false);
    }, maxEnd + 0.2);

    Tone.getTransport().start();
    setMidiPlaying(true);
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
          <div className="flex flex-wrap items-center gap-1 rounded-xl bg-[var(--bg-subtle)] p-1 border">
            {sources.map((src) => {
              const active = activeSource?.id === src.id;
              return (
                <button
                  key={src.id}
                  type="button"
                  onClick={() => setActiveId(src.id)}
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
          {midiUrl && (
            <button
              type="button"
              onClick={() => void toggleMidiAudition()}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                midiPlaying
                  ? "border-emerald-500/40 bg-emerald-500 text-white shadow-xs"
                  : "border-[var(--border-subtle)] bg-[var(--bg-subtle)] text-[var(--text-primary)] hover:border-[var(--border-strong)]"
              }`}
            >
              <Music className={`h-3.5 w-3.5 ${midiPlaying ? "animate-pulse" : ""}`} />
              {midiPlaying ? "停止 MIDI" : "试听 MIDI"}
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
              title="停止全部播放"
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
