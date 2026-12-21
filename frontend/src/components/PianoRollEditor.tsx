import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, ArrowUp, Piano, Plus, Trash2, Undo2 } from "lucide-react";
import type { NoteEntry, NoteIndex, PatchOperation } from "../api/client";
import { useTheme } from "../context/ThemeContext";

const PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const BLACK_KEYS = new Set([1, 3, 6, 8, 10]);
const midiName = (p: number) => `${PITCH_NAMES[p % 12]}${Math.floor(p / 12) - 1}`;

const KEY_GUTTER_W = 46;
const RULER_H = 22;

interface PianoRollEditorProps {
  noteIndex: NoteIndex;
  operations: PatchOperation[];
  onChangeOperations: (ops: PatchOperation[]) => void;
  readOnly?: boolean;
}

export function PianoRollEditor({
  noteIndex,
  operations,
  onChangeOperations,
  readOnly = false,
}: PianoRollEditorProps) {
  const { theme } = useTheme();
  const tracks = noteIndex.tracks ?? [];
  const [activeTrack, setActiveTrack] = useState<string>(tracks[0]?.track_id ?? "piano");
  const [selectedNoteId, setSelectedNoteId] = useState<string | null>(null);
  const [lyricDraft, setLyricDraft] = useState<string>("");
  const [bpmInput, setBpmInput] = useState<string>(String(Math.round(noteIndex.bpm)));
  const [keyFifths, setKeyFifths] = useState<number>(noteIndex.key_fifths ?? 0);
  const [keyMode, setKeyMode] = useState<"major" | "minor">(noteIndex.key_mode ?? "major");
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const first = tracks[0];
    if (first && !tracks.some((t) => t.track_id === activeTrack)) {
      setActiveTrack(first.track_id);
      setSelectedNoteId(null);
    }
  }, [tracks, activeTrack]);

  // Derive preview notes reflecting staged PatchOperations
  const previewNotes = useMemo(() => {
    const base = (noteIndex.notes ?? []).map((n) => ({ ...n }));
    const byId = new Map<string, NoteEntry>(base.map((n) => [n.note_id, n]));
    let addedSeq = 1;

    for (const op of operations) {
      if (op.op === "delete_note") {
        byId.delete(op.note_id);
      } else if (op.op === "update_note") {
        const cur = byId.get(op.note_id);
        if (cur) {
          if (op.pitch_midi != null) cur.pitch_midi = op.pitch_midi;
          if (op.start_sec != null) cur.start_sec = op.start_sec;
          if (op.duration_sec != null) cur.duration_sec = op.duration_sec;
          if (op.velocity != null) cur.velocity = op.velocity;
          if (op.clear_lyric) {
            cur.lyric = null;
          } else if (op.lyric !== undefined && op.lyric !== null) {
            cur.lyric = op.lyric.trim() || null;
          }
        }
      } else if (op.op === "add_note") {
        const id = `staged_add_${addedSeq++}`;
        byId.set(id, {
          note_id: id,
          track_id: op.track_id,
          measure: 1,
          beat: 0,
          start_sec: op.start_sec,
          duration_sec: op.duration_sec,
          pitch_midi: op.pitch_midi,
          velocity: op.velocity ?? 84,
          is_drum: op.is_drum ?? false,
          lyric: op.lyric ?? null,
        });
      }
    }
    return Array.from(byId.values()).filter((n) => n.track_id === activeTrack);
  }, [noteIndex.notes, operations, activeTrack]);

  const selectedNote = previewNotes.find((n) => n.note_id === selectedNoteId) ?? null;

  useEffect(() => {
    setLyricDraft(selectedNote?.lyric ?? "");
  }, [selectedNote?.note_id, selectedNote?.lyric]);

  const minPitch = 30;
  const maxPitch = 96;
  const totalSec = Math.max(noteIndex.duration_sec, 4.0);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const logicalW = 960;
    const logicalH = 264;
    if (canvas.width !== logicalW * dpr || canvas.height !== logicalH * dpr) {
      canvas.width = logicalW * dpr;
      canvas.height = logicalH * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    const isDark = theme === "dark";
    const bgCanvas = isDark ? "#0b0b0e" : "#fafafa";
    const bgRuler = isDark ? "#121216" : "#f1f1f4";
    const blackKeyRowBg = isDark ? "#08080a" : "#f3f3f6";
    const whiteKeyGutter = isDark ? "#1c1c22" : "#ffffff";
    const blackKeyGutter = isDark ? "#0d0d10" : "#27272a";
    const cLineColor = isDark ? "rgba(255,255,255,0.14)" : "rgba(9,9,11,0.14)";
    const rowLineColor = isDark ? "rgba(255,255,255,0.035)" : "rgba(9,9,11,0.045)";
    const measureLineColor = isDark ? "rgba(255,255,255,0.16)" : "rgba(9,9,11,0.16)";
    const beatLineColor = isDark ? "rgba(255,255,255,0.05)" : "rgba(9,9,11,0.06)";
    const textMuted = isDark ? "#71717a" : "#71717a";
    const noteFill = isDark ? "#e4e4e7" : "#18181b";
    const noteSelectedFill = "#f59e0b";
    const noteSelectedStroke = isDark ? "#fef3c7" : "#78350f";

    const w = logicalW;
    const h = logicalH;
    const gridH = h - RULER_H;
    const gridW = w - KEY_GUTTER_W;

    // Background
    ctx.fillStyle = bgCanvas;
    ctx.fillRect(0, 0, w, h);

    // Top measure ruler
    ctx.fillStyle = bgRuler;
    ctx.fillRect(0, 0, w, RULER_H);

    // Pitch horizontal rows & left piano key gutter
    const span = maxPitch - minPitch;
    const rowH = gridH / span;
    for (let p = minPitch; p < maxPitch; p++) {
      const yTop = RULER_H + gridH - (p - minPitch + 1) * rowH;
      const isBlack = BLACK_KEYS.has(p % 12);
      const isC = p % 12 === 0;

      if (isBlack) {
        ctx.fillStyle = blackKeyRowBg;
        ctx.fillRect(KEY_GUTTER_W, yTop, gridW, rowH);
      }

      // Piano gutter key
      ctx.fillStyle = isBlack ? blackKeyGutter : whiteKeyGutter;
      ctx.fillRect(0, yTop, KEY_GUTTER_W - 1, rowH);

      // Horizontal separator
      ctx.strokeStyle = isC ? cLineColor : rowLineColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(KEY_GUTTER_W, yTop + rowH);
      ctx.lineTo(w, yTop + rowH);
      ctx.stroke();

      if (isC) {
        ctx.fillStyle = textMuted;
        ctx.font = "600 9px ui-monospace, SFMono-Regular, monospace";
        ctx.fillText(midiName(p), 6, yTop + rowH - 1);
      }
    }

    // Gutter border
    ctx.strokeStyle = measureLineColor;
    ctx.beginPath();
    ctx.moveTo(KEY_GUTTER_W, 0);
    ctx.lineTo(KEY_GUTTER_W, h);
    ctx.stroke();

    // Ruler bottom border
    ctx.beginPath();
    ctx.moveTo(0, RULER_H);
    ctx.lineTo(w, RULER_H);
    ctx.stroke();

    // Beat vertical grid + measure labels
    const beatSec = 60 / Math.max(20, noteIndex.bpm);
    for (let b = 0; b * beatSec <= totalSec; b++) {
      const x = KEY_GUTTER_W + ((b * beatSec) / totalSec) * (gridW - 8);
      const isMeasure = b % 4 === 0;
      ctx.strokeStyle = isMeasure ? measureLineColor : beatLineColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, isMeasure ? 0 : RULER_H);
      ctx.lineTo(x, h);
      ctx.stroke();

      if (isMeasure) {
        ctx.fillStyle = textMuted;
        ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
        ctx.fillText(`M${b / 4 + 1}`, x + 4, 14);
      }
    }

    // Notes (rounded pill bars)
    for (const n of previewNotes) {
      const x = KEY_GUTTER_W + (n.start_sec / totalSec) * (gridW - 8);
      const nw = Math.max(8, (n.duration_sec / totalSec) * (gridW - 8));
      const clamped = Math.max(minPitch, Math.min(maxPitch - 1, n.pitch_midi));
      const y = RULER_H + gridH - (clamped - minPitch + 1) * rowH;
      const nh = Math.max(5, rowH + 1);
      const isSelected = n.note_id === selectedNoteId;

      ctx.save();
      const velAlpha = isSelected ? 1 : Math.max(0.55, Math.min(1, (n.velocity ?? 84) / 110));
      ctx.globalAlpha = velAlpha;
      ctx.fillStyle = isSelected ? noteSelectedFill : noteFill;

      const r = Math.min(2.5, nw / 2, nh / 2);
      ctx.beginPath();
      ctx.roundRect(x, y, nw, nh, r);
      ctx.fill();

      if (isSelected) {
        ctx.strokeStyle = noteSelectedStroke;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      if (n.lyric) {
        ctx.globalAlpha = 1;
        ctx.fillStyle = isSelected ? noteSelectedFill : isDark ? "#a1a1aa" : "#3f3f46";
        ctx.font = "600 10px system-ui, -apple-system, sans-serif";
        ctx.fillText(n.lyric, x, Math.max(RULER_H + 10, y - 3));
      }
      ctx.restore();
    }

    ctx.restore();
  }, [previewNotes, selectedNoteId, noteIndex.bpm, totalSec, theme]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const logicalW = 960;
    const logicalH = 264;
    const cx = ((e.clientX - rect.left) / rect.width) * logicalW;
    const cy = ((e.clientY - rect.top) / rect.height) * logicalH;

    if (cx < KEY_GUTTER_W || cy < RULER_H) {
      setSelectedNoteId(null);
      return;
    }

    const gridW = logicalW - KEY_GUTTER_W;
    const gridH = logicalH - RULER_H;
    const span = maxPitch - minPitch;
    const rowH = gridH / span;

    const hit = previewNotes.find((n) => {
      const x = KEY_GUTTER_W + (n.start_sec / totalSec) * (gridW - 8);
      const nw = Math.max(8, (n.duration_sec / totalSec) * (gridW - 8));
      const clamped = Math.max(minPitch, Math.min(maxPitch - 1, n.pitch_midi));
      const y = RULER_H + gridH - (clamped - minPitch + 1) * rowH;
      return cx >= x - 3 && cx <= x + nw + 3 && cy >= y - 4 && cy <= y + Math.max(8, rowH + 4);
    });
    setSelectedNoteId(hit ? hit.note_id : null);
  };

  const pushOp = (op: PatchOperation) => {
    onChangeOperations([...operations, op]);
  };

  const shiftPitch = (delta: number) => {
    if (!selectedNote || selectedNote.note_id.startsWith("staged_")) return;
    const nextPitch = Math.max(0, Math.min(127, selectedNote.pitch_midi + delta));
    pushOp({
      op: "update_note",
      track_id: selectedNote.track_id,
      note_id: selectedNote.note_id,
      pitch_midi: nextPitch,
      clear_lyric: false,
      reason: `人工微调音高 ${delta > 0 ? "+" : ""}${delta} 半音`,
    });
  };

  const adjustDuration = (factor: number) => {
    if (!selectedNote || selectedNote.note_id.startsWith("staged_")) return;
    const nextDur = Math.max(0.0625, Number((selectedNote.duration_sec * factor).toFixed(4)));
    pushOp({
      op: "update_note",
      track_id: selectedNote.track_id,
      note_id: selectedNote.note_id,
      duration_sec: nextDur,
      clear_lyric: false,
      reason: `人工调整时值为 ${nextDur}s`,
    });
  };

  const deleteSelected = () => {
    if (!selectedNote || selectedNote.note_id.startsWith("staged_")) return;
    pushOp({
      op: "delete_note",
      track_id: selectedNote.track_id,
      note_id: selectedNote.note_id,
      reason: "人工剔除鬼音/误检音符",
    });
    setSelectedNoteId(null);
  };

  const applySelectedLyric = (clear = false) => {
    if (!selectedNote || selectedNote.note_id.startsWith("staged_")) return;
    const trimmed = lyricDraft.trim();
    if (clear || !trimmed) {
      pushOp({
        op: "update_note",
        track_id: selectedNote.track_id,
        note_id: selectedNote.note_id,
        clear_lyric: true,
        reason: "人工清空该音符歌词",
      });
      setLyricDraft("");
    } else {
      pushOp({
        op: "update_note",
        track_id: selectedNote.track_id,
        note_id: selectedNote.note_id,
        lyric: trimmed,
        clear_lyric: false,
        reason: `人工修改歌词为「${trimmed}」`,
      });
    }
  };

  const addQuickNote = () => {
    pushOp({
      op: "add_note",
      track_id: activeTrack,
      start_sec: selectedNote
        ? Number((selectedNote.start_sec + selectedNote.duration_sec).toFixed(3))
        : 0.0,
      duration_sec: 0.5,
      pitch_midi: selectedNote ? selectedNote.pitch_midi : 60,
      velocity: 84,
      is_drum: activeTrack === "drums",
      reason: "人工补录漏检音符",
    });
  };

  const applyGlobalTheory = () => {
    const nextBpm = Number(bpmInput);
    const nextOps: PatchOperation[] = [...operations];
    if (
      Number.isFinite(nextBpm) &&
      nextBpm >= 20 &&
      nextBpm <= 300 &&
      Math.abs(nextBpm - noteIndex.bpm) >= 0.5
    ) {
      nextOps.push({ op: "set_tempo", bpm: nextBpm, reason: "人工修正曲速 BPM" });
    }
    if (
      keyFifths !== (noteIndex.key_fifths ?? 0) ||
      keyMode !== (noteIndex.key_mode ?? "major")
    ) {
      nextOps.push({
        op: "set_key_signature",
        fifths: keyFifths,
        mode: keyMode,
        reason: "人工修正调号",
      });
    }
    onChangeOperations(nextOps);
  };

  return (
    <div className="surface-card rounded-2xl p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5">
        {/* Track Selector */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
            <Piano className="h-4 w-4 text-[var(--text-secondary)]" />
            钢琴卷帘{readOnly ? "（只读预览）" : "微调"}
          </span>
          <div className="flex flex-wrap items-center gap-1 rounded-xl border bg-[var(--bg-subtle)] p-1">
            {tracks.map((t) => {
              const active = activeTrack === t.track_id;
              return (
                <button
                  key={t.track_id}
                  type="button"
                  onClick={() => {
                    setActiveTrack(t.track_id);
                    setSelectedNoteId(null);
                  }}
                  className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                    active
                      ? "bg-[var(--solid-bg)] text-[var(--solid-fg)] shadow-xs"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {t.name} <span className="opacity-65">({t.note_count})</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Editing Toolbar */}
        {!readOnly && (
          <div className="flex flex-wrap items-center gap-1.5">
            <div className="inline-flex items-center gap-1 rounded-xl border bg-[var(--bg-subtle)] p-1">
              <button
                type="button"
                disabled={!selectedNote}
                onClick={() => shiftPitch(1)}
                className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-35"
              >
                <ArrowUp className="h-3 w-3" /> 升半音
              </button>
              <button
                type="button"
                disabled={!selectedNote}
                onClick={() => shiftPitch(-1)}
                className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-35"
              >
                <ArrowDown className="h-3 w-3" /> 降半音
              </button>
              <button
                type="button"
                disabled={!selectedNote}
                onClick={() => adjustDuration(1.5)}
                className="rounded-lg px-2 py-1 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-35"
              >
                时值×1.5
              </button>
              <button
                type="button"
                disabled={!selectedNote}
                onClick={deleteSelected}
                className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium text-rose-600 dark:text-rose-400 hover:bg-rose-500/12 disabled:opacity-35"
              >
                <Trash2 className="h-3 w-3" /> 删除
              </button>
            </div>

            <button
              type="button"
              onClick={addQuickNote}
              className="btn-secondary inline-flex items-center gap-1 rounded-xl px-2.5 py-1.5 text-[11px] font-medium"
            >
              <Plus className="h-3 w-3" /> 补录音符
            </button>

            {operations.length > 0 && (
              <button
                type="button"
                onClick={() => onChangeOperations(operations.slice(0, -1))}
                className="inline-flex items-center gap-1 rounded-xl border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-[11px] font-medium text-amber-700 dark:text-amber-300 hover:bg-amber-500/20"
              >
                <Undo2 className="h-3 w-3" /> 撤销 ({operations.length})
              </button>
            )}
          </div>
        )}
      </div>

      <div className="overflow-hidden rounded-xl border">
        <canvas
          ref={canvasRef}
          onClick={handleCanvasClick}
          className="block h-[264px] w-full cursor-crosshair"
        />
      </div>

      {/* Bottom Inspector & Global Theory */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="text-[var(--text-secondary)]">
          {selectedNote ? (
            <span className="inline-flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-amber-700 dark:text-amber-300">
              <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-semibold">
                {midiName(selectedNote.pitch_midi)}
              </span>
              <span>#{selectedNote.note_id}</span>
              <span>·</span>
              <span>起点 {selectedNote.start_sec.toFixed(2)}s</span>
              <span>·</span>
              <span>时值 {selectedNote.duration_sec.toFixed(2)}s</span>
              <span>·</span>
              <span>力度 {selectedNote.velocity}</span>
              {selectedNote.lyric && (
                <>
                  <span>·</span>
                  <span className="font-sans font-medium text-[var(--text-primary)]">
                    歌词「{selectedNote.lyric}」
                  </span>
                </>
              )}
              {!readOnly && !selectedNote.note_id.startsWith("staged_") && (
                <span className="ml-1 inline-flex items-center gap-1 font-sans">
                  <input
                    type="text"
                    value={lyricDraft}
                    onChange={(e) => setLyricDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        applySelectedLyric(false);
                      }
                    }}
                    placeholder="编辑歌词…"
                    className="w-24 rounded-md border bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => applySelectedLyric(false)}
                    className="btn-secondary rounded-md px-2 py-0.5 text-[10px] font-medium"
                  >
                    存词
                  </button>
                  {selectedNote.lyric && (
                    <button
                      type="button"
                      onClick={() => applySelectedLyric(true)}
                      className="rounded-md border px-1.5 py-0.5 text-[10px] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    >
                      清空
                    </button>
                  )}
                </span>
              )}
            </span>
          ) : (
            <span className="text-[11px] text-[var(--text-muted)]">
              {readOnly
                ? "点击音符可查看音高、起止时间与力度参数"
                : "点击音符选中后可微调音高/时值或删除；修改将打包为 ScorePatch 回写 music21"}
            </span>
          )}
        </div>

        {!readOnly && (
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <label className="flex items-center gap-1.5 text-[var(--text-secondary)]">
              BPM
              <input
                type="number"
                value={bpmInput}
                onChange={(e) => setBpmInput(e.target.value)}
                className="w-16 rounded-lg border bg-[var(--bg-subtle)] px-2 py-1 font-mono text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none"
              />
            </label>
            <label className="flex items-center gap-1.5 text-[var(--text-secondary)]">
              调号
              <select
                value={keyFifths}
                onChange={(e) => setKeyFifths(Number(e.target.value))}
                className="rounded-lg border bg-[var(--bg-subtle)] px-2 py-1 text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none"
              >
                {[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5].map((f) => (
                  <option key={f} value={f}>
                    {f > 0 ? `+${f}#` : f < 0 ? `${f}b` : "0 (C/Am)"}
                  </option>
                ))}
              </select>
            </label>
            <select
              value={keyMode}
              onChange={(e) => setKeyMode(e.target.value as "major" | "minor")}
              className="rounded-lg border bg-[var(--bg-subtle)] px-2 py-1 text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none"
            >
              <option value="major">大调</option>
              <option value="minor">小调</option>
            </select>
            <button
              type="button"
              onClick={applyGlobalTheory}
              className="btn-secondary rounded-lg px-2.5 py-1 font-medium"
            >
              记录乐理修正
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
