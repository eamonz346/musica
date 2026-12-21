import { useEffect, useMemo, useState } from "react";
import { Check, Loader2, Mic, Pencil, RotateCcw } from "lucide-react";
import type { ChordEntry, NoteEntry, NoteIndex, PatchOperation } from "../api/client";

interface LyricsPhraseEditorProps {
  noteIndex: NoteIndex;
  busy?: boolean;
  onApplyBatchLyrics: (ops: PatchOperation[], summary: string) => void;
}

interface PhraseGroup {
  id: string;
  startMeasure: number;
  endMeasure: number;
  notes: NoteEntry[];
  chords: string[];
  originalText: string;
}

const CJK_RE = /[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]/;
const TOKEN_RE =
  /[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*/g;

function tokenizeInput(text: string): string[] {
  return text.match(TOKEN_RE) ?? [];
}

function joinTokens(tokens: string[]): string {
  let out = "";
  let prevCjk = false;
  for (const t of tokens) {
    const curCjk = CJK_RE.test(t);
    if (out && !(prevCjk && curCjk)) out += " ";
    out += t;
    prevCjk = curCjk;
  }
  return out;
}

export function LyricsPhraseEditor({
  noteIndex,
  busy = false,
  onApplyBatchLyrics,
}: LyricsPhraseEditorProps) {
  const phrases = useMemo<PhraseGroup[]>(() => {
    const notes = (noteIndex.notes ?? [])
      .filter((n) => n.track_id === "vocals" && Boolean(n.lyric))
      .sort((a, b) => a.start_sec - b.start_sec);
    if (notes.length === 0) return [];

    const chordsByBar = new Map<number, string>();
    for (const ch of (noteIndex.chords ?? []) as ChordEntry[]) {
      if (!chordsByBar.has(ch.measure)) chordsByBar.set(ch.measure, ch.symbol);
    }

    const groups: PhraseGroup[] = [];
    let cur: NoteEntry[] = [notes[0]!];
    for (let i = 1; i < notes.length; i++) {
      const prev = notes[i - 1]!;
      const curNote = notes[i]!;
      const gap = curNote.start_sec - (prev.start_sec + prev.duration_sec);
      if (gap > 1.0 || cur.length >= 16) {
        groups.push(makeGroup(groups.length, cur, chordsByBar));
        cur = [curNote];
      } else {
        cur.push(curNote);
      }
    }
    if (cur.length > 0) groups.push(makeGroup(groups.length, cur, chordsByBar));
    return groups;
  }, [noteIndex]);

  const [drafts, setDrafts] = useState<Record<string, string>>({});

  useEffect(() => {
    const next: Record<string, string> = {};
    for (const p of phrases) next[p.id] = p.originalText;
    setDrafts(next);
  }, [phrases]);

  const dirtyPhrases = useMemo(
    () => phrases.filter((p) => (drafts[p.id] ?? p.originalText) !== p.originalText),
    [phrases, drafts],
  );

  if (phrases.length === 0) return null;

  const handleApply = () => {
    const ops: PatchOperation[] = [];
    for (const phrase of dirtyPhrases) {
      const editedText = drafts[phrase.id] ?? phrase.originalText;
      const newTokens = tokenizeInput(editedText);
      phrase.notes.forEach((note, idx) => {
        const nextTok = newTokens[idx];
        const prevTok = note.lyric ?? "";
        if (nextTok === undefined) {
          if (prevTok) {
            ops.push({
              op: "update_note",
              track_id: note.track_id,
              note_id: note.note_id,
              clear_lyric: true,
              reason: "逐句歌词面板清空多余字",
            });
          }
        } else if (nextTok !== prevTok) {
          ops.push({
            op: "update_note",
            track_id: note.track_id,
            note_id: note.note_id,
            lyric: nextTok,
            clear_lyric: false,
            reason: `逐句歌词面板修改「${prevTok}」→「${nextTok}」`,
          });
        }
      });
    }
    if (ops.length > 0) {
      onApplyBatchLyrics(ops, `逐句歌词批量修正 ${ops.length} 处并重新排版`);
    }
  };

  const resetDrafts = () => {
    const next: Record<string, string> = {};
    for (const p of phrases) next[p.id] = p.originalText;
    setDrafts(next);
  };

  return (
    <section className="surface-card rounded-2xl p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
            <Mic className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
            逐句歌词快速改字（共 {phrases.length} 句）
          </h3>
          <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">
            像改文档一样直接修正同音字或错字，点击右侧按钮即刻回写并重排 LilyPond 五线谱与简谱。
          </p>
        </div>

        <div className="flex items-center gap-2">
          {dirtyPhrases.length > 0 && (
            <button
              type="button"
              disabled={busy}
              onClick={resetDrafts}
              className="btn-secondary inline-flex items-center gap-1 rounded-xl px-2.5 py-1.5 text-[11px] font-medium"
            >
              <RotateCcw className="h-3 w-3" /> 还原
            </button>
          )}
          <button
            type="button"
            disabled={busy || dirtyPhrases.length === 0}
            onClick={handleApply}
            className="btn-primary inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-semibold disabled:opacity-40"
          >
            {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
            {busy
              ? "正在重排曲谱…"
              : dirtyPhrases.length > 0
                ? `应用 ${dirtyPhrases.length} 句修改并重排`
                : "暂无改字"}
          </button>
        </div>
      </div>

      <div className="grid max-h-[260px] grid-cols-1 gap-2 overflow-y-auto pr-1 md:grid-cols-2">
        {phrases.map((p) => {
          const val = drafts[p.id] ?? p.originalText;
          const isDirty = val !== p.originalText;
          const tokCount = tokenizeInput(val).length;
          return (
            <div
              key={p.id}
              className={`rounded-xl border px-3 py-2 transition ${
                isDirty
                  ? "border-amber-500/60 bg-amber-500/[0.06]"
                  : "bg-[var(--bg-subtle)]/50"
              }`}
            >
              <div className="mb-1 flex items-center justify-between gap-2 text-[10px]">
                <div className="flex items-center gap-1.5 font-mono text-[var(--text-muted)]">
                  <span>
                    M{p.startMeasure}
                    {p.endMeasure > p.startMeasure ? `–M${p.endMeasure}` : ""}
                  </span>
                  {p.chords.length > 0 && (
                    <span className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--text-secondary)] border">
                      {p.chords.join(" · ")}
                    </span>
                  )}
                </div>
                <span
                  className={`font-mono ${
                    tokCount !== p.notes.length
                      ? "text-amber-600 dark:text-amber-400"
                      : "text-[var(--text-muted)]"
                  }`}
                >
                  {tokCount}/{p.notes.length} 字
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <Pencil className="h-3 w-3 shrink-0 text-[var(--text-muted)]" />
                <input
                  type="text"
                  value={val}
                  onChange={(e) => setDrafts((prev) => ({ ...prev, [p.id]: e.target.value }))}
                  className="w-full rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1 text-xs text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none"
                />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function makeGroup(
  idx: number,
  notes: NoteEntry[],
  chordsByBar: Map<number, string>,
): PhraseGroup {
  const startMeasure = notes[0]!.measure;
  const endMeasure = notes[notes.length - 1]!.measure;
  const chords: string[] = [];
  for (let m = startMeasure; m <= endMeasure; m++) {
    const ch = chordsByBar.get(m);
    if (ch && chords[chords.length - 1] !== ch) chords.push(ch);
  }
  return {
    id: `phrase_${idx}`,
    startMeasure,
    endMeasure,
    notes,
    chords,
    originalText: joinTokens(notes.map((n) => n.lyric ?? "")),
  };
}
