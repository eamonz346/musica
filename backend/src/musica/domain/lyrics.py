"""Hybrid lyrics parsing, soft-reference reconciliation, and monotonic note alignment.

Design principle:
    The audio ASR transcript is always the structural ground truth (when singing happens,
    what sections are actually sung, repeated, skipped, or ad-libbed). User-provided lyrics
    (plain text or LRC) act strictly as a *soft reference* to correct homophones, proper nouns,
    and minor recognition errors within coherently matched vocal phrases.
"""

from __future__ import annotations

import difflib
import re
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, Field

from musica.domain.models import LyricsAlignmentSummary
from musica.domain.patch import NoteEntry, NoteIndex

_pinyin_style: Any = None
_pinyin_fn: Any = None
try:
    from pypinyin import Style as _ImportedPinyinStyle
    from pypinyin import pinyin as _imported_pinyin_fn

    _pinyin_style = _ImportedPinyinStyle
    _pinyin_fn = _imported_pinyin_fn
except Exception:
    pass


@lru_cache(maxsize=4096)
def _cjk_pinyins(ch: str) -> tuple[str, ...]:
    if _pinyin_fn is None or _pinyin_style is None:
        return ()
    res: list[list[str]] = _pinyin_fn(ch, style=_pinyin_style.NORMAL, heteronym=True)
    if not res or not res[0]:
        return ()
    seen: list[str] = []
    for item in res[0]:
        low = item.lower().strip()
        if low and low not in seen:
            seen.append(low)
    return tuple(seen)


def _cjk_pinyin(ch: str) -> str:
    pys = _cjk_pinyins(ch)
    return pys[0] if pys else ""


_LRC_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_LRC_META_RE = re.compile(
    r"^\s*\[(?:ti|ar|al|by|offset|re|ve|id|hash|length|total|sign|qq|kuwo|kugou):.*\]\s*$",
    re.IGNORECASE,
)
_SECTION_TAG_RE = re.compile(
    r"^\s*(?:[\[\(【<]\s*(?:verse|chorus|pre-?chorus|bridge|intro|outro|hook|solo|interlude|"
    r"主歌|副歌|前奏|间奏|尾奏|桥段|合唱|独唱|男|女|合)\b[^\]\)】>]*[\]\)】>]"
    r"|(?:verse|chorus|bridge|intro|outro)\s*\d*\s*[:：]?)\s*$",
    re.IGNORECASE,
)
_CREDIT_LINE_RE = re.compile(
    r"^\s*(?:作词|作曲|编曲|演唱|词|曲|词曲|制作人|监制|混音|母带|和声|录音|吉他|贝斯|钢琴|鼓|"
    r"lyricist|lyrics\s*by|composer|composed\s*by|arranged\s*by|arranger|producer|vocals?)\s*[:：/]",
    re.IGNORECASE,
)
_INLINE_TAG_RE = re.compile(r"\[[^\]]*\]|【[^】]*】")
_TOKEN_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*"
)


class LyricToken(BaseModel):
    """Single timed singing syllable / character / word."""

    text: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    source: Literal["asr", "asr+ref", "lrc_fallback"] = "asr"


class ASRTranscript(BaseModel):
    """Output schema emitted by workers/ml_lyrics (faster-whisper)."""

    language: str | None = None
    model: str = ""
    raw_text: str = ""
    tokens: list[LyricToken] = Field(default_factory=list)


class ReferenceLine(BaseModel):
    """Cleaned reference lyric line with optional LRC timestamp."""

    start_sec: float | None = None
    text: str
    tokens: list[str] = Field(default_factory=list)


def is_cjk_char(ch: str) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
    )


def _is_cjk_token(tok: str) -> bool:
    return bool(tok) and all(is_cjk_char(c) for c in tok)


def tokenize_lyric_text(text: str) -> list[str]:
    """Tokenize mixed CJK/Latin text into per-character CJK tokens and Latin words."""
    return _TOKEN_RE.findall(text)


def format_lyric_preview(tokens: list[str], max_chars: int = 240) -> str:
    """Join tokens nicely without spaces between CJK chars, keeping spaces around Latin words."""
    parts: list[str] = []
    prev_cjk = False
    for tok in tokens:
        cur_cjk = _is_cjk_token(tok)
        if parts and not (prev_cjk and cur_cjk):
            parts.append(" ")
        parts.append(tok)
        prev_cjk = cur_cjk
    joined = "".join(parts).strip()
    if len(joined) > max_chars:
        return joined[: max_chars - 1].rstrip() + "…"
    return joined


def _parse_lrc_time(m: re.Match[str]) -> float:
    minutes = int(m.group(1))
    seconds = int(m.group(2))
    frac_str = m.group(3) or "0"
    frac = int(frac_str) / (10 ** len(frac_str))
    return float(round(minutes * 60.0 + seconds + frac, 3))


def parse_reference_lyrics(raw: str) -> list[ReferenceLine]:
    """Parse plain text or LRC lyrics, stripping metadata headers, credits, and section labels."""
    if not raw or not raw.strip():
        return []

    lines_out: list[ReferenceLine] = []
    has_any_lrc = False

    for raw_line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip()
        if not line or _LRC_META_RE.match(line):
            continue

        matches = list(_LRC_TIME_RE.finditer(line))
        timestamps = [_parse_lrc_time(m) for m in matches]
        if timestamps:
            has_any_lrc = True
        body = _LRC_TIME_RE.sub("", line).strip()
        if not body or _SECTION_TAG_RE.match(body) or _CREDIT_LINE_RE.match(body):
            continue

        body_clean = _INLINE_TAG_RE.sub(" ", body).strip()
        if not body_clean or _SECTION_TAG_RE.match(body_clean) or _CREDIT_LINE_RE.match(body_clean):
            continue

        toks = tokenize_lyric_text(body_clean)
        if not toks:
            continue

        if timestamps:
            for ts in timestamps:
                lines_out.append(ReferenceLine(start_sec=ts, text=body_clean, tokens=toks))
        else:
            lines_out.append(ReferenceLine(start_sec=None, text=body_clean, tokens=toks))

    if has_any_lrc:
        lines_out.sort(key=lambda ln: (ln.start_sec is None, ln.start_sec or 0.0))
    return lines_out


def build_whisper_initial_prompt(raw_reference: str | None, max_chars: int = 220) -> str | None:
    """Create a concise vocabulary-biasing prompt from reference lyrics for Whisper."""
    if not raw_reference:
        return None
    lines = parse_reference_lyrics(raw_reference)
    if not lines:
        return None
    seen: set[str] = set()
    snippets: list[str] = []
    total = 0
    for ln in lines:
        if ln.text in seen:
            continue
        seen.add(ln.text)
        if total + len(ln.text) + 1 > max_chars:
            remaining = max_chars - total
            if remaining > 8:
                snippets.append(ln.text[:remaining])
            break
        snippets.append(ln.text)
        total += len(ln.text) + 1
    prompt = " ".join(snippets).strip()
    return prompt or None


_TITLE_NOISE_RE = re.compile(
    r"(?:[\(\[【（][^)\]】）]*[\)\]】）]|(?:^|[\s_\-])(?:v\d+|demo|master|mix|remix|live|母带|伴奏|纯音乐|高清|无损)(?=$|[\s_\-]))",
    re.IGNORECASE,
)


def _clean_song_title_hint(song_title: str | None) -> str:
    if not song_title:
        return ""
    cleaned = _TITLE_NOISE_RE.sub(" ", song_title)
    cleaned = re.sub(r"[_\-\s]+", " ", cleaned).strip()
    if len(cleaned) < 2 or cleaned.isdigit():
        return ""
    return cleaned[:24]


def build_whisper_hotwords(
    raw_reference: str | None,
    *,
    song_title: str | None = None,
    language: str | None = None,
    max_chars: int = 36,
) -> str | None:
    """Build a concise, non-fragmented hotwords hint (<=36 chars) applied to every Whisper window.

    Long or mid-sentence-truncated hotwords can cause Whisper to parrot prompt fragments during
    low-confidence singing passages. Keeping hotwords strictly to the cleaned song title (plus at
    most one short complete opening phrase when title is absent) anchors script consistency and
    proper nouns while letting `reconcile_asr_with_reference` perform full-song soft correction.
    """
    title_hint = _clean_song_title_hint(song_title)
    if title_hint:
        return title_hint[:max_chars].strip() or None

    lines = parse_reference_lyrics(raw_reference or "")
    for ln in lines:
        phrase = ln.text.strip()
        if phrase:
            # Take at most the first complete whitespace-delimited clause, never a mid-word chop
            clause = phrase.split()[0] if len(phrase) > max_chars else phrase
            if len(clause) <= max_chars:
                return clause

    if (language or "").lower().startswith("zh"):
        return "简体中文"
    return None


def split_asr_words_to_tokens(words: list[dict[str, Any]]) -> list[LyricToken]:
    """Convert Whisper word-level timestamps into singing tokens (splitting multi-char CJK words)."""
    tokens: list[LyricToken] = []
    for item in words:
        raw_text = str(item.get("word") or item.get("text") or "").strip()
        if not raw_text:
            continue
        start = max(0.0, float(item.get("start", item.get("start_sec", 0.0))))
        end = max(start + 0.04, float(item.get("end", item.get("end_sec", start + 0.2))))
        conf = float(item.get("probability", item.get("confidence", 0.8)))
        conf = max(0.0, min(1.0, conf))

        sub_tokens = tokenize_lyric_text(raw_text)
        if not sub_tokens:
            continue
        step = (end - start) / len(sub_tokens)
        for idx, tok in enumerate(sub_tokens):
            t0 = round(start + idx * step, 4)
            t1 = round(start + (idx + 1) * step, 4)
            tokens.append(
                LyricToken(
                    text=tok,
                    start_sec=t0,
                    end_sec=max(t0 + 0.03, t1),
                    confidence=conf,
                    source="asr",
                )
            )
    tokens.sort(key=lambda t: (t.start_sec, t.end_sec))
    return tokens


def _fuzzy_pinyin(py: str) -> str:
    """Normalize common Mandarin singing confusions (voicing/aspiration, retroflex, nasal finals)."""
    s = py.lower()
    for src, dst in (("zh", "z"), ("ch", "c"), ("sh", "s")):
        if s.startswith(src):
            s = dst + s[len(src) :]
            break
    # Common singing consonant confusions: d/t, b/p, g/k, j/q, n/l/r, f/h
    if s.startswith(("l", "r")):
        s = "n" + s[1:]
    elif s.startswith("h"):
        s = "f" + s[1:]
    elif s.startswith("t"):
        s = "d" + s[1:]
    elif s.startswith("p"):
        s = "b" + s[1:]
    elif s.startswith("k"):
        s = "g" + s[1:]
    elif s.startswith("q"):
        s = "j" + s[1:]
    if s.endswith(("ing", "eng", "ang")):
        s = s[:-1]
    elif s.endswith("uang"):
        s = s[:-4] + "ong"
    return s


def _consonant_skeleton(word: str) -> str:
    return re.sub(r"[aeiouy'\-]+", "", word.lower())


def token_similarity(asr_tok: str, ref_tok: str) -> float:
    """Return similarity in [-1.0, 1.0] between an ASR token and a reference lyric token."""
    a = asr_tok.strip()
    b = ref_tok.strip()
    if not a or not b:
        return -1.0
    if a.lower() == b.lower():
        return 1.0

    a_cjk = _is_cjk_token(a)
    b_cjk = _is_cjk_token(b)
    if a_cjk and b_cjk:
        pys_a = _cjk_pinyins(a)
        pys_b = _cjk_pinyins(b)
        if pys_a and pys_b:
            best_sim = -0.55
            for pa in pys_a:
                fpa = _fuzzy_pinyin(pa)
                for pb in pys_b:
                    if pa == pb:
                        return 0.88
                    fpb = _fuzzy_pinyin(pb)
                    if fpa == fpb:
                        best_sim = max(best_sim, 0.74)
                        continue
                    ratio = difflib.SequenceMatcher(None, pa, pb).ratio()
                    if ratio >= 0.65:
                        best_sim = max(best_sim, 0.45)
            return best_sim
        return -0.55

    if not a_cjk and not b_cjk:
        a_low = re.sub(r"['’\-]", "", a.lower())
        b_low = re.sub(r"['’\-]", "", b.lower())
        if a_low == b_low:
            return 0.96
        ratio = difflib.SequenceMatcher(None, a_low, b_low).ratio()
        if ratio >= 0.82:
            return 0.88
        if ratio >= 0.64:
            return 0.68
        sk_a, sk_b = _consonant_skeleton(a_low), _consonant_skeleton(b_low)
        if len(sk_a) >= 2 and sk_a == sk_b:
            return 0.65
        if ratio >= 0.45:
            return 0.25
        return -0.55

    return -0.85


def _dp_sub_score(sim: float) -> float:
    if sim >= 0.95:
        return 3.0
    if sim >= 0.80:
        return 2.4
    if sim >= 0.62:
        return 1.7
    if sim >= 0.40:
        return 0.35
    return -1.6


def _segment_asr_phrases(
    tokens: list[LyricToken],
    gap_sec: float = 1.0,
    max_phrase_len: int = 24,
) -> list[list[LyricToken]]:
    if not tokens:
        return []
    phrases: list[list[LyricToken]] = []
    current: list[LyricToken] = [tokens[0]]
    for tok in tokens[1:]:
        gap = tok.start_sec - current[-1].end_sec
        if gap > gap_sec or len(current) >= max_phrase_len:
            phrases.append(current)
            current = [tok]
        else:
            current.append(tok)
    if current:
        phrases.append(current)
    return phrases


def _align_phrase_semiglobal(
    phrase: list[LyricToken],
    ref_tokens: list[str],
    cursor: int,
) -> tuple[float, int, int, list[tuple[int, int | None, float]]]:
    """Semi-global DP aligning an ASR phrase against any local window inside ref_tokens.

    Free start and free end in ref_tokens allows matching clips, skipped verses, and repeated
    choruses cleanly. Ties within a narrow band prefer the window closest after `cursor`.
    """
    m = len(phrase)
    n = len(ref_tokens)
    gap_asr = -1.1  # extra token in ASR (ad-lib)
    gap_ref = -0.9  # skipped token in reference

    dp: list[list[float]] = [[0.0] * (n + 1) for _ in range(m + 1)]
    bt: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]  # 1=diag, 2=up(asr gap), 3=left(ref gap)

    for i in range(1, m + 1):
        dp[i][0] = i * gap_asr
        bt[i][0] = 2

    # Row 0 is all 0.0 -> free start anywhere in ref_tokens
    sims: list[list[float]] = [
        [token_similarity(phrase[i].text, ref_tokens[j]) for j in range(n)] for i in range(m)
    ]

    for i in range(1, m + 1):
        row_dp = dp[i]
        prev_dp = dp[i - 1]
        row_bt = bt[i]
        row_sims = sims[i - 1]
        for j in range(1, n + 1):
            diag = prev_dp[j - 1] + _dp_sub_score(row_sims[j - 1])
            up = prev_dp[j] + gap_asr
            left = row_dp[j - 1] + gap_ref
            if diag >= up and diag >= left:
                row_dp[j] = diag
                row_bt[j] = 1
            elif up >= left:
                row_dp[j] = up
                row_bt[j] = 2
            else:
                row_dp[j] = left
                row_bt[j] = 3

    best_score = max(dp[m][1:]) if n > 0 else -1e9
    # Tie-break near-optimal end positions by closeness to cursor (mild monotonic preference)
    best_j = 1
    best_tie_dist = 10**9
    for j in range(1, n + 1):
        if dp[m][j] >= best_score - 0.35:
            # Estimate start index roughly j - m
            est_start = max(0, j - m)
            # Prefer forward progression slightly over backward jumps
            dist = abs(est_start - cursor) + (0 if est_start >= cursor else 3)
            if dist < best_tie_dist or (dist == best_tie_dist and dp[m][j] > dp[m][best_j]):
                best_tie_dist = dist
                best_j = j

    # Backtrack from (m, best_j)
    pairs_rev: list[tuple[int, int | None, float]] = []
    i, j = m, best_j
    start_j = best_j
    while i > 0:
        move = bt[i][j]
        if move == 1 and j > 0:
            pairs_rev.append((i - 1, j - 1, sims[i - 1][j - 1]))
            start_j = j - 1
            i -= 1
            j -= 1
        elif move == 3 and j > 0:
            j -= 1
        else:
            pairs_rev.append((i - 1, None, -1.0))
            i -= 1

    pairs_rev.reverse()
    return dp[m][best_j], start_j, best_j, pairs_rev


def reconcile_asr_with_reference(
    asr_tokens: list[LyricToken],
    reference_lyrics: str | None,
) -> tuple[list[LyricToken], int, float, list[str]]:
    """Use reference lyrics strictly as a soft reference to refine ASR tokens.

    Audio ASR timestamps and phrase structure are NEVER overwritten by unmatched reference text.
    Returns (reconciled_tokens, matched_count, match_ratio, warnings).
    """
    if not asr_tokens:
        return [], 0, 0.0, []

    ref_lines = parse_reference_lyrics(reference_lyrics or "")
    ref_tokens: list[str] = []
    ref_line_of: list[tuple[int, int]] = []  # ref_idx -> (line_idx, pos_in_line)
    line_lengths: list[int] = []
    for line_idx, ln in enumerate(ref_lines):
        line_lengths.append(len(ln.tokens))
        for pos_in_line, tok in enumerate(ln.tokens):
            ref_tokens.append(tok)
            ref_line_of.append((line_idx, pos_in_line))
    if not ref_tokens:
        return [t.model_copy() for t in asr_tokens], 0, 0.0, []

    phrases = _segment_asr_phrases(asr_tokens)
    reconciled: list[LyricToken] = []
    matched_count = 0
    cursor = 0
    warnings: list[str] = []

    for phrase in phrases:
        m = len(phrase)
        score, start_j, end_j, aligned = _align_phrase_semiglobal(phrase, ref_tokens, cursor)
        good_count = sum(1 for _, ref_idx, sim in aligned if ref_idx is not None and sim >= 0.60)
        good_ratio = good_count / m

        # Strict soft-reference acceptance guard
        accept_phrase = (m >= 2 and good_ratio >= 0.50 and score >= 0.9 * m) or (
            m == 1
            and good_count == 1
            and aligned[0][2] >= 0.85
            and abs(start_j - cursor) <= 4
        )

        if not accept_phrase:
            reconciled.extend(t.model_copy() for t in phrase)
            continue

        # Recover 1-to-1 interior and within-line boundary mismatches that semi-global DP
        # left as `ref_idx=None` because `gap_asr (-1.1) > mismatch (-1.6)` at free edges.
        aligned_mut: list[tuple[int, int | None, float]] = list(aligned)
        recovered_edges: set[int] = set()

        # 1. Interior 1-token gap between consecutive ref anchors (r, None, r+2)
        for k in range(1, m - 1):
            asr_idx, ref_idx, _ = aligned_mut[k]
            prev_ref = aligned_mut[k - 1][1]
            next_ref = aligned_mut[k + 1][1]
            if (
                ref_idx is None
                and prev_ref is not None
                and next_ref is not None
                and next_ref == prev_ref + 2
                and aligned_mut[k - 1][2] >= 0.65
                and aligned_mut[k + 1][2] >= 0.65
            ):
                cand_ref = prev_ref + 1
                if _is_cjk_token(phrase[asr_idx].text) == _is_cjk_token(ref_tokens[cand_ref]):
                    cand_sim = token_similarity(phrase[asr_idx].text, ref_tokens[cand_ref])
                    aligned_mut[k] = (asr_idx, cand_ref, cand_sim)

        # 2. Leading boundary tokens (up to 2) within the same ReferenceLine before first anchor
        first_anchor_k = next(
            (k for k, (_, r_idx, s) in enumerate(aligned_mut) if r_idx is not None and s >= 0.60),
            None,
        )
        if first_anchor_k is not None and 0 < first_anchor_k <= 2 and good_ratio >= 0.50:
            anchor_ref = aligned_mut[first_anchor_k][1]
            assert anchor_ref is not None
            line_idx, pos_in_line = ref_line_of[anchor_ref]
            if pos_in_line >= first_anchor_k and all(
                aligned_mut[k][1] is None or aligned_mut[k][2] < 0.60 for k in range(first_anchor_k)
            ):
                same_all = all(
                    _is_cjk_token(phrase[k].text)
                    == _is_cjk_token(ref_tokens[anchor_ref - (first_anchor_k - k)])
                    for k in range(first_anchor_k)
                )
                if same_all:
                    for k in range(first_anchor_k):
                        cand_ref = anchor_ref - (first_anchor_k - k)
                        cand_sim = token_similarity(phrase[k].text, ref_tokens[cand_ref])
                        aligned_mut[k] = (k, cand_ref, cand_sim)
                        recovered_edges.add(k)

        # 3. Trailing boundary tokens (up to 2) within the same ReferenceLine after last anchor
        last_anchor_k = next(
            (
                k
                for k in range(m - 1, -1, -1)
                if aligned_mut[k][1] is not None and aligned_mut[k][2] >= 0.60
            ),
            None,
        )
        if last_anchor_k is not None and good_ratio >= 0.50:
            trail_len = (m - 1) - last_anchor_k
            if 0 < trail_len <= 2:
                anchor_ref = aligned_mut[last_anchor_k][1]
                assert anchor_ref is not None
                line_idx, pos_in_line = ref_line_of[anchor_ref]
                if pos_in_line + trail_len < line_lengths[line_idx] and all(
                    aligned_mut[k][1] is None or aligned_mut[k][2] < 0.60
                    for k in range(last_anchor_k + 1, m)
                ):
                    same_all = all(
                        _is_cjk_token(phrase[k].text)
                        == _is_cjk_token(ref_tokens[anchor_ref + (k - last_anchor_k)])
                        for k in range(last_anchor_k + 1, m)
                    )
                    if same_all:
                        for k in range(last_anchor_k + 1, m):
                            cand_ref = anchor_ref + (k - last_anchor_k)
                            cand_sim = token_similarity(phrase[k].text, ref_tokens[cand_ref])
                            aligned_mut[k] = (k, cand_ref, cand_sim)
                            recovered_edges.add(k)
                            end_j = max(end_j, cand_ref + 1)

        cursor = end_j
        for k, (asr_idx, ref_idx, sim) in enumerate(aligned_mut):
            orig = phrase[asr_idx]
            if ref_idx is None:
                reconciled.append(orig.model_copy())
                continue

            ref_tok = ref_tokens[ref_idx]
            same_script = _is_cjk_token(orig.text) == _is_cjk_token(ref_tok)

            # Check if this token sits inside or directly at the edge of a coherent matched span
            left_anchor = (
                k > 0
                and aligned_mut[k - 1][1] is not None
                and aligned_mut[k - 1][2] >= 0.70
                and aligned_mut[k - 1][1] == ref_idx - 1
            )
            right_anchor = (
                k < len(aligned_mut) - 1
                and aligned_mut[k + 1][1] is not None
                and aligned_mut[k + 1][2] >= 0.70
                and aligned_mut[k + 1][1] == ref_idx + 1
            )
            # 2-token interior bridge (e.g. "在用琵[的][盘]奏" -> "在用琵琶弹奏")
            two_tok_bridge = False
            if same_script and good_ratio >= 0.60 and not (left_anchor and right_anchor):
                left2 = (
                    k > 1
                    and aligned_mut[k - 2][1] is not None
                    and aligned_mut[k - 2][2] >= 0.70
                    and aligned_mut[k - 2][1] == ref_idx - 2
                )
                right2 = (
                    k < len(aligned_mut) - 2
                    and aligned_mut[k + 2][1] is not None
                    and aligned_mut[k + 2][2] >= 0.70
                    and aligned_mut[k + 2][1] == ref_idx + 2
                )
                two_tok_bridge = (left_anchor and right2) or (left2 and right_anchor)

            edge_anchored = (
                same_script
                and good_ratio >= 0.65
                and (
                    (k == 0 and right_anchor)
                    or (k == len(aligned_mut) - 1 and left_anchor)
                )
            )
            flanked_bridge = same_script and good_ratio >= 0.60 and left_anchor and right_anchor

            if sim >= 0.60 or flanked_bridge or two_tok_bridge or edge_anchored or (k in recovered_edges):
                reconciled.append(
                    LyricToken(
                        text=ref_tok,
                        start_sec=orig.start_sec,
                        end_sec=orig.end_sec,
                        confidence=min(0.99, max(orig.confidence, 0.85)),
                        source="asr+ref",
                    )
                )
                matched_count += 1
            else:
                reconciled.append(orig.model_copy())

    match_ratio = round(matched_count / len(asr_tokens), 3)
    if match_ratio < 0.20:
        warnings.append(
            f"参考歌词与实际人声匹配度较低（{round(match_ratio * 100)}%），已以人声自动识别结果为主"
        )
    return reconciled, matched_count, match_ratio, warnings


def build_lrc_fallback_tokens(
    reference_lyrics: str | None,
    duration_sec: float,
) -> list[LyricToken]:
    """Fallback ONLY when ASR worker is unavailable AND user provided timestamped LRC lines."""
    lines = [ln for ln in parse_reference_lyrics(reference_lyrics or "") if ln.start_sec is not None]
    if not lines:
        return []

    tokens: list[LyricToken] = []
    for idx, ln in enumerate(lines):
        assert ln.start_sec is not None
        t_start = ln.start_sec
        if t_start > duration_sec + 1.0:
            break
        next_start = lines[idx + 1].start_sec if idx + 1 < len(lines) else None
        max_line_dur = min(6.0, max(0.8, len(ln.tokens) * 0.45))
        t_end = (
            min(next_start, t_start + max_line_dur)
            if next_start is not None and next_start > t_start + 0.2
            else min(duration_sec, t_start + max_line_dur)
        )
        t_end = max(t_start + 0.15, t_end)
        step = (t_end - t_start) / len(ln.tokens)
        for k, tok in enumerate(ln.tokens):
            s0 = round(t_start + k * step, 4)
            s1 = round(t_start + (k + 1) * step, 4)
            tokens.append(
                LyricToken(
                    text=tok,
                    start_sec=s0,
                    end_sec=max(s0 + 0.05, s1),
                    confidence=0.45,
                    source="lrc_fallback",
                )
            )
    return tokens


def _split_notes_for_same_pitch_syllables(
    ni: NoteIndex,
    target_track: str,
    tokens: list[LyricToken],
) -> None:
    """Split sustained vocal notes when multiple consecutive same-pitch lyrics fall inside one note.

    Pitch-only MIDI transcribers frequently merge consecutive Chinese characters sung on the same
    pitch (e.g. 孤-单-伫 or 假-装-你). Splitting the sustained note at quantized syllable boundaries
    preserves 100% of sung lyrics and yields much cleaner vocal rhythm.
    """
    beat_sec = 60.0 / max(20.0, ni.bpm)
    grid_sec = beat_sec / 4.0  # 16th-note resolution
    num_s, den_s = ni.time_signature.split("/")
    beats_per_bar = max(1.0, int(num_s) * (4.0 / int(den_s)))

    track_notes = sorted(
        [n for n in ni.notes if n.track_id == target_track],
        key=lambda n: (n.start_sec, -n.pitch_midi),
    )
    if not track_notes:
        return

    other_notes = [n for n in ni.notes if n.track_id != target_track]
    expanded: list[NoteEntry] = []

    for note in track_notes:
        n_start = note.start_sec
        n_end = note.start_sec + note.duration_sec
        # Find tokens whose start falls cleanly inside this sustained note
        inside = [
            t for t in tokens if (n_start + grid_sec * 0.65) < t.start_sec < (n_end - grid_sec * 0.5)
        ]
        if not inside or note.duration_sec < grid_sec * 1.8:
            expanded.append(note)
            continue

        cut_points: list[float] = [n_start]
        for t in inside:
            q_cut = round(round(t.start_sec / grid_sec) * grid_sec, 4)
            if q_cut - cut_points[-1] >= grid_sec - 1e-4 and (n_end - q_cut) >= grid_sec - 1e-4:
                cut_points.append(q_cut)
        cut_points.append(round(n_end, 4))

        if len(cut_points) <= 2:
            expanded.append(note)
            continue

        for ci in range(len(cut_points) - 1):
            seg_s = cut_points[ci]
            seg_d = round(max(grid_sec, cut_points[ci + 1] - seg_s), 4)
            total_b = seg_s / beat_sec
            m_num = int(total_b // beats_per_bar) + 1
            b_pos = round(total_b % beats_per_bar, 3)
            expanded.append(
                NoteEntry(
                    note_id=f"{target_track}_sp_{len(expanded) + 1:04d}",
                    track_id=target_track,
                    measure=m_num,
                    beat=b_pos,
                    start_sec=seg_s,
                    duration_sec=seg_d,
                    pitch_midi=note.pitch_midi,
                    velocity=note.velocity,
                    is_drum=note.is_drum,
                    lyric=None,
                )
            )

    if len(expanded) == len(track_notes):
        return

    # Re-number target track note_ids cleanly and update track count
    seq_per_bar: dict[int, int] = {}
    reindexed_target: list[NoteEntry] = []
    for n in sorted(expanded, key=lambda x: (x.start_sec, x.pitch_midi)):
        seq_per_bar[n.measure] = seq_per_bar.get(n.measure, 0) + 1
        reindexed_target.append(
            n.model_copy(update={"note_id": f"{target_track}_m{n.measure}_n{seq_per_bar[n.measure]:02d}"})
        )
    ni.notes = sorted(other_notes + reindexed_target, key=lambda x: (x.track_id, x.start_sec, x.pitch_midi))
    for tinfo in ni.tracks:
        if tinfo.track_id == target_track:
            tinfo.note_count = len(reindexed_target)


def align_lyrics_to_notes(
    ni: NoteIndex,
    tokens: list[LyricToken],
) -> tuple[NoteIndex, int]:
    """Monotonically align timed lyric tokens onto melodic vocal notes in NoteIndex.

    Attaches lyrics to the `vocals` track when present; splits sustained same-pitch vocal notes
    at syllable boundaries so consecutive same-pitch syllables are never dropped.
    """
    if not tokens or not ni.notes:
        return ni, 0

    track_ids = {t.track_id for t in ni.tracks}
    target_track: str | None = None
    if "vocals" in track_ids:
        target_track = "vocals"
    else:
        melodic = [t for t in ni.tracks if not t.is_drum and t.note_count > 0]
        if melodic:
            target_track = melodic[0].track_id

    if target_track is None:
        return ni, 0

    _split_notes_for_same_pitch_syllables(ni, target_track, tokens)

    # Group simultaneous onsets on target track and pick top melody note per onset
    track_notes = sorted(
        [n for n in ni.notes if n.track_id == target_track],
        key=lambda n: (n.start_sec, -n.pitch_midi),
    )
    if not track_notes:
        return ni, 0

    melody_notes: list[NoteEntry] = []
    for n in track_notes:
        if melody_notes and abs(n.start_sec - melody_notes[-1].start_sec) <= 0.03:
            if n.pitch_midi > melody_notes[-1].pitch_midi:
                melody_notes[-1] = n
            continue
        melody_notes.append(n)

    k_len = len(tokens)
    m_len = len(melody_notes)
    max_lead = 0.50  # note may start slightly before ASR token start
    max_lag = 0.45   # note may start slightly after ASR token start

    def _pair_reward(ti: int, nj: int) -> float | None:
        tok = tokens[ti]
        note = melody_notes[nj]
        note_end = note.start_sec + note.duration_sec
        diff = note.start_sec - tok.start_sec
        overlaps = note.start_sec <= tok.end_sec + 0.15 and note_end >= tok.start_sec - 0.15
        if -max_lead <= diff <= max_lag or (overlaps and abs(diff) <= 0.65):
            # Positive reward favoring closest onset alignment
            return 10.0 - min(5.0, abs(diff) * 6.0)
        # Wide ASR token (e.g. phrase-initial word whose start absorbed leading silence/breath):
        # allow matching vocal notes starting inside [tok.start_sec, tok.end_sec + 0.15].
        tok_span = tok.end_sec - tok.start_sec
        if overlaps and tok_span > 0.55 and (tok.start_sec - 0.25) <= note.start_sec <= (tok.end_sec + 0.15):
            active_anchor = max(tok.start_sec, tok.end_sec - 0.30)
            return 8.0 - min(4.0, abs(note.start_sec - active_anchor) * 4.0)
        return None

    # Monotonic DP: maximize matched tokens, tie-break by onset closeness
    # dp[i][j] = best score aligning tokens[:i] with melody_notes[:j]
    dp: list[list[float]] = [[0.0] * (m_len + 1) for _ in range(k_len + 1)]
    bt: list[list[int]] = [[0] * (m_len + 1) for _ in range(k_len + 1)]  # 1=match, 2=skip tok, 3=skip note

    for i in range(1, k_len + 1):
        row_dp = dp[i]
        prev_dp = dp[i - 1]
        row_bt = bt[i]
        for j in range(1, m_len + 1):
            best_val = prev_dp[j]  # skip token i-1
            best_move = 2
            if row_dp[j - 1] > best_val:
                best_val = row_dp[j - 1]  # skip note j-1 (melisma / instrumental note)
                best_move = 3
            rew = _pair_reward(i - 1, j - 1)
            if rew is not None:
                cand = prev_dp[j - 1] + rew
                if cand > best_val:
                    best_val = cand
                    best_move = 1
            row_dp[j] = best_val
            row_bt[j] = best_move

    # Backtrack matched (token_idx, note_idx) pairs
    matched_pairs: list[tuple[int, int]] = []
    i, j = k_len, m_len
    while i > 0 and j > 0:
        move = bt[i][j]
        if move == 1:
            matched_pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1

    matched_pairs.reverse()
    note_to_lyric: dict[str, str] = {}
    for ti, nj in matched_pairs:
        note_to_lyric[melody_notes[nj].note_id] = tokens[ti].text

    for n in ni.notes:
        if n.note_id in note_to_lyric:
            n.lyric = note_to_lyric[n.note_id]

    return ni, len(matched_pairs)


def build_lyrics_summary(
    *,
    enabled: bool,
    mode: Literal["asr_only", "hybrid_ref", "lrc_fallback", "none"],
    language: str | None,
    asr_token_count: int,
    aligned_note_count: int,
    reference_provided: bool,
    reference_matched_count: int,
    reference_match_ratio: float,
    tokens: list[LyricToken],
) -> LyricsAlignmentSummary:
    return LyricsAlignmentSummary(
        enabled=enabled,
        mode=mode,
        language=language,
        asr_token_count=asr_token_count,
        aligned_note_count=aligned_note_count,
        reference_provided=reference_provided,
        reference_matched_count=reference_matched_count,
        reference_match_ratio=reference_match_ratio,
        preview_text=format_lyric_preview([t.text for t in tokens]),
    )
