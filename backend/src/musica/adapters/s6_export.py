"""Stage 6 Adapter: Publication Score Export (LilyPond Lead Sheet/Full/Jianpu + MuseScore .mscz + MusicXML/MIDI/LRC)."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import httpx

from musica.adapters.base import AdapterResult, BaseAdapter, StageContext
from musica.adapters.s4_theory import find_musescore_bin
from musica.config import Settings
from musica.domain.enums import ExportFormat, IsolationMode
from musica.domain.lilypond_engraver import (
    build_full_score_lilypond,
    build_jianpu_source,
    build_leadsheet_lilypond,
    compile_jianpu_to_ly_sync,
    compile_lilypond_sync,
)
from musica.domain.lyrics import format_lyric_preview
from musica.domain.models import AdapterHealth
from musica.domain.patch import NoteIndex


def _format_lrc_timestamp(sec: float) -> str:
    sec = max(0.0, sec)
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"[{mins:02d}:{rem:05.2f}]"


def _note_index_to_lrc(ni: NoteIndex) -> str | None:
    """Build synchronized LRC text from lyric-annotated notes in NoteIndex."""
    vocal_notes = [n for n in ni.notes if n.lyric and n.track_id == "vocals"]
    if not vocal_notes:
        vocal_notes = [n for n in ni.notes if n.lyric]
    if not vocal_notes:
        return None
    vocal_notes.sort(key=lambda n: n.start_sec)

    lines: list[str] = []
    cur_start = vocal_notes[0].start_sec
    cur_end = vocal_notes[0].start_sec + vocal_notes[0].duration_sec
    cur_tokens: list[str] = [vocal_notes[0].lyric or ""]

    for n in vocal_notes[1:]:
        gap = n.start_sec - cur_end
        if gap > 1.0 or (len(cur_tokens) >= 7 and gap > 0.45) or len(cur_tokens) >= 18:
            lines.append(
                f"{_format_lrc_timestamp(cur_start)}{format_lyric_preview(cur_tokens, max_chars=200)}"
            )
            cur_start = n.start_sec
            cur_tokens = [n.lyric or ""]
        else:
            cur_tokens.append(n.lyric or "")
        cur_end = max(cur_end, n.start_sec + n.duration_sec)

    if cur_tokens:
        lines.append(
            f"{_format_lrc_timestamp(cur_start)}{format_lyric_preview(cur_tokens, max_chars=200)}"
        )
    return "\n".join(lines) + "\n"


def _note_index_to_jianpu_text(ni: NoteIndex, title: str = "Musica Score") -> str:
    """Backwards-compatible wrapper delegating to rhythmic LilyPond jianpu-ly builder."""
    return build_jianpu_source(ni, title=title)


class ScoreExportAdapter(BaseAdapter):
    """Exports verified MusicXML/MIDI/LRC and renders publication Staff + Jianpu (LilyPond) & .mscz (MuseScore)."""

    name = "musescore_lilypond_export"
    stage = 6
    license_spdx = "GPL-3.0 (LilyPond/MuseScore CLI isolated) + Apache-2.0 (jianpu-ly)"
    isolation_mode = IsolationMode.CLI_SUBPROCESS

    def healthcheck(self, settings: Settings) -> AdapterHealth:
        if settings.gpl_worker_url:
            return AdapterHealth(
                name=self.name,
                stage=self.stage,
                available=True,
                license_spdx=self.license_spdx,
                isolation_mode=IsolationMode.REMOTE_HTTP_WORKER,
                detail=f"Remote GPL Score/Synth Worker: {settings.gpl_worker_url}",
            )
        ms = find_musescore_bin()
        lp = shutil.which("lilypond")
        parts = []
        if ms:
            parts.append(f"MuseScore={ms}")
        if lp:
            parts.append(f"LilyPond={lp}")
        return AdapterHealth(
            name=self.name,
            stage=self.stage,
            available=ms is not None or lp is not None,
            license_spdx=self.license_spdx,
            isolation_mode=self.isolation_mode,
            detail=", ".join(parts) if parts else "MusicXML/MIDI ready; MuseScore & LilyPond not installed locally",
        )

    async def execute(self, ctx: StageContext) -> AdapterResult:
        round_num = ctx.manifest.retry_round
        draft_dir = ctx.job_dir / f"04_score_draft/round_{round_num}"
        src_xml = draft_dir / "score_draft.musicxml"
        src_midi = draft_dir / "cleaned_multitrack.mid"
        src_ni = draft_dir / "note_index.json"

        out_dir = ctx.job_dir / "06_exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        final_xml = out_dir / "final_score.musicxml"
        final_midi = out_dir / "final_multitrack.mid"
        shutil.copy2(src_xml, final_xml)
        shutil.copy2(src_midi, final_midi)

        # Sync user-selected GM programs from Studio/Mixer into exported MIDI
        if ctx.manifest.track_timbres:
            from musica.adapters.s7_remake import apply_gm_programs_to_midi

            prog_map = {
                tid.lower(): ov.gm_program
                for tid, ov in ctx.manifest.track_timbres.items()
                if ov.gm_program is not None
            }
            if prog_map:
                await asyncio.to_thread(apply_gm_programs_to_midi, final_midi, prog_map)

        artifacts: dict[str, str] = {
            "musicxml": ctx.relpath(final_xml),
            "midi": ctx.relpath(final_midi),
        }
        warnings: list[str] = []
        requested = set(ctx.manifest.config.export_formats)
        title = Path(ctx.manifest.filename).stem or "Musica Score"

        ni = NoteIndex.model_validate(json.loads(src_ni.read_text(encoding="utf-8")))
        leadsheet_ly = out_dir / "score_leadsheet.ly"
        full_ly = out_dir / "score_full.ly"
        jianpu_txt = out_dir / "score_jianpu.txt"

        leadsheet_ly.write_text(build_leadsheet_lilypond(ni, title=title), encoding="utf-8")
        full_ly.write_text(build_full_score_lilypond(ni, title=title), encoding="utf-8")
        jianpu_txt.write_text(build_jianpu_source(ni, title=title), encoding="utf-8")

        artifacts["leadsheet_ly"] = ctx.relpath(leadsheet_ly)
        artifacts["jianpu_source"] = ctx.relpath(jianpu_txt)

        lrc_text = _note_index_to_lrc(ni)
        if lrc_text:
            lrc_file = out_dir / "lyrics_aligned.lrc"
            lrc_file.write_text(lrc_text, encoding="utf-8")
            artifacts["lyrics_lrc"] = ctx.relpath(lrc_file)

        # Option A: Remote GPL Worker container
        if ctx.settings.gpl_worker_url:
            async with httpx.AsyncClient(timeout=ctx.settings.subprocess_timeout_sec) as client:
                resp = await client.post(
                    f"{ctx.settings.gpl_worker_url.rstrip('/')}/export-score",
                    json={
                        "job_id": ctx.job_id,
                        "musicxml_path": str(final_xml),
                        "jianpu_txt_path": str(jianpu_txt),
                        "output_dir": str(out_dir),
                        "formats": [f.value for f in requested],
                    },
                )
            if resp.status_code == 200:
                payload = resp.json()
                for key, abs_p in payload.get("files", {}).items():
                    p = Path(abs_p)
                    if p.exists():
                        artifacts[key] = ctx.relpath(p)
                warnings.extend(payload.get("warnings", []))
                return AdapterResult(success=True, artifacts=artifacts, warnings=warnings)
            warnings.append(f"远程 GPL 曲谱渲染 Worker 失败，仅保留 MusicXML/MIDI: {resp.text[:200]}")
            return AdapterResult(success=True, artifacts=artifacts, warnings=warnings)

        # Option B: Local process-isolated LilyPond publication engraving (Lead Sheet + Full + Jianpu)
        lp_bin = shutil.which("lilypond")
        if lp_bin:
            if ExportFormat.PDF in requested:
                pdf_files, err = await asyncio.to_thread(
                    compile_lilypond_sync, leadsheet_ly, out_dir / "score_leadsheet", fmt="pdf"
                )
                if pdf_files:
                    artifacts["pdf"] = ctx.relpath(pdf_files[0])
                elif err:
                    warnings.append(f"LilyPond 主旋律 PDF 渲染失败: {err[:160]}")

                full_pdfs, full_err = await asyncio.to_thread(
                    compile_lilypond_sync, full_ly, out_dir / "score_full", fmt="pdf"
                )
                if full_pdfs:
                    artifacts["full_pdf"] = ctx.relpath(full_pdfs[0])
                elif full_err:
                    warnings.append(f"LilyPond 总谱 PDF 渲染告警: {full_err[:160]}")

            if ExportFormat.SVG in requested:
                svg_files, err = await asyncio.to_thread(
                    compile_lilypond_sync, leadsheet_ly, out_dir / "score_leadsheet", fmt="svg"
                )
                if svg_files:
                    artifacts["svg"] = ctx.relpath(svg_files[0])
                elif err:
                    warnings.append(f"LilyPond 主旋律 SVG 渲染失败: {err[:160]}")

            wants_jianpu = (
                ExportFormat.JIANPU_PDF in requested or ExportFormat.JIANPU_SVG in requested
            )
            if wants_jianpu:
                jp_ly = out_dir / "score_jianpu.ly"
                ok_jly, jly_err = await asyncio.to_thread(
                    compile_jianpu_to_ly_sync, jianpu_txt, jp_ly
                )
                if ok_jly:
                    if ExportFormat.JIANPU_PDF in requested:
                        jp_pdfs, err = await asyncio.to_thread(
                            compile_lilypond_sync, jp_ly, out_dir / "score_jianpu", fmt="pdf"
                        )
                        if jp_pdfs:
                            artifacts["jianpu_pdf"] = ctx.relpath(jp_pdfs[0])
                        elif err:
                            warnings.append(f"LilyPond 简谱 PDF 渲染失败: {err[:160]}")
                    if ExportFormat.JIANPU_SVG in requested:
                        jp_svgs, err = await asyncio.to_thread(
                            compile_lilypond_sync, jp_ly, out_dir / "score_jianpu", fmt="svg"
                        )
                        if jp_svgs:
                            artifacts["jianpu_svg"] = ctx.relpath(jp_svgs[0])
                        elif err:
                            warnings.append(f"LilyPond 简谱 SVG 渲染失败: {err[:160]}")
                elif jly_err:
                    warnings.append(f"简谱 jianpu-ly 转换失败: {jly_err[:160]}")
        else:
            warnings.append("本机未安装 LilyPond，五线谱/简谱 PDF 渲染已跳过")

        # Option C: Local process-isolated MuseScore CLI for .mscz (and PDF/SVG fallback if LilyPond absent)
        ms_bin = find_musescore_bin()
        xvfb = shutil.which("xvfb-run")
        ms_targets: dict[ExportFormat, tuple[str, Path]] = {
            ExportFormat.MSCZ: ("mscz", out_dir / "score_project.mscz"),
        }
        if "pdf" not in artifacts and ExportFormat.PDF in requested:
            ms_targets[ExportFormat.PDF] = ("pdf", out_dir / "score_staff.pdf")
        if "svg" not in artifacts and ExportFormat.SVG in requested:
            ms_targets[ExportFormat.SVG] = ("svg", out_dir / "score_staff.svg")

        if ms_targets:
            if ms_bin:
                for fmt, (key, out_file) in ms_targets.items():
                    if fmt not in requested:
                        continue
                    cmd = [ms_bin, "-o", str(out_file), str(final_xml)]
                    env = {"QT_QPA_PLATFORM": "offscreen"}
                    if xvfb:
                        cmd = [xvfb, "-a", *cmd]
                    try:
                        await ctx.runner.run(
                            cmd,
                            job_id=ctx.job_id,
                            log_path=ctx.job_dir / f"logs/s6_musescore_{key}.log",
                            env=env,
                        )
                        if out_file.exists():
                            artifacts[key] = ctx.relpath(out_file)
                        elif key == "svg":
                            svgs = sorted(out_dir.glob("score_staff*.svg"))
                            if svgs:
                                artifacts[key] = ctx.relpath(svgs[0])
                    except Exception as exc:
                        warnings.append(f"MuseScore 渲染 {key.upper()} 失败: {exc}")
            elif ExportFormat.MSCZ in requested:
                warnings.append("本机未安装 MuseScore CLI，已导出标准 MusicXML/MIDI")

        return AdapterResult(
            success=True,
            artifacts=artifacts,
            metrics={"exported_count": len(artifacts)},
            warnings=warnings,
        )
