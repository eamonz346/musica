"""SQLite (WAL) job & multi-version remake repository synced with filesystem manifest.json."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from pathlib import Path
from typing import Literal

from musica.domain.enums import (
    HumanizeStyle,
    RemakeOutputFormat,
    RemakeVersionStatus,
    TimbreMode,
    VocalEngine,
)
from musica.domain.models import (
    JobManifest,
    JobSummary,
    RemakeArrangementPlan,
    RemakeVersionRecord,
    utc_now_iso,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    status TEXT NOT NULL,
    review_policy TEXT NOT NULL,
    current_stage INTEGER NOT NULL DEFAULT 0,
    progress REAL NOT NULL DEFAULT 0.0,
    retry_round INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    error_message TEXT,
    manifest_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC);

CREATE TABLE IF NOT EXISTS remake_versions (
    version_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    version_name TEXT NOT NULL,
    timbre_mode TEXT NOT NULL,
    vocal_engine TEXT NOT NULL,
    vocal_model_or_ref TEXT,
    style_prompt TEXT NOT NULL DEFAULT '',
    ai_provider TEXT,
    transpose_semitones INTEGER NOT NULL DEFAULT 0,
    bpm_scale REAL NOT NULL DEFAULT 1.0,
    humanize_style TEXT NOT NULL DEFAULT 'natural',
    arrangement_plan_json TEXT NOT NULL,
    output_format TEXT NOT NULL DEFAULT 'flac',
    output_relpath TEXT,
    measured_lufs REAL,
    status TEXT NOT NULL DEFAULT 'DRAFT',
    warnings_json TEXT NOT NULL DEFAULT '[]',
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_remake_versions_job_created
    ON remake_versions(job_id, created_at DESC);
"""


class JobRepository:
    """Thread-safe SQLite WAL repository with atomic manifest.json mirroring and remake_versions CRUD."""

    def __init__(self, db_path: Path, jobs_dir: Path) -> None:
        self._db_path = db_path
        self._jobs_dir = jobs_dir
        self._lock = threading.Lock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def job_dir(self, job_id: str) -> Path:
        return self._jobs_dir / job_id

    def remake_version_dir(self, job_id: str, version_id: str) -> Path:
        return self.job_dir(job_id) / "07_remake" / f"v_{version_id}"

    def save(self, manifest: JobManifest) -> JobManifest:
        manifest.updated_at = utc_now_iso()
        payload = manifest.model_dump_json(indent=2)
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, filename, status, review_policy, current_stage,
                        progress, retry_round, created_at, updated_at, error_message, manifest_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        status=excluded.status,
                        current_stage=excluded.current_stage,
                        progress=excluded.progress,
                        retry_round=excluded.retry_round,
                        updated_at=excluded.updated_at,
                        error_message=excluded.error_message,
                        manifest_json=excluded.manifest_json
                    """,
                    (
                        manifest.job_id,
                        manifest.filename,
                        manifest.status.value,
                        manifest.config.review_policy.value,
                        manifest.current_stage,
                        manifest.progress,
                        manifest.retry_round,
                        manifest.created_at,
                        manifest.updated_at,
                        manifest.error_message,
                        payload,
                    ),
                )
            jdir = self.job_dir(manifest.job_id)
            jdir.mkdir(parents=True, exist_ok=True)
            tmp_path = jdir / ".manifest.json.tmp"
            tmp_path.write_text(payload, encoding="utf-8")
            tmp_path.replace(jdir / "manifest.json")
        return manifest

    def get(self, job_id: str) -> JobManifest | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT manifest_json FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        return JobManifest.model_validate(json.loads(row["manifest_json"]))

    def list_summaries(self, limit: int = 50, offset: int = 0) -> list[JobSummary]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT job_id, filename, status, current_stage, progress,
                       retry_round, review_policy, created_at, updated_at, error_message
                FROM jobs
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [
            JobSummary(
                job_id=r["job_id"],
                filename=r["filename"],
                status=r["status"],
                current_stage=r["current_stage"],
                progress=r["progress"],
                retry_round=r["retry_round"],
                review_policy=r["review_policy"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                error_message=r["error_message"],
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_version(r: sqlite3.Row) -> RemakeVersionRecord:
        plan = RemakeArrangementPlan.model_validate(json.loads(r["arrangement_plan_json"]))
        raw_warnings = r["warnings_json"]
        try:
            warnings = [str(w) for w in json.loads(raw_warnings or "[]")]
        except Exception:
            warnings = []
        raw_ai = r["ai_provider"]
        ai_prov: Literal["gemini", "gpt63a"] | None = (
            "gemini" if raw_ai == "gemini" else ("gpt63a" if raw_ai == "gpt63a" else None)
        )
        return RemakeVersionRecord(
            version_id=str(r["version_id"]),
            job_id=str(r["job_id"]),
            version_name=str(r["version_name"]),
            timbre_mode=TimbreMode(r["timbre_mode"]),
            vocal_engine=VocalEngine(r["vocal_engine"]),
            vocal_model_or_ref=r["vocal_model_or_ref"],
            style_prompt=str(r["style_prompt"] or ""),
            ai_provider=ai_prov,
            transpose_semitones=int(r["transpose_semitones"]),
            bpm_scale=float(r["bpm_scale"]),
            humanize_style=HumanizeStyle(r["humanize_style"]),
            arrangement_plan=plan,
            output_format=RemakeOutputFormat(r["output_format"]),
            output_relpath=r["output_relpath"],
            measured_lufs=float(r["measured_lufs"]) if r["measured_lufs"] is not None else None,
            status=RemakeVersionStatus(r["status"]),
            warnings=warnings,
            error_message=r["error_message"],
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )

    def save_remake_version(self, record: RemakeVersionRecord) -> RemakeVersionRecord:
        record.updated_at = utc_now_iso()
        plan_json = record.arrangement_plan.model_dump_json(indent=2)
        warnings_json = json.dumps(record.warnings, ensure_ascii=False)
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO remake_versions (
                        version_id, job_id, version_name, timbre_mode, vocal_engine,
                        vocal_model_or_ref, style_prompt, ai_provider, transpose_semitones,
                        bpm_scale, humanize_style, arrangement_plan_json, output_format,
                        output_relpath, measured_lufs, status, warnings_json, error_message,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(version_id) DO UPDATE SET
                        version_name=excluded.version_name,
                        timbre_mode=excluded.timbre_mode,
                        vocal_engine=excluded.vocal_engine,
                        vocal_model_or_ref=excluded.vocal_model_or_ref,
                        style_prompt=excluded.style_prompt,
                        ai_provider=excluded.ai_provider,
                        transpose_semitones=excluded.transpose_semitones,
                        bpm_scale=excluded.bpm_scale,
                        humanize_style=excluded.humanize_style,
                        arrangement_plan_json=excluded.arrangement_plan_json,
                        output_format=excluded.output_format,
                        output_relpath=excluded.output_relpath,
                        measured_lufs=excluded.measured_lufs,
                        status=excluded.status,
                        warnings_json=excluded.warnings_json,
                        error_message=excluded.error_message,
                        updated_at=excluded.updated_at
                    """,
                    (
                        record.version_id,
                        record.job_id,
                        record.version_name,
                        record.timbre_mode.value,
                        record.vocal_engine.value,
                        record.vocal_model_or_ref,
                        record.style_prompt,
                        record.ai_provider,
                        record.transpose_semitones,
                        record.bpm_scale,
                        record.humanize_style.value,
                        plan_json,
                        record.output_format.value,
                        record.output_relpath,
                        record.measured_lufs,
                        record.status.value,
                        warnings_json,
                        record.error_message,
                        record.created_at,
                        record.updated_at,
                    ),
                )
            vdir = self.remake_version_dir(record.job_id, record.version_id)
            vdir.mkdir(parents=True, exist_ok=True)
            tmp_plan = vdir / ".arrangement_plan.json.tmp"
            tmp_plan.write_text(plan_json, encoding="utf-8")
            tmp_plan.replace(vdir / "arrangement_plan.json")
        return record

    def get_remake_version(self, job_id: str, version_id: str) -> RemakeVersionRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM remake_versions WHERE job_id = ? AND version_id = ?",
                (job_id, version_id),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_version(row)

    def list_remake_versions(self, job_id: str) -> list[RemakeVersionRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM remake_versions
                WHERE job_id = ?
                ORDER BY created_at DESC
                """,
                (job_id,),
            ).fetchall()
        return [self._row_to_version(r) for r in rows]

    def delete_remake_version(self, job_id: str, version_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM remake_versions WHERE job_id = ? AND version_id = ?",
                    (job_id, version_id),
                )
                deleted = cur.rowcount > 0
            vdir = self.remake_version_dir(job_id, version_id).resolve()
            remake_root = (self.job_dir(job_id) / "07_remake").resolve()
            if vdir.is_relative_to(remake_root) and vdir.exists():
                shutil.rmtree(vdir, ignore_errors=True)
        return deleted
