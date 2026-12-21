"""SQLite (WAL) job repository synced with filesystem manifest.json."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from musica.domain.models import JobManifest, JobSummary, utc_now_iso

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
"""


class JobRepository:
    """Thread-safe SQLite WAL repository with atomic manifest.json mirroring."""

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
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def job_dir(self, job_id: str) -> Path:
        return self._jobs_dir / job_id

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
            # Mirror manifest.json atomically to the job workspace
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
