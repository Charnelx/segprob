import json
import os
import sqlite3
from pathlib import Path

import sqlite_vec

DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "segprob.db"


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def init_db() -> None:
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            description TEXT,
            settings_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS images (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            custom_settings_json TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
    )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id TEXT PRIMARY KEY,
            image_id TEXT NOT NULL UNIQUE,
            mask_path TEXT NOT NULL,
            boundaries_path TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            duration_seconds REAL NOT NULL,
            embeddings_blob BLOB,
            created_at TEXT NOT NULL,
            FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
        )
    """)

    cursor.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS embeddings USING vec0(
            result_id TEXT,
            image_id TEXT,
            embedding float[768],
            partition_key TEXT
        )
    """)

    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_images_project ON images(project_id)"
    )
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_results_image ON results(image_id)")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS batch_jobs (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            image_ids TEXT NOT NULL,
            export_formats TEXT NOT NULL,
            progress INTEGER NOT NULL DEFAULT 0,
            current_image TEXT,
            results TEXT NOT NULL DEFAULT '{}',
            error_msg TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
        )
    """)
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_batch_jobs_status ON batch_jobs(status)"
    )
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_batch_jobs_project ON batch_jobs(project_id)"
    )

    conn.commit()
    conn.close()


def close_db(conn: sqlite3.Connection) -> None:
    conn.close()


def create_batch_job(
    job_id: str, project_id: str, image_ids: list, export_formats: dict
) -> None:
    import time

    conn = get_db_connection()
    cursor = conn.cursor()
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    cursor.execute(
        """INSERT INTO batch_jobs
        (id, project_id, status, image_ids, export_formats, progress,
         current_image, results, error_msg, cancel_requested, created_at, updated_at)
        VALUES (?, ?, 'pending', ?, ?, 0, NULL, '{}', NULL, 0, ?, ?)""",
        (
            job_id,
            project_id,
            json.dumps(image_ids),
            json.dumps(export_formats),
            timestamp,
            timestamp,
        ),
    )
    conn.commit()
    conn.close()


def get_batch_job(job_id: str) -> dict | None:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM batch_jobs WHERE id = ?", (job_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def update_batch_job(job_id: str, **kwargs) -> None:
    import time

    if not kwargs:
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    set_clause = ", ".join(f"{k} = ?" for k in kwargs)
    values = list(kwargs.values()) + [timestamp, job_id]
    cursor.execute(
        f"UPDATE batch_jobs SET {set_clause}, updated_at = ? WHERE id = ?",
        values,
    )
    conn.commit()
    conn.close()


def list_active_batch_jobs(project_id: str | None = None) -> list:
    conn = get_db_connection()
    cursor = conn.cursor()
    if project_id:
        cursor.execute(
            "SELECT * FROM batch_jobs WHERE status IN ('pending', 'running') AND project_id = ?",
            (project_id,),
        )
    else:
        cursor.execute(
            "SELECT * FROM batch_jobs WHERE status IN ('pending', 'running')"
        )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def mark_stale_jobs_on_startup() -> int:
    import time

    conn = get_db_connection()
    cursor = conn.cursor()
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    cursor.execute(
        "UPDATE batch_jobs SET status = 'error', error_msg = ?, updated_at = ? WHERE status = 'running'",
        ("Server restarted — job interrupted", timestamp),
    )
    count = cursor.rowcount
    conn.commit()
    conn.close()
    return count


def reserve_image_for_processing(image_id: str) -> tuple[bool, dict | None]:
    """
    Atomically reserve an image for processing.

    Returns:
        tuple[bool, dict | None]: (success, image_data)
        - If success is True, the image was reserved and image_data contains the row.
        - If success is False, the image is already being processed or not found.
    """
    import time

    conn = get_db_connection()
    cursor = conn.cursor()
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ")

    cursor.execute(
        "UPDATE images SET status = 'processing', updated_at = ? WHERE id = ? AND status != 'processing'",
        (timestamp, image_id),
    )

    if cursor.rowcount == 0:
        conn.close()
        return False, None

    cursor.execute(
        """SELECT i.*, p.settings_json as project_settings_json
           FROM images i
           JOIN projects p ON i.project_id = p.id
           WHERE i.id = ?""",
        (image_id,),
    )
    row = cursor.fetchone()
    conn.commit()
    conn.close()

    return True, dict(row) if row else None


def mark_stale_images_on_startup() -> int:
    """Mark images stuck in 'processing' state as 'failed' on startup."""
    import time

    conn = get_db_connection()
    cursor = conn.cursor()
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    cursor.execute(
        "UPDATE images SET status = 'failed', error_message = ?, updated_at = ? WHERE status = 'processing'",
        ("Server restarted — processing interrupted", timestamp),
    )
    count = cursor.rowcount
    conn.commit()
    conn.close()
    return count
