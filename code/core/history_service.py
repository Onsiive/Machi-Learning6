"""Layanan penyimpanan riwayat prediksi lokal berbasis SQLite."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from core.paths import HISTORY_DB_FILE
from core.prediction_service import PredictionResult


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_history_db(db_path: Path | None = None) -> Path:
    """Inisialisasi skema database SQLite secara aman (idempoten)."""
    target = (db_path or HISTORY_DB_FILE).resolve()
    with _connect(target) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_id TEXT,
                model_name TEXT,
                model_version TEXT,
                input_source TEXT,
                prediction_type TEXT,
                record_count INTEGER,
                threshold_used REAL,
                mean_probability REAL,
                min_probability REAL,
                max_probability REAL,
                positive_count INTEGER,
                positive_rate REAL,
                summary_text TEXT,
                sample_json TEXT
            )
            """
        )
        conn.commit()
    return target


def record_prediction_session(
    result: PredictionResult,
    db_path: Path | None = None,
    max_sample_rows: int = 50,
) -> int:
    """Simpan ringkasan dan sampel hasil prediksi ke SQLite."""
    target = init_history_db(db_path)
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    if result.mean_probability is not None:
        summary = (
            f"Rata-rata pCTR {result.mean_probability * 100:.2f}% "
            f"(min {result.min_probability * 100:.2f}%, maks {result.max_probability * 100:.2f}%)"
        )
        if result.positive_rate is not None:
            summary += f" • Positif {result.positive_rate * 100:.2f}%"
    else:
        summary = f"Prediksi kelas selesai untuk {result.record_count:,} baris (tanpa probabilitas)."

    sample_df = result.results_df.head(max_sample_rows).copy()
    sample_json = sample_df.to_json(orient="records", date_format="iso", force_ascii=False)

    with _connect(target) as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history (
                timestamp, model_id, model_name, model_version, input_source,
                prediction_type, record_count, threshold_used, mean_probability,
                min_probability, max_probability, positive_count, positive_rate,
                summary_text, sample_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                result.model_id,
                result.model_name,
                result.model_version,
                result.source_label,
                result.prediction_type,
                int(result.record_count),
                result.threshold_used,
                result.mean_probability,
                result.min_probability,
                result.max_probability,
                result.positive_count,
                result.positive_rate,
                summary,
                sample_json,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def list_prediction_history(
    db_path: Path | None = None,
    model_filter: str | None = None,
    type_filter: str | None = None,
    sort_order: str = "desc",
) -> pd.DataFrame:
    """Ambil daftar riwayat prediksi dengan filter dan pengurutan yang aman."""
    target = init_history_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if model_filter and model_filter != "Semua":
        clauses.append("model_name = ?")
        params.append(model_filter)
    if type_filter and type_filter != "Semua":
        clauses.append("prediction_type = ?")
        params.append(type_filter)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order_sql = "ASC" if sort_order.lower() == "asc" else "DESC"

    with _connect(target) as conn:
        rows = conn.execute(
            f"""
            SELECT id, timestamp, model_id, model_name, model_version, input_source,
                   prediction_type, record_count, threshold_used, mean_probability,
                   min_probability, max_probability, positive_count, positive_rate,
                   summary_text
            FROM prediction_history
            {where_sql}
            ORDER BY timestamp {order_sql}, id {order_sql}
            """,
            params,
        ).fetchall()

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


def get_history_detail(record_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Ambil detail lengkap termasuk sampel hasil prediksi untuk satu sesi."""
    target = init_history_db(db_path)
    with _connect(target) as conn:
        row = conn.execute(
            "SELECT * FROM prediction_history WHERE id = ?",
            (int(record_id),),
        ).fetchone()
    if row is None:
        return None
    detail = dict(row)
    raw_json = detail.get("sample_json")
    try:
        detail["sample_records"] = json.loads(raw_json) if raw_json else []
    except json.JSONDecodeError:
        detail["sample_records"] = []
    return detail


def delete_history_entry(record_id: int, db_path: Path | None = None) -> bool:
    """Hapus satu sesi riwayat prediksi berdasarkan ID."""
    target = init_history_db(db_path)
    with _connect(target) as conn:
        cur = conn.execute("DELETE FROM prediction_history WHERE id = ?", (int(record_id),))
        conn.commit()
        return cur.rowcount > 0
