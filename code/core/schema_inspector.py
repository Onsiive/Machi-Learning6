"""Inspeksi skema, tipe data, missing value, duplikat, statistik, dan korelasi dinamis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.config import MAX_CORRELATION_COLS


@dataclass
class DatasetProfile:
    """Ringkasan statistik dan kualitas dataset yang dihitung langsung dari data aktual."""

    row_count: int
    column_count: int
    duplicate_count: int
    duplicate_pct: float
    total_missing: int
    missing_pct: float
    numeric_columns: list[str]
    categorical_columns: list[str]
    boolean_columns: list[str]
    datetime_columns: list[str]
    schema_table: pd.DataFrame
    missing_table: pd.DataFrame
    numeric_summary: pd.DataFrame
    categorical_summary: pd.DataFrame
    correlation_matrix: pd.DataFrame
    target_column: str | None
    target_is_declared: bool


def _detect_column_groups(
    df: pd.DataFrame,
) -> tuple[list[str], list[str], list[str], list[str]]:
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    boolean_cols: list[str] = []
    datetime_cols: list[str] = []

    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            boolean_cols.append(col)
        elif pd.api.types.is_datetime64_any_dtype(series):
            datetime_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols, boolean_cols, datetime_cols


def _friendly_dtype(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "Boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "Waktu/Tanggal"
    if pd.api.types.is_integer_dtype(series):
        return "Numerik (Bulat)"
    if pd.api.types.is_float_dtype(series):
        return "Numerik (Desimal)"
    return "Kategorikal / Teks"


def inspect_dataset(
    df: pd.DataFrame,
    declared_target: str | None = None,
    feature_descriptions: dict[str, str] | None = None,
) -> DatasetProfile:
    """Lakukan inspeksi skema menyeluruh tanpa mengasumsikan nama kolom tertentu."""
    row_count, col_count = df.shape
    descriptions = feature_descriptions or {}

    if row_count > 0:
        duplicate_count = int(df.duplicated().sum())
        duplicate_pct = (duplicate_count / row_count) * 100.0
    else:
        duplicate_count = 0
        duplicate_pct = 0.0

    total_cells = row_count * col_count
    total_missing = int(df.isna().sum().sum())
    missing_pct = (total_missing / total_cells * 100.0) if total_cells > 0 else 0.0

    num_cols, cat_cols, bool_cols, dt_cols = _detect_column_groups(df)

    # Tabel skema per kolom
    schema_rows = []
    missing_rows = []
    for col in df.columns:
        series = df[col]
        miss_n = int(series.isna().sum())
        miss_p = (miss_n / row_count * 100.0) if row_count > 0 else 0.0
        uniq_n = int(series.nunique(dropna=True))
        sample_vals = series.dropna().unique()[:3]
        sample_str = ", ".join(str(v) for v in sample_vals) if len(sample_vals) else "-"

        schema_rows.append(
            {
                "Kolom": col,
                "Tipe Logis": _friendly_dtype(series),
                "Dtype": str(series.dtype),
                "Nilai Unik": uniq_n,
                "Hilang": miss_n,
                "Hilang (%)": round(miss_p, 2),
                "Contoh Nilai": sample_str[:70],
                "Deskripsi": descriptions.get(col, "-"),
            }
        )
        missing_rows.append(
            {
                "Kolom": col,
                "Jumlah Hilang": miss_n,
                "Persentase Hilang (%)": round(miss_p, 2),
                "Terisi": row_count - miss_n,
            }
        )

    schema_table = pd.DataFrame(schema_rows)
    missing_table = pd.DataFrame(missing_rows).sort_values(
        by="Jumlah Hilang", ascending=False
    ).reset_index(drop=True)

    # Statistik deskriptif numerik
    if num_cols and row_count > 0:
        desc = df[num_cols].describe(percentiles=[0.25, 0.5, 0.75]).T.reset_index()
        desc = desc.rename(
            columns={
                "index": "Kolom",
                "count": "Jumlah",
                "mean": "Rata-rata",
                "std": "Simp. Baku",
                "min": "Min",
                "25%": "Q1 (25%)",
                "50%": "Median (50%)",
                "75%": "Q3 (75%)",
                "max": "Maks",
            }
        )
        numeric_summary = desc
    else:
        numeric_summary = pd.DataFrame()

    # Ringkasan kategorikal
    cat_summary_rows = []
    for col in cat_cols + bool_cols:
        series = df[col].dropna()
        if series.empty:
            top_val, top_freq, top_pct = "-", 0, 0.0
        else:
            vc = series.value_counts()
            top_val = str(vc.index[0])
            top_freq = int(vc.iloc[0])
            top_pct = (top_freq / len(series)) * 100.0
        cat_summary_rows.append(
            {
                "Kolom": col,
                "Kategori Unik": int(df[col].nunique(dropna=True)),
                "Modus": top_val,
                "Frekuensi Modus": top_freq,
                "Porsi Modus (%)": round(top_pct, 2),
                "Nilai Hilang": int(df[col].isna().sum()),
            }
        )
    categorical_summary = pd.DataFrame(cat_summary_rows)

    # Matriks korelasi numerik (Pearson) hanya bila >= 2 kolom numerik bervariansi
    valid_corr_cols = [
        c for c in num_cols if df[c].dropna().nunique() > 1
    ][:MAX_CORRELATION_COLS]
    if len(valid_corr_cols) >= 2 and row_count >= 2:
        corr = df[valid_corr_cols].corr(numeric_only=True)
        corr = corr.replace([np.inf, -np.inf], np.nan)
    else:
        corr = pd.DataFrame()

    # Identifikasi kolom target secara eksplisit (tidak menebak agresif)
    target_column: str | None = None
    target_is_declared = False
    if declared_target and declared_target in df.columns:
        target_column = declared_target
        target_is_declared = True

    return DatasetProfile(
        row_count=row_count,
        column_count=col_count,
        duplicate_count=duplicate_count,
        duplicate_pct=duplicate_pct,
        total_missing=total_missing,
        missing_pct=missing_pct,
        numeric_columns=num_cols,
        categorical_columns=cat_cols,
        boolean_columns=bool_cols,
        datetime_columns=dt_cols,
        schema_table=schema_table,
        missing_table=missing_table,
        numeric_summary=numeric_summary,
        categorical_summary=categorical_summary,
        correlation_matrix=corr,
        target_column=target_column,
        target_is_declared=target_is_declared,
    )
