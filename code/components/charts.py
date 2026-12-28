"""Visualisasi Plotly interaktif bertema palet ethereal CTR.LAB."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.config import COLORS

_BASE_LAYOUT = dict(
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(248,251,250,0.65)",
    font=dict(family="Inter, sans-serif", color=COLORS["deep_ocean"], size=12),
    margin=dict(l=46, r=24, t=44, b=46),
    hoverlabel=dict(
        bgcolor=COLORS["midnight_navy"],
        font_color=COLORS["pearl_white"],
        bordercolor=COLORS["soft_turquoise"],
    ),
)


def _apply_theme(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(
        **_BASE_LAYOUT,
        height=height,
        title=dict(
            text=title,
            font=dict(family="Sora, sans-serif", size=15, color=COLORS["midnight_navy"]),
            x=0.01,
        )
        if title
        else None,
    )
    fig.update_xaxes(
        gridcolor="rgba(60,127,139,0.12)",
        zerolinecolor="rgba(60,127,139,0.22)",
        linecolor="rgba(60,127,139,0.2)",
    )
    fig.update_yaxes(
        gridcolor="rgba(60,127,139,0.12)",
        zerolinecolor="rgba(60,127,139,0.22)",
        linecolor="rgba(60,127,139,0.2)",
    )
    return fig


def chart_missing_values(missing_table: pd.DataFrame) -> go.Figure:
    top = missing_table.head(20).copy().sort_values("Persentase Hilang (%)", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top["Persentase Hilang (%)"],
            y=top["Kolom"],
            orientation="h",
            marker=dict(
                color=top["Persentase Hilang (%)"],
                colorscale=[[0, COLORS["soft_turquoise"]], [0.6, COLORS["ocean_blue"]], [1, COLORS["soft_coral"]]],
                line=dict(width=0),
            ),
            text=[f"{v:.1f}%" for v in top["Persentase Hilang (%)"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Hilang: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Persentase Nilai Hilang (%)", yaxis_title="")
    return _apply_theme(fig, "Persentase Nilai Hilang per Kolom", height=max(320, len(top) * 26 + 90))


def chart_numeric_histogram(series: pd.Series, column_name: str, bins: int = 30) -> go.Figure:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    fig = go.Figure(
        go.Histogram(
            x=clean,
            nbinsx=bins,
            marker=dict(color=COLORS["ocean_blue"], line=dict(color=COLORS["pearl_white"], width=0.8)),
            opacity=0.86,
            hovertemplate="Rentang: %{x}<br>Jumlah: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title=column_name, yaxis_title="Frekuensi", bargap=0.05)
    return _apply_theme(fig, f"Distribusi {column_name}")


def chart_categorical_bar(series: pd.Series, column_name: str, top_n: int = 15) -> go.Figure:
    clean = series.dropna().astype(str)
    vc = clean.value_counts().head(top_n).sort_values(ascending=True)
    fig = go.Figure(
        go.Bar(
            x=vc.values,
            y=vc.index,
            orientation="h",
            marker=dict(color=COLORS["soft_turquoise"], line=dict(color=COLORS["ocean_blue"], width=0.6)),
            hovertemplate="<b>%{y}</b><br>Jumlah: %{x:,}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Jumlah Baris", yaxis_title="")
    return _apply_theme(fig, f"Top {len(vc)} Kategori — {column_name}", height=max(320, len(vc) * 26 + 90))


def chart_correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            zmin=-1,
            zmax=1,
            colorscale=[
                [0.0, COLORS["soft_coral"]],
                [0.5, COLORS["pearl_white"]],
                [1.0, COLORS["deep_ocean"]],
            ],
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=10),
            hovertemplate="%{x} × %{y}<br>r = %{z:.3f}<extra></extra>",
        )
    )
    return _apply_theme(fig, "Korelasi Linear (Pearson)", height=max(400, len(corr) * 32 + 110))


def chart_target_distribution(series: pd.Series, target_col: str) -> go.Figure:
    vc = series.dropna().astype(str).value_counts()
    palette = [COLORS["ocean_blue"], COLORS["soft_coral"], COLORS["muted_lavender"], COLORS["soft_turquoise"]]
    fig = go.Figure(
        go.Bar(
            x=vc.index,
            y=vc.values,
            marker=dict(color=[palette[i % len(palette)] for i in range(len(vc))]),
            text=[f"{v:,} ({v / vc.sum() * 100:.1f}%)" for v in vc.values],
            textposition="outside",
            hovertemplate="Kelas %{x}: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title=f"Kelas Target ({target_col})", yaxis_title="Jumlah Baris")
    return _apply_theme(fig, f"Distribusi Label Target — {target_col}", height=360)


def chart_confusion_matrix(cm: list[list[int]], labels: tuple[str, str] = ("Tidak Klik (0)", "Klik (1)")) -> go.Figure:
    arr = np.asarray(cm)
    fig = go.Figure(
        go.Heatmap(
            z=arr,
            x=[f"Pred: {labels[0]}", f"Pred: {labels[1]}"],
            y=[f"Aktual: {labels[0]}", f"Aktual: {labels[1]}"],
            colorscale=[[0, COLORS["mist_aqua"]], [0.5, COLORS["ocean_blue"]], [1, COLORS["midnight_navy"]]],
            text=arr,
            texttemplate="%{text:,}",
            textfont=dict(size=15),
            hovertemplate="%{y}<br>%{x}<br>Jumlah: %{z:,}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_theme(fig, "Confusion Matrix", height=360)


def chart_roc_curve(fpr: list[float], tpr: list[float], auc_val: float | None = None) -> go.Figure:
    label = f"ROC (AUC = {auc_val:.4f})" if auc_val is not None else "Kurva ROC"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr, y=tpr, mode="lines", name=label,
            line=dict(color=COLORS["ocean_blue"], width=2.8),
            fill="tozeroy", fillcolor="rgba(145,204,199,0.22)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Acak (0.5)",
            line=dict(color=COLORS["cool_grey"], width=1.6, dash="dash"),
        )
    )
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return _apply_theme(fig, "Kurva ROC", height=360)


def chart_pr_curve(recall: list[float], precision: list[float], pr_auc: float | None = None) -> go.Figure:
    label = f"PR (AUC = {pr_auc:.4f})" if pr_auc is not None else "Kurva Precision–Recall"
    fig = go.Figure(
        go.Scatter(
            x=recall, y=precision, mode="lines", name=label,
            line=dict(color=COLORS["soft_coral"], width=2.8),
            fill="tozeroy", fillcolor="rgba(232,140,136,0.18)",
        )
    )
    fig.update_layout(xaxis_title="Recall", yaxis_title="Precision")
    return _apply_theme(fig, "Kurva Precision–Recall", height=360)


def chart_calibration_curve(mean_pred: list[float], frac_pos: list[float]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Kalibrasi Sempurna",
            line=dict(color=COLORS["cool_grey"], dash="dash", width=1.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mean_pred, y=frac_pos, mode="lines+markers", name="Model",
            line=dict(color=COLORS["deep_ocean"], width=2.4),
            marker=dict(size=8, color=COLORS["soft_coral"], line=dict(color="#FFFFFF", width=1.2)),
        )
    )
    fig.update_layout(xaxis_title="Rata-rata Probabilitas Prediksi", yaxis_title="Fraksi Positif Aktual")
    return _apply_theme(fig, "Kurva Kalibrasi Probabilitas", height=360)


def chart_feature_importance(items: list[dict[str, Any]], top_n: int = 18) -> go.Figure:
    df = pd.DataFrame(items)
    if df.empty or "feature" not in df.columns or "importance" not in df.columns:
        return go.Figure()
    df = df.sort_values("importance", ascending=False).head(top_n).sort_values("importance", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["importance"],
            y=df["feature"],
            orientation="h",
            marker=dict(
                color=df["importance"],
                colorscale=[[0, COLORS["muted_lavender"]], [0.5, COLORS["soft_turquoise"]], [1, COLORS["deep_ocean"]]],
            ),
            hovertemplate="<b>%{y}</b><br>Skor kepentingan: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Tingkat Kepentingan Fitur", yaxis_title="")
    return _apply_theme(fig, "Kepentingan Fitur (Feature Importance)", height=max(340, len(df) * 26 + 90))


def chart_probability_distribution(probs: pd.Series | list[float], threshold: float | None = None, title: str = "Distribusi Probabilitas CTR") -> go.Figure:
    fig = go.Figure(
        go.Histogram(
            x=probs,
            nbinsx=28,
            marker=dict(color=COLORS["ocean_blue"], line=dict(color=COLORS["pearl_white"], width=0.8)),
            opacity=0.85,
            hovertemplate="pCTR: %{x:.3f}<br>Jumlah: %{y:,}<extra></extra>",
        )
    )
    if threshold is not None:
        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color=COLORS["soft_coral"],
            line_width=2,
            annotation_text=f"Threshold {threshold:.2f}",
            annotation_position="top right",
        )
    fig.update_layout(xaxis_title="Probabilitas CTR (pCTR)", yaxis_title="Frekuensi", xaxis_range=[0, 1])
    return _apply_theme(fig, title, height=340)


def chart_model_comparison(df: pd.DataFrame, metric_col: str) -> go.Figure:
    sub = df[["Model", metric_col]].dropna()
    fig = go.Figure(
        go.Bar(
            x=sub["Model"],
            y=sub[metric_col],
            marker=dict(color=COLORS["ocean_blue"], line=dict(color=COLORS["pearl_white"], width=1)),
            text=[f"{v:.4f}" for v in sub[metric_col]],
            textposition="outside",
        )
    )
    fig.update_layout(xaxis_title="Model", yaxis_title=metric_col)
    return _apply_theme(fig, f"Perbandingan Model — {metric_col}", height=360)
