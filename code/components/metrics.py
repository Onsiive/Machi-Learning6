"""Komponen kartu metrik dengan angka tabular yang bersih."""

from __future__ import annotations

import html

import streamlit as st


def render_metric_row(items: list[dict[str, str]], columns: int | None = None) -> None:
    """Render satu baris kartu metrik responsif.

    Setiap item memiliki kunci: label, value, dan opsional subtext.
    """
    if not items:
        return
    n_cols = columns or min(len(items), 4)
    cols = st.columns(n_cols)
    for idx, item in enumerate(items):
        with cols[idx % n_cols]:
            sub_html = (
                f'<div class="ctr-metric-sub">{html.escape(item["subtext"])}</div>'
                if item.get("subtext")
                else ""
            )
            st.markdown(
                f"""
                <div class="ctr-metric-card">
                    <div class="ctr-metric-label">{html.escape(item['label'])}</div>
                    <div class="ctr-metric-value">{html.escape(item['value'])}</div>
                    {sub_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
