"""Komponen panel penjelasan analitik 5-bagian resmi CTR.LAB."""

from __future__ import annotations

import html

import streamlit as st

from core.interpretation_service import AnalyticalExplanation


def render_explanation(exp: AnalyticalExplanation, expanded: bool = False) -> None:
    """Render penjelasan analitik: APA, CARA MEMBACA, MENGAPA PENTING, INTERPRETASI, KETERBATASAN."""
    with st.expander(f"◈  Penjelasan Analitik — {exp.title}", expanded=expanded):
        st.markdown(
            f"""
            <div class="ctr-explain-grid">
                <div class="ctr-explain-box">
                    <div class="ctr-explain-tag">Apa yang Ditampilkan</div>
                    <div class="ctr-explain-text">{html.escape(exp.what)}</div>
                </div>
                <div class="ctr-explain-box">
                    <div class="ctr-explain-tag">Cara Membaca</div>
                    <div class="ctr-explain-text">{html.escape(exp.how_to_read)}</div>
                </div>
                <div class="ctr-explain-box">
                    <div class="ctr-explain-tag">Mengapa Penting</div>
                    <div class="ctr-explain-text">{html.escape(exp.why_it_matters)}</div>
                </div>
                <div class="ctr-explain-box">
                    <div class="ctr-explain-tag">Keterbatasan</div>
                    <div class="ctr-explain-text">{html.escape(exp.limitations)}</div>
                </div>
                <div class="ctr-explain-box ctr-explain-box-full">
                    <div class="ctr-explain-tag" style="color:#163A4A;">Interpretasi dari Data Aktual</div>
                    <div class="ctr-explain-text"><strong>{html.escape(exp.interpretation)}</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
