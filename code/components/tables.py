"""Komponen tampilan tabel interaktif yang rapi dan konsisten."""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render_dataframe(df: pd.DataFrame, hide_index: bool = True, height: int | None = None) -> None:
    """Tampilkan DataFrame responsif dengan format aman."""
    if df.empty:
        st.info("Tidak ada data untuk ditampilkan.")
        return
    if height is None:
        st.dataframe(df, use_container_width=True, hide_index=hide_index)
    else:
        st.dataframe(df, use_container_width=True, hide_index=hide_index, height=height)
