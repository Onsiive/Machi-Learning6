"""Halaman 02 — Eksplorasi Dataset Internal."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import streamlit as st

from components.cards import (
    render_empty_state,
    render_page_header,
    render_section_heading,
)
from components.charts import (
    chart_categorical_bar,
    chart_correlation_heatmap,
    chart_missing_values,
    chart_numeric_histogram,
    chart_target_distribution,
)
from components.explanations import render_explanation
from components.metrics import render_metric_row
from components.navigation import setup_page
from components.footer import render_footer
from components.tables import render_dataframe
from core.config import MAX_PREVIEW_ROWS
from core.dataset_loader import load_dataset_entry
from core.dataset_registry import discover_datasets, format_file_size
from core.interpretation_service import (
    explain_categorical_distribution,
    explain_correlation_matrix,
    explain_missing_values,
    explain_numeric_distribution,
    explain_target_distribution,
)
from core.schema_inspector import inspect_dataset


def main() -> None:
    setup_page("Eksplorasi Dataset")
    render_page_header(
        eyebrow="Eksplorasi Data",
        title="Eksplorasi Dataset",
        description=(
            "Pilih dataset periklanan yang dikelola secara internal di data/datasets/ untuk memeriksa "
            "skema dinamis, kualitas data, distribusi fitur, korelasi, dan sebaran target."
        ),
    )

    entries, warnings = discover_datasets()
    for w in warnings:
        st.warning(w)

    available_entries = [e for e in entries if e.exists]
    missing_entries = [e for e in entries if not e.exists]

    if not available_entries:
        render_empty_state(
            title="Belum Ada Dataset Internal Tersedia",
            description=(
                "Direktori data/datasets/ saat ini belum memiliki berkas CSV atau Parquet yang siap dieksplorasi. "
                "CTR.LAB sengaja tidak menyertakan fitur unggah publik maupun data tiruan."
            ),
            hint_lines=[
                "Letakkan berkas dataset (.csv atau .parquet) ke dalam folder data/datasets/.",
                "Opsional: daftarkan metadata (nama, deskripsi, kolom target) di data/registry/datasets_registry.json.",
                "Muat ulang halaman ini agar dataset otomatis terdeteksi dan dapat dieksplorasi secara dinamis.",
            ],
        )
        if missing_entries:
            render_section_heading("Catatan Registri", "Entri Terdaftar Tanpa Berkas")
            for me in missing_entries:
                st.caption(f"• **{me.name}** (`{me.relative_file}`): {me.error or 'Berkas belum tersedia'}")
        render_footer()
        return

    # Pemilih dataset
    label_map = {
        f"{e.name}  [{e.file_format} • {format_file_size(e.size_bytes)}]": e
        for e in available_entries
    }
    selected_label = st.selectbox("Pilih dataset internal", list(label_map.keys()))
    selected_entry = label_map[selected_label]

    row_limit_opt = st.selectbox(
        "Batas baris yang dimuat untuk inspeksi",
        ["Semua baris", "50.000 baris pertama", "10.000 baris pertama"],
        index=0,
    )
    max_rows = (
        50_000
        if row_limit_opt.startswith("50.000")
        else 10_000
        if row_limit_opt.startswith("10.000")
        else None
    )

    selection = (selected_entry.relative_file, max_rows)
    if st.session_state.get("active_exploration") != selection:
        st.session_state.pop("active_exploration", None)
    if st.button("Mulai Eksplorasi", type="primary"):
        st.session_state["active_exploration"] = selection
    if st.session_state.get("active_exploration") != selection:
        render_footer()
        return

    try:
        loaded = load_dataset_entry(selected_entry, max_rows=max_rows)
    except Exception as exc:
        st.error(f"Dataset tidak dapat dimuat: {exc}")
        render_footer()
        return

    df = loaded.dataframe
    profile = inspect_dataset(
        df,
        declared_target=selected_entry.target_column,
        feature_descriptions=selected_entry.feature_descriptions,
    )

    # Metadata ringkas
    st.markdown(
        f"""
        <div class="ctr-glass-card" style="margin:0.8rem 0 1.2rem 0;">
            <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.8rem;align-items:center;">
                <div>
                    <div class="ctr-explain-tag">Metadata Dataset</div>
                    <h3 style="margin:0 0 0.25rem 0;color:#102638;">{selected_entry.name}</h3>
                    <div style="font-size:0.9rem;color:#3E555E;">{selected_entry.description}</div>
                </div>
                <div style="text-align:right;font-size:0.82rem;color:#486069;">
                    <div>Sumber: <strong>{selected_entry.source}</strong></div>
                    <div>Berkas: <code>{selected_entry.relative_file}</code></div>
                    <div>Target Registri: <strong>{selected_entry.target_column or 'Belum ditentukan'}</strong></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if loaded.truncated:
        st.info(
            f"Mode inspeksi cepat aktif: menampilkan {loaded.row_count:,} baris pertama dari berkas sumber."
        )

    render_metric_row(
        [
            {"label": "Jumlah Baris", "value": f"{profile.row_count:,}", "subtext": f"Memori: {loaded.memory_mb:.2f} MB"},
            {"label": "Jumlah Kolom", "value": f"{profile.column_count:,}", "subtext": f"{len(profile.numeric_columns)} numerik • {len(profile.categorical_columns)} kategorikal"},
            {"label": "Nilai Hilang", "value": f"{profile.missing_pct:.2f}%", "subtext": f"{profile.total_missing:,} sel kosong"},
            {"label": "Baris Duplikat", "value": f"{profile.duplicate_count:,}", "subtext": f"{profile.duplicate_pct:.2f}% dari total baris"},
        ]
    )

    tab_preview, tab_quality, tab_dist, tab_corr, tab_target = st.tabs(
        [
            "Pratinjau & Skema",
            "Kualitas & Statistik",
            "Distribusi Fitur",
            "Korelasi Numerik",
            "Distribusi Target",
        ]
    )

    with tab_preview:
        render_section_heading("Sampel Data", f"Pratinjau {min(MAX_PREVIEW_ROWS, len(df))} Baris Pertama")
        render_dataframe(df.head(MAX_PREVIEW_ROWS))
        render_section_heading("Inspeksi Skema", "Daftar Kolom, Tipe Data, dan Nilai Contoh")
        render_dataframe(profile.schema_table)

    with tab_quality:
        render_section_heading("Kualitas Data", "Analisis Nilai Hilang per Kolom")
        if not profile.missing_table.empty:
            fig_miss = chart_missing_values(profile.missing_table)
            st.plotly_chart(fig_miss, use_container_width=True, theme=None)
            render_explanation(explain_missing_values(profile.missing_table, profile.row_count), expanded=True)
            render_dataframe(profile.missing_table)

        render_section_heading("Statistik Deskriptif", "Ringkasan Fitur Numerik")
        if not profile.numeric_summary.empty:
            render_dataframe(profile.numeric_summary)
        else:
            st.info("Dataset ini tidak memiliki kolom numerik untuk dihitung statistik deskriptifnya.")

        render_section_heading("Ringkasan Kategori", "Kardinalitas & Modus Fitur Kategorikal")
        if not profile.categorical_summary.empty:
            render_dataframe(profile.categorical_summary)
        else:
            st.info("Dataset ini tidak memiliki kolom kategorikal atau boolean.")

    with tab_dist:
        c_num, c_cat = st.columns(2, gap="large")
        with c_num:
            render_section_heading("Numerik", "Histogram Distribusi")
            if profile.numeric_columns:
                num_col = st.selectbox("Pilih kolom numerik", profile.numeric_columns, key="dist_num_col")
                bins = st.slider("Jumlah bin", 10, 60, 30, key="dist_num_bins")
                st.plotly_chart(
                    chart_numeric_histogram(df[num_col], num_col, bins=bins),
                    use_container_width=True,
                    theme=None,
                )
                render_explanation(explain_numeric_distribution(df[num_col], num_col))
            else:
                st.info("Tidak ada kolom numerik tersedia.")

        with c_cat:
            render_section_heading("Kategorikal", "Frekuensi Kategori Teratas")
            cat_options = profile.categorical_columns + profile.boolean_columns
            if cat_options:
                cat_col = st.selectbox("Pilih kolom kategorikal", cat_options, key="dist_cat_col")
                top_n = st.slider("Jumlah kategori teratas", 5, 30, 15, key="dist_cat_top")
                st.plotly_chart(
                    chart_categorical_bar(df[cat_col], cat_col, top_n=top_n),
                    use_container_width=True,
                    theme=None,
                )
                render_explanation(explain_categorical_distribution(df[cat_col], cat_col))
            else:
                st.info("Tidak ada kolom kategorikal atau boolean tersedia.")

    with tab_corr:
        render_section_heading("Korelasi", "Matriks Korelasi Linear (Pearson)")
        if not profile.correlation_matrix.empty:
            st.plotly_chart(
                chart_correlation_heatmap(profile.correlation_matrix),
                use_container_width=True,
                theme=None,
            )
            render_explanation(explain_correlation_matrix(profile.correlation_matrix), expanded=True)
        else:
            st.info(
                "Matriks korelasi tidak dapat dihitung karena dataset memiliki kurang dari dua "
                "kolom numerik yang bervariansi."
            )

    with tab_target:
        render_section_heading("Target", "Sebaran Label Target")
        if profile.target_column:
            st.success(f"Kolom target dari registri teridentifikasi: **{profile.target_column}**")
            st.plotly_chart(
                chart_target_distribution(df[profile.target_column], profile.target_column),
                use_container_width=True,
                theme=None,
            )
            render_explanation(
                explain_target_distribution(df[profile.target_column], profile.target_column),
                expanded=True,
            )
        else:
            st.info(
                "Kolom target belum dideklarasikan di data/registry/datasets_registry.json. "
                "Anda dapat memilih kolom secara manual di bawah untuk inspeksi sementara."
            )
            cand_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 20]
            if cand_cols:
                manual_target = st.selectbox("Pilih kolom untuk ditinjau sebagai kandidat target", cand_cols)
                st.plotly_chart(
                    chart_target_distribution(df[manual_target], manual_target),
                    use_container_width=True,
                    theme=None,
                )
                render_explanation(explain_target_distribution(df[manual_target], manual_target))
            else:
                st.caption("Tidak ada kolom berkardinalitas ≤ 20 yang cocok ditampilkan sebagai distribusi kelas.")


    render_footer()


if __name__ == "__main__":
    main()
