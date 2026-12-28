"""Halaman 06 — Riwayat Prediksi CTR (SQLite Lokal)."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import pandas as pd
import streamlit as st

from components.cards import (
    render_empty_state,
    render_page_header,
    render_section_heading,
)
from components.metrics import render_metric_row
from components.navigation import setup_page
from components.footer import render_footer
from components.tables import render_dataframe
from core.history_service import (
    delete_history_entry,
    get_history_detail,
    list_prediction_history,
)


def main() -> None:
    setup_page("Riwayat Prediksi")
    render_page_header(
        eyebrow="Arsip Inferensi",
        title="Riwayat Prediksi",
        description=(
            "Telusuri, saring, urutkan, dan ekspor catatan sesi prediksi yang tersimpan "
            "secara lokal di dalam basis data SQLite CTR.LAB."
        ),
    )

    all_history = list_prediction_history()
    if all_history.empty:
        render_empty_state(
            title="Belum Ada Riwayat Prediksi Tercatat",
            description=(
                "Basis data SQLite lokal telah siap digunakan, tetapi belum ada sesi prediksi yang "
                "dijalankan. Setiap inferensi nyata di halaman Prediksi CTR akan tercatat otomatis di sini."
            ),
            hint_lines=[
                "Pastikan setidaknya satu model berstatus Tersedia pada Manajemen Model.",
                "Jalankan prediksi tunggal atau batch melalui halaman Prediksi CTR.",
                "Kembali ke halaman ini untuk meninjau ringkasan, detail sampel, dan mengekspor riwayat.",
            ],
        )
        render_footer()
        return

    # Filter & urutan
    f1, f2, f3 = st.columns([1.4, 1.1, 1.0])
    model_options = ["Semua"] + sorted(all_history["model_name"].dropna().unique().tolist())
    type_options = ["Semua"] + sorted(all_history["prediction_type"].dropna().unique().tolist())
    with f1:
        sel_model = st.selectbox("Filter berdasarkan model", model_options)
    with f2:
        sel_type = st.selectbox("Filter jenis prediksi", type_options)
    with f3:
        sel_sort = st.selectbox("Urutan waktu", ["Terbaru terlebih dahulu", "Terlama terlebih dahulu"])

    sort_order = "desc" if sel_sort.startswith("Terbaru") else "asc"
    filtered = list_prediction_history(
        model_filter=sel_model,
        type_filter=sel_type,
        sort_order=sort_order,
    )

    total_rows_pred = int(filtered["record_count"].fillna(0).sum()) if not filtered.empty else 0
    avg_prob = (
        filtered["mean_probability"].dropna().mean()
        if not filtered.empty and filtered["mean_probability"].notna().any()
        else None
    )

    render_metric_row(
        [
            {"label": "Jumlah Sesi", "value": f"{len(filtered):,}", "subtext": "Sesi sesuai filter"},
            {"label": "Total Baris Diprediksi", "value": f"{total_rows_pred:,}", "subtext": "Akumulasi inferensi"},
            {
                "label": "Rata-rata pCTR Sesi",
                "value": f"{avg_prob * 100:.2f}%" if avg_prob is not None else "-",
                "subtext": "Hanya sesi berprobabilitas",
            },
        ]
    )

    render_section_heading("Daftar Sesi", "Catatan Prediksi Tersimpan")
    display_df = filtered.rename(
        columns={
            "id": "ID",
            "timestamp": "Waktu",
            "model_name": "Model",
            "model_version": "Versi",
            "input_source": "Sumber Input",
            "prediction_type": "Jenis",
            "record_count": "Jumlah Baris",
            "threshold_used": "Threshold",
            "summary_text": "Ringkasan",
        }
    )[["ID", "Waktu", "Model", "Versi", "Sumber Input", "Jenis", "Jumlah Baris", "Threshold", "Ringkasan"]]
    render_dataframe(display_df)

    csv_export = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Ekspor Seluruh Riwayat Terfilter (CSV)",
        data=csv_export,
        file_name="riwayat_prediksi_ctr_lab.csv",
        mime="text/csv",
    )

    # Detail satu sesi
    render_section_heading("Detail Sesi", "Periksa Sampel Hasil Prediksi")
    id_options = filtered["id"].tolist()
    chosen_id = st.selectbox("Pilih ID sesi riwayat", id_options)
    detail = get_history_detail(int(chosen_id))
    if detail:
        st.markdown(
            f"""
            <div class="ctr-glass-card" style="margin-bottom:1rem;">
                <div class="ctr-explain-tag">Sesi #{detail['id']} • {detail.get('timestamp', '-')}</div>
                <div style="font-size:0.92rem;line-height:1.75;color:#2D444D;">
                    <div><strong>Model:</strong> {detail.get('model_name') or '-'} (v{detail.get('model_version') or '-'})</div>
                    <div><strong>Sumber Input:</strong> {detail.get('input_source') or '-'} • <strong>Jenis:</strong> {detail.get('prediction_type') or '-'}</div>
                    <div><strong>Ringkasan:</strong> {detail.get('summary_text') or '-'}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        samples = detail.get("sample_records") or []
        if samples:
            render_dataframe(pd.DataFrame(samples))
        else:
            st.caption("Tidak ada sampel baris tersimpan untuk sesi ini.")

        if st.button(f"Hapus Sesi #{detail['id']}", key=f"del_hist_{detail['id']}"):
            if delete_history_entry(int(detail["id"])):
                st.success(f"Sesi #{detail['id']} berhasil dihapus.")
                st.rerun()


    render_footer()


if __name__ == "__main__":
    main()
