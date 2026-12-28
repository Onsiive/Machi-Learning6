"""Halaman 04 — Prediksi CTR (Tunggal & Batch dari Dataset Internal)."""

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
    status_badge_html,
)
from components.charts import chart_probability_distribution
from components.explanations import render_explanation
from components.metrics import render_metric_row
from components.navigation import setup_page
from components.footer import render_footer
from components.tables import render_dataframe
from core.dataset_loader import load_dataset_entry
from core.dataset_registry import discover_datasets, format_file_size
from core.history_service import record_prediction_session
from core.interpretation_service import explain_prediction_output
from core.model_registry import get_available_models, load_model_registry
from core.prediction_service import PredictionResult, predict_batch, predict_single


def _display_result(res: PredictionResult, key_suffix: str) -> None:
    render_section_heading("Hasil Inferensi", f"{res.model_name} (v{res.model_version}) — {res.prediction_type}")

    if res.warnings:
        for w in res.warnings:
            st.warning(w)

    metric_items = [
        {"label": "Jumlah Baris", "value": f"{res.record_count:,}", "subtext": res.source_label},
    ]
    if res.supports_probability and res.mean_probability is not None:
        metric_items.append(
            {
                "label": "Rata-rata pCTR",
                "value": f"{res.mean_probability * 100:.2f}%",
                "subtext": f"Rentang {res.min_probability * 100:.2f}% – {res.max_probability * 100:.2f}%",
            }
        )
        if res.threshold_used is not None:
            metric_items.append(
                {
                    "label": "Threshold Aktif",
                    "value": f"{res.threshold_used:.2f}",
                    "subtext": "Batas keputusan kelas klik",
                }
            )
    if res.positive_rate is not None and res.positive_count is not None:
        metric_items.append(
            {
                "label": "Prediksi Kelas Klik",
                "value": f"{res.positive_rate * 100:.2f}%",
                "subtext": f"{res.positive_count:,} dari {res.record_count:,} baris",
            }
        )
    render_metric_row(metric_items)

    if res.supports_probability and res.record_count > 1:
        st.plotly_chart(
            chart_probability_distribution(
                res.results_df["Probabilitas_CTR"],
                threshold=res.threshold_used,
                title="Sebaran Probabilitas CTR Hasil Prediksi",
            ),
            use_container_width=True,
            theme=None,
        )

    render_explanation(
        explain_prediction_output(
            mean_prob=res.mean_probability,
            min_prob=res.min_probability,
            max_prob=res.max_probability,
            positive_rate=res.positive_rate,
            threshold=res.threshold_used,
            record_count=res.record_count,
        ),
        expanded=True,
    )

    render_dataframe(res.results_df.head(500))
    csv_bytes = res.results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh Hasil Prediksi (CSV)",
        data=csv_bytes,
        file_name=f"prediksi_{res.model_id}_{res.prediction_type.lower()}.csv",
        mime="text/csv",
        key=f"dl_{key_suffix}",
    )


def main() -> None:
    setup_page("Prediksi CTR")
    render_page_header(
        eyebrow="Inferensi Prediktif",
        title="Prediksi CTR",
        description=(
            "Hasilkan prediksi Click-Through Rate dari model terdaftar yang telah terverifikasi. "
            "Fitur prediksi diambil dari dataset internal sesuai skema model."
        ),
    )

    all_models, warnings = load_model_registry()
    for w in warnings:
        st.warning(w)

    available_models = get_available_models(all_models)
    if not available_models:
        render_empty_state(
            title="Belum Ada Model Siap Pakai untuk Prediksi",
            description=(
                "Prediksi CTR hanya diizinkan ketika artefak model, preprocessor (bila dibutuhkan), "
                "dan skema input (input_schema) telah lengkap dan tervalidasi."
            ),
            hint_lines=[
                "Pastikan artefak model berada di data/models/.",
                "Pastikan models_registry.json mencantumkan artifact_path dan input_schema yang valid.",
                "Tinjau status detail setiap entri di halaman Manajemen Model.",
                "Untuk keamanan, CTR.LAB tidak melakukan inferensi tiruan saat model belum tersedia.",
            ],
        )
        render_footer()
        return

    model_map = {f"{m.name} (v{m.version}) — {m.model_type}": m for m in available_models}
    selected_label = st.selectbox("Pilih model aktif", list(model_map.keys()))
    model = model_map[selected_label]

    st.markdown(
        f"""
        <div class="ctr-glass-card" style="margin:0.5rem 0 1rem 0;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;">
                <div>
                    <div class="ctr-explain-tag">{model.model_type} • v{model.version}</div>
                    <div style="font-size:0.93rem;color:#2E454E;">{model.description}</div>
                </div>
                <div>{status_badge_html(model.status)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    threshold: float | None = None
    if model.supports_probability:
        threshold = st.slider(
            "Threshold klasifikasi probabilitas CTR",
            min_value=0.05,
            max_value=0.95,
            value=float(model.default_threshold),
            step=0.01,
            help="Baris dengan probabilitas CTR ≥ threshold akan diklasifikasikan sebagai kelas positif (klik).",
        )
    else:
        st.info("Model ini tidak mendukung keluaran probabilitas (predict_proba); hanya label kelas yang dihasilkan.")

    tab_single, tab_batch = st.tabs(["Prediksi Tunggal", "Prediksi Batch (Dataset Internal)"])

    datasets, ds_warnings = discover_datasets()
    for warning in ds_warnings:
        st.warning(warning)
    avail_ds = [dataset for dataset in datasets if dataset.exists]

    with tab_single:
        render_section_heading("Sumber Internal", "Prediksi Satu Baris dari Dataset")
        if not avail_ds:
            st.info("Tambahkan dataset ke data/datasets/ untuk mengisi fitur otomatis.")
        else:
            single_ds = st.selectbox(
                "Pilih dataset untuk prediksi tunggal",
                avail_ds,
                index=next((i for i, d in enumerate(avail_ds) if d.relative_file == "test.csv"), 0),
                format_func=lambda dataset: dataset.relative_file,
                key="single_ds",
            )
            try:
                sample = load_dataset_entry(single_ds, max_rows=100).dataframe
                feature_names = [spec.name for spec in model.input_schema]
                missing = [spec.name for spec in model.input_schema if spec.required and spec.name not in sample]
                if sample.empty:
                    st.info("Dataset yang dipilih kosong.")
                elif missing:
                    st.warning(f"Kolom wajib tidak ditemukan: {', '.join(missing)}")
                else:
                    row = st.selectbox("Pilih baris sampel", range(1, len(sample) + 1))
                    features = sample.iloc[[row - 1]][[name for name in feature_names if name in sample]]
                    render_dataframe(features)
                    if st.button("Jalankan Prediksi CTR", type="primary", key="run_single"):
                        res = predict_single(
                            model,
                            features.to_dict("records")[0],
                            threshold=threshold,
                            source_label=f"{single_ds.name} — baris {row}",
                        )
                        rec_id = record_prediction_session(res)
                        st.success(f"Inferensi selesai dan tersimpan ke riwayat prediksi (ID #{rec_id}).")
                        _display_result(res, key_suffix="single")
            except Exception as exc:
                st.error(f"Gagal memproses prediksi tunggal: {exc}")

    with tab_batch:
        render_section_heading("Sumber Internal", "Jalankan Prediksi dari Dataset di data/datasets/")

        if not avail_ds:
            render_empty_state(
                title="Tidak Ada Dataset Internal untuk Prediksi Batch",
                description=(
                    "Letakkan dataset CSV atau Parquet di data/datasets/ yang memiliki kolom sesuai "
                    "skema fitur model terpilih. Fitur unggah publik tidak diaktifkan."
                ),
            )
        else:
            ds_map = {
                f"{d.name} [{d.file_format} • {format_file_size(d.size_bytes)}]": d
                for d in avail_ds
            }
            ds_label = st.selectbox("Pilih dataset sumber", list(ds_map.keys()), key="batch_ds")
            ds_entry = ds_map[ds_label]
            max_batch_rows = st.number_input(
                "Batas maksimum baris yang diprediksi",
                min_value=1,
                max_value=200_000,
                value=1_000,
                step=100,
            )
            if st.button("Jalankan Prediksi Batch", type="primary", key="run_batch"):
                try:
                    loaded = load_dataset_entry(ds_entry, max_rows=int(max_batch_rows))
                    res = predict_batch(
                        model,
                        loaded.dataframe,
                        source_label=ds_entry.name,
                        threshold=threshold,
                    )
                    rec_id = record_prediction_session(res)
                    st.success(
                        f"Prediksi batch selesai untuk {res.record_count:,} baris "
                        f"dan tersimpan ke riwayat (ID #{rec_id})."
                    )
                    _display_result(res, key_suffix="batch")
                except Exception as exc:
                    st.error(f"Gagal menjalankan prediksi batch: {exc}")


    render_footer()


if __name__ == "__main__":
    main()
