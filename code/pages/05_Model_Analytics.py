"""Halaman 05 — Analitik & Evaluasi Model CTR."""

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
    chart_calibration_curve,
    chart_confusion_matrix,
    chart_feature_importance,
    chart_model_comparison,
    chart_pr_curve,
    chart_probability_distribution,
    chart_roc_curve,
)
from components.explanations import render_explanation
from components.metrics import render_metric_row
from components.navigation import setup_page
from components.footer import render_footer
from components.tables import render_dataframe
from core.evaluation_service import (
    SUPPORTED_METRICS,
    build_comparison_table,
    load_evaluation_bundle,
)
from core.interpretation_service import AnalyticalExplanation, explain_metric
from core.model_registry import load_model_registry


def main() -> None:
    setup_page("Analitik Model")
    render_page_header(
        eyebrow="Evaluasi Berbasis Bukti",
        title="Analitik Model",
        description=(
            "Tinjau metrik evaluasi, kurva diagnostik, kalibrasi probabilitas, kepentingan fitur, "
            "serta perbandingan lintas model hanya dari artefak evaluasi aktual yang terdaftar."
        ),
    )

    models, warnings = load_model_registry()
    for w in warnings:
        st.warning(w)

    if not models:
        render_empty_state(
            title="Belum Ada Artefak Evaluasi Model",
            description=(
                "Halaman ini hanya menampilkan metrik dan kurva yang berasal dari artefak evaluasi nyata. "
                "Saat belum ada model terdaftar, tidak ada skor performa yang ditampilkan."
            ),
            hint_lines=[
                "Daftarkan model pada data/registry/models_registry.json beserta kunci evaluation_path.",
                "Format JSON evaluasi mendukung: metrics, confusion_matrix, roc_curve, pr_curve, calibration_curve, feature_importance, dan probability_distribution.",
                "Lihat contoh lengkap pada data/registry/evaluation_artifact.template.json.",
            ],
        )
        render_footer()
        return

    bundles = [load_evaluation_bundle(m) for m in models]
    bundles_with_data = [b for b in bundles if b.has_artifact]

    if not bundles_with_data:
        render_empty_state(
            title="Model Terdaftar Belum Memiliki Artefak Evaluasi",
            description=(
                f"Terdapat {len(models)} entri model terdaftar, namun belum satu pun memiliki "
                "berkas evaluasi JSON yang tersedia dan valid."
            ),
            hint_lines=[
                "Tambahkan berkas JSON hasil evaluasi pada lokasi evaluation_path masing-masing model.",
                "CTR.LAB tidak menampilkan angka akurasi, ROC-AUC, atau kurva fiktif.",
            ],
        )
        render_footer()
        return

    tab_detail, tab_compare = st.tabs(["Evaluasi per Model", "Perbandingan Lintas Model"])

    with tab_detail:
        b_map = {f"{b.model_name} (v{b.model_version})": b for b in bundles_with_data}
        chosen_label = st.selectbox("Pilih model untuk dianalisis", list(b_map.keys()))
        bundle = b_map[chosen_label]

        if bundle.error:
            st.error(bundle.error)

        meta_parts = []
        if bundle.evaluation_dataset:
            meta_parts.append(f"Dataset uji: **{bundle.evaluation_dataset}**")
        if bundle.sample_count is not None:
            meta_parts.append(f"Sampel: **{bundle.sample_count:,}**")
        if bundle.evaluated_at:
            meta_parts.append(f"Tanggal: **{bundle.evaluated_at}**")
        if meta_parts:
            st.caption("  •  ".join(meta_parts))
        if bundle.notes:
            st.info(bundle.notes)

        # Metrik klasifikasi aktual
        render_section_heading("Metrik Evaluasi", "Skor Klasifikasi & Kalibrasi yang Tersedia")
        available_metric_cards = []
        available_metric_exps = []
        for key, label, _ in SUPPORTED_METRICS:
            if key in bundle.metrics:
                val = bundle.metrics[key]
                available_metric_cards.append({"label": label, "value": f"{val:.4f}"})
                available_metric_exps.append(explain_metric(key, label, val))

        if available_metric_cards:
            render_metric_row(available_metric_cards, columns=4)
            with st.expander("Lihat Penjelasan Lengkap Setiap Metrik", expanded=False):
                for exp in available_metric_exps:
                    st.markdown(f"**{exp.title}** — {exp.interpretation}")
                    st.caption(f"Apa: {exp.what} | Cara baca: {exp.how_to_read} | Keterbatasan: {exp.limitations}")
        else:
            st.info("Artefak evaluasi ini belum mencantumkan metrik numerik yang dikenali.")

        # Visualisasi Diagnostik
        row1_l, row1_r = st.columns(2, gap="large")
        with row1_l:
            if bundle.confusion_matrix:
                st.plotly_chart(chart_confusion_matrix(bundle.confusion_matrix), use_container_width=True, theme=None)
                render_explanation(
                    AnalyticalExplanation(
                        title="Confusion Matrix",
                        what="Matriks perbandingan prediksi kelas model terhadap label aktual.",
                        how_to_read="Diagonal utama menunjukkan prediksi benar (TN dan TP); luar diagonal adalah kesalahan (FP dan FN).",
                        why_it_matters="Menunjukkan jenis kesalahan dominan sehingga strategi threshold dapat disesuaikan dengan biaya bisnis.",
                        interpretation="Matriks menampilkan jumlah observasi aktual dari artefak evaluasi model terpilih.",
                        limitations="Hanya berlaku untuk satu titik threshold tertentu; ubah threshold dapat mengubah isi matriks secara signifikan.",
                    )
                )
        with row1_r:
            if bundle.roc_curve and bundle.roc_curve.get("fpr") and bundle.roc_curve.get("tpr"):
                st.plotly_chart(
                    chart_roc_curve(
                        bundle.roc_curve["fpr"],
                        bundle.roc_curve["tpr"],
                        bundle.metrics.get("roc_auc"),
                    ),
                    use_container_width=True,
                    theme=None,
                )
                render_explanation(explain_metric("roc_auc", "ROC-AUC", bundle.metrics.get("roc_auc")))

        row2_l, row2_r = st.columns(2, gap="large")
        with row2_l:
            if bundle.pr_curve and bundle.pr_curve.get("recall") and bundle.pr_curve.get("precision"):
                st.plotly_chart(
                    chart_pr_curve(
                        bundle.pr_curve["recall"],
                        bundle.pr_curve["precision"],
                        bundle.metrics.get("pr_auc"),
                    ),
                    use_container_width=True,
                    theme=None,
                )
                render_explanation(explain_metric("pr_auc", "PR-AUC", bundle.metrics.get("pr_auc")))
        with row2_r:
            if (
                bundle.calibration_curve
                and bundle.calibration_curve.get("mean_predicted")
                and bundle.calibration_curve.get("fraction_positive")
            ):
                st.plotly_chart(
                    chart_calibration_curve(
                        bundle.calibration_curve["mean_predicted"],
                        bundle.calibration_curve["fraction_positive"],
                    ),
                    use_container_width=True,
                    theme=None,
                )
                render_explanation(
                    AnalyticalExplanation(
                        title="Kurva Kalibrasi Probabilitas",
                        what="Perbandingan antara probabilitas rata-rata yang diprediksi model dan frekuensi klik aktual.",
                        how_to_read="Semakin dekat titik model dengan garis diagonal putus-putus, semakin terpercaya nilai probabilitas CTR-nya.",
                        why_it_matters="Kalibrasi krusial saat probabilitas CTR digunakan langsung untuk estimasi pendapatan atau bidding.",
                        interpretation="Menunjukkan seberapa selaras keyakinan model terhadap kejadian klik nyata pada dataset uji.",
                        limitations="Kurva bisa tampak tidak stabil pada bin probabilitas yang hanya memiliki sedikit sampel.",
                    )
                )

        if bundle.feature_importance:
            st.plotly_chart(chart_feature_importance(bundle.feature_importance), use_container_width=True, theme=None)
            top_feat = max(bundle.feature_importance, key=lambda x: float(x.get("importance", 0)))
            render_explanation(
                AnalyticalExplanation(
                    title="Kepentingan Fitur (Feature Importance)",
                    what="Kontribusi relatif setiap fitur dalam membentuk prediksi model.",
                    how_to_read="Semakin panjang batang, semakin besar peran fitur dalam keputusan model pada data evaluasi.",
                    why_it_matters="Membantu memahami faktor perilaku iklan yang dominan sekaligus mendeteksi potensi kebocoran fitur.",
                    interpretation=(
                        f"Fitur dengan skor kontribusi tertinggi pada model ini adalah '{top_feat.get('feature', '-')}' "
                        f"({float(top_feat.get('importance', 0)):.4f})."
                    ),
                    limitations="Feature importance tidak menyatakan hubungan sebab-akibat dan metode perhitungan dapat berbeda antar algoritma.",
                )
            )

        if bundle.probability_distribution and bundle.probability_distribution.get("values"):
            st.plotly_chart(
                chart_probability_distribution(
                    bundle.probability_distribution["values"],
                    title="Distribusi Probabilitas Evaluasi",
                ),
                use_container_width=True,
                theme=None,
            )

    with tab_compare:
        render_section_heading("Perbandingan Model", "Matriks Metrik Lintas Model Terdaftar")
        comp_df = build_comparison_table(bundles_with_data)
        if comp_df.empty or len(comp_df) < 2:
            st.info(
                "Perbandingan membutuhkan minimal dua model dengan artefak evaluasi JSON yang valid. "
                "CTR.LAB tidak menyatakan satu model lebih unggul tanpa bukti evaluasi yang sebanding."
            )
            if not comp_df.empty:
                render_dataframe(comp_df)
        else:
            render_dataframe(comp_df)
            metric_cols = [c for c in comp_df.columns if c not in ("Model", "Versi", "Dataset Evaluasi") and comp_df[c].notna().any()]
            if metric_cols:
                chosen_metric = st.selectbox("Pilih metrik untuk grafik perbandingan", metric_cols)
                st.plotly_chart(
                    chart_model_comparison(comp_df, chosen_metric),
                    use_container_width=True,
                    theme=None,
                )
                st.caption(
                    "Pastikan dataset evaluasi dan skema split antar model sama sebelum menarik kesimpulan "
                    "tentang model mana yang lebih baik."
                )


    render_footer()


if __name__ == "__main__":
    main()
