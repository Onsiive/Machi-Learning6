"""Halaman 03 — Manajemen Model & Registri."""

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
    status_badge_html,
)
from components.metrics import render_metric_row
from components.navigation import setup_page
from components.footer import render_footer
from components.tables import render_dataframe
from core.model_registry import (
    STATUS_AVAILABLE,
    STATUS_INCOMPLETE,
    STATUS_INCOMPATIBLE,
    STATUS_NOT_INTEGRATED,
    load_model_registry,
)


def main() -> None:
    setup_page("Manajemen Model")
    render_page_header(
        eyebrow="Registri Model",
        title="Manajemen Model",
        description=(
            "Inspeksi model prediksi CTR yang terdaftar secara internal, ketersediaan artefak, "
            "pipeline preprocessing, skema input wajib, serta status kompatibilitas."
        ),
    )

    models, warnings = load_model_registry()
    for w in warnings:
        st.warning(w)

    render_metric_row(
        [
            {"label": "Total Terdaftar", "value": str(len(models)), "subtext": "Entri di models_registry.json"},
            {"label": "Tersedia", "value": str(sum(1 for m in models if m.status == STATUS_AVAILABLE)), "subtext": "Siap untuk inferensi nyata"},
            {"label": "Tidak Lengkap", "value": str(sum(1 for m in models if m.status == STATUS_INCOMPLETE)), "subtext": "Menunggu artefak/skema"},
            {"label": "Belum / Tidak Kompatibel", "value": str(sum(1 for m in models if m.status in (STATUS_NOT_INTEGRATED, STATUS_INCOMPATIBLE))), "subtext": "Perlu integrasi adapter"},
        ]
    )

    if not models:
        render_empty_state(
            title="Belum Ada Model CTR Terdaftar",
            description=(
                "Registri model saat ini kosong karena fase integrasi model dilakukan secara terpisah "
                "oleh pengembang atau alur Codex. CTR.LAB tidak menampilkan metrik maupun model palsu."
            ),
            hint_lines=[
                "1. Simpan artefak model terlatih (.joblib / .pkl) ke dalam folder data/models/.",
                "2. Jika preprocessing terpisah dari pipeline model, simpan juga artefaknya di data/models/.",
                "3. Daftarkan metadata, skema input (input_schema), dan path artefak pada data/registry/models_registry.json.",
                "4. Opsional: sertakan berkas JSON hasil evaluasi agar muncul otomatis di halaman Analitik Model.",
                "5. Lihat contoh struktur lengkap pada data/registry/models_registry.template.json.",
            ],
        )
        render_footer()
        return

    render_section_heading("Daftar Registri", "Ringkasan Status Seluruh Model")
    summary_rows = [
        {
            "Model": m.name,
            "Versi": m.version,
            "Tipe": m.model_type,
            "Tugas": m.supported_task,
            "Status": m.status,
            "Artefak Model": "Ada" if m.artifact_exists else "Belum ada",
            "Preprocessor": (
                "Ada"
                if m.preprocessor_exists
                else ("Wajib — hilang" if m.requires_separate_preprocessor else "Bawaan pipeline / tidak perlu")
            ),
            "Evaluasi": "Ada" if m.evaluation_exists else "Belum ada",
        }
        for m in models
    ]
    render_dataframe(pd.DataFrame(summary_rows))

    render_section_heading("Detail Model", "Inspeksi Mendalam per Entri")
    model_labels = {f"{m.name} (v{m.version}) — {m.status}": m for m in models}
    chosen_label = st.selectbox("Pilih model untuk diperiksa", list(model_labels.keys()))
    m = model_labels[chosen_label]

    st.markdown(
        f"""
        <div class="ctr-glass-card" style="margin:0.6rem 0 1.2rem 0;">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.8rem;">
                <div>
                    <div style="font-size:0.74rem;letter-spacing:0.12em;text-transform:uppercase;color:#3C7F8B;font-weight:700;">
                        {m.model_type} • Versi {m.version}
                    </div>
                    <h3 style="margin:0.2rem 0 0.4rem 0;color:#102638;">{m.name}</h3>
                    <p style="margin:0;color:#395059;font-size:0.92rem;max-width:720px;line-height:1.6;">{m.description}</p>
                </div>
                <div>{status_badge_html(m.status)}</div>
            </div>
            <div style="margin-top:0.95rem;padding-top:0.85rem;border-top:1px solid rgba(60,127,139,0.16);font-size:0.86rem;color:#3B525B;">
                <strong>Catatan Status:</strong> {m.status_detail}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            f"""
            <div class="ctr-glass-card">
                <div class="ctr-explain-tag">Ketersediaan Artefak & Adapter</div>
                <div style="font-size:0.89rem;line-height:1.85;color:#2E454E;">
                    <div>• <strong>Tugas yang didukung:</strong> {m.supported_task}</div>
                    <div>• <strong>Kelas adapter:</strong> <code>{m.adapter_class}</code></div>
                    <div>• <strong>Artefak model:</strong> <code>{m.artifact_relative or '-'}</code> ({'Tersedia' if m.artifact_exists else 'Tidak ditemukan'})</div>
                    <div>• <strong>Preprocessing terpisah:</strong> <code>{m.preprocessor_relative or '-'}</code> ({'Wajib' if m.requires_separate_preprocessor else 'Opsional'})</div>
                    <div>• <strong>Metadata evaluasi:</strong> <code>{m.evaluation_relative or '-'}</code> ({'Tersedia' if m.evaluation_exists else 'Belum tersedia'})</div>
                    <div>• <strong>Dukungan probabilitas:</strong> {'Ya' if m.supports_probability else 'Tidak'}</div>
                    <div>• <strong>Threshold default:</strong> {m.default_threshold:.2f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="ctr-explain-tag" style="margin-bottom:0.45rem;">Skema Input Wajib (input_schema)</div>',
            unsafe_allow_html=True,
        )
        if m.input_schema:
            schema_df = pd.DataFrame(
                [
                    {
                        "Fitur": s.name,
                        "Tipe": s.dtype,
                        "Wajib": "Ya" if s.required else "Opsional",
                        "Deskripsi": s.description or "-",
                    }
                    for s in m.input_schema
                ]
            )
            render_dataframe(schema_df)
        else:
            st.caption("Skema input belum didefinisikan pada registri model ini.")


    render_footer()


if __name__ == "__main__":
    main()
