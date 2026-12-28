# CTR.LAB

> **Predict the Click. Understand the Behavior.**
> *Dreamy outside. Analytical inside.*

**CTR.LAB** adalah platform analitik **Click-Through Rate (CTR)** berbasis web yang dibangun menggunakan **Python** dan **Streamlit**. Platform ini dirancang modular dan *reusable*—tidak dikunci pada satu dataset atau satu eksperimen tertentu—sehingga siap menampung berbagai dataset periklanan internal dan model prediksi CTR di masa mendatang.

---

## Kapabilitas Utama

1. **Eksplorasi Dataset (`02_Dataset_Explorer.py`)** — Penemuan otomatis berkas CSV/Parquet di `data/datasets/`, inspeksi skema dinamis, analisis nilai hilang, duplikat, statistik deskriptif, distribusi numerik & kategorikal, korelasi Pearson, dan distribusi target.
2. **Manajemen Model (`03_Model_Manager.py`)** — Registri model terstruktur dengan validasi artefak, preprocessor, skema input wajib (`input_schema`), dan status kompatibilitas (`Tersedia`, `Tidak Lengkap`, `Belum Terintegrasi`, `Tidak Kompatibel`).
3. **Prediksi CTR (`04_CTR_Prediction.py`)** — Formulir input dinamis yang menyesuaikan skema fitur model terpilih, prediksi tunggal maupun *batch* dari dataset internal, pengaturan *threshold*, interpretasi hasil, dan ekspor CSV.
4. **Analitik Model (`05_Model_Analytics.py`)** — Menampilkan metrik klasifikasi & kalibrasi (`Accuracy`, `Precision`, `Recall`, `F1-score`, `ROC-AUC`, `PR-AUC`, `Log Loss`, `Brier Score`), `Confusion Matrix`, kurva ROC, Precision–Recall, kalibrasi, *feature importance*, serta perbandingan lintas model hanya dari artefak evaluasi aktual.
5. **Riwayat Prediksi (`06_Prediction_History.py`)** — Penyimpanan lokal berbasis SQLite lengkap dengan filter, pengurutan, detail sampel, penghapusan sesi, dan ekspor CSV.
6. **Sistem Penjelasan Analitik 5-Bagian** — Setiap output utama disertai bagian **Apa yang Ditampilkan**, **Cara Membaca**, **Mengapa Penting**, **Interpretasi dari Data Aktual**, dan **Keterbatasan**.

---

## Teknologi

- **Antarmuka:** Python, Streamlit, Custom CSS, SVG
- **Data & ML:** Pandas, NumPy, Scikit-learn, XGBoost, Joblib, SciPy, PyArrow
- **Visualisasi:** Plotly, Matplotlib/Seaborn (opsional), Pillow
- **Penyimpanan:** SQLite lokal (`results/predictions/prediction_history.db`)
- **Pengujian:** Pytest

---

## Struktur Proyek

```text
CTR-LAB/
├── code/
│   ├── streamlit_app.py              # Beranda (landing page ethereal)
│   ├── pages/                        # 6 halaman fungsional
│   ├── core/                         # Konfigurasi, registri, adapter, layanan analitik & SQLite
│   ├── components/                   # Sidebar, header, kartu, grafik Plotly, penjelasan, footer
│   ├── styles/                       # theme.css, animations.css, custom.css
│   └── assets/                       # Aset visual WebP & SVG lokal
├── data/
│   ├── datasets/                     # Letakkan dataset CSV / Parquet di sini
│   ├── models/                       # Letakkan artefak model (.joblib) & evaluasi (.json) di sini
│   └── registry/                     # datasets_registry.json & models_registry.json (+ template)
├── results/
│   ├── figures/
│   ├── reports/
│   └── predictions/                  # prediction_history.db (SQLite)
├── environment/
│   └── requirements.txt
├── tests/                            # Unit test Pytest
├── .streamlit/config.toml
├── Dockerfile
└── run
```

---

## Menjalankan Secara Lokal

```bash
cd CTR-LAB
pip install -r environment/requirements.txt
chmod +x run
./run
```

Atau jalankan langsung dengan Streamlit:

```bash
streamlit run code/streamlit_app.py
```

---

## Menambahkan Dataset Internal

1. Letakkan berkas `.csv` atau `.parquet` ke dalam `data/datasets/`.
2. Dataset akan otomatis terdeteksi di halaman **Eksplorasi Dataset**.
3. Untuk menambahkan nama ramah, deskripsi, dan kolom target, tambahkan entri ke `data/registry/datasets_registry.json`:

```json
{
  "datasets": [
    {
      "id": "iklan_q4",
      "name": "Dataset Iklan Digital Q4",
      "file": "iklan_q4.parquet",
      "description": "Catatan tayangan dan klik kampanye kuartal keempat.",
      "target_column": "click",
      "source": "Internal",
      "version": "1.0.0"
    }
  ]
}
```

---

## Panduan Integrasi Model (Untuk Tahap Codex Berikutnya)

CTR.LAB menerapkan kontrak standar melalui [`BaseCTRModelAdapter`](code/core/model_adapter.py) dengan metode:
- `load_model()`
- `load_preprocessor()`
- `validate_schema(df)`
- `predict_proba(df)`
- `predict(df, threshold=None)`
- `get_metadata()`

Langkah integrasi model nyata:
1. Tempatkan artefak model (mis. `xgboost_ctr_v1.joblib`) ke `data/models/`.
2. Bila preprocessing tidak tergabung dalam `sklearn.pipeline.Pipeline`, tempatkan pula artefaknya di `data/models/` dan set `"requires_separate_preprocessor": true`.
3. Daftarkan entri model di `data/registry/models_registry.json` mengacu pada `data/registry/models_registry.template.json`.
4. Opsional: simpan JSON hasil evaluasi nyata di `data/models/` mengacu pada `data/registry/evaluation_artifact.template.json`, lalu isi kunci `"evaluation_path"`.
5. Pastikan status berubah menjadi **Tersedia** pada halaman **Manajemen Model**.

---

## Pengujian Otomatis

```bash
pytest -v
```

---

## Kesiapan Docker & Code Ocean

- Gunakan variabel lingkungan opsional `CTR_LAB_DATA_DIR` dan `CTR_LAB_RESULTS_DIR` bila struktur mount berbeda.
- Bangun dan jalankan kontainer:

```bash
docker build -t ctr-lab .
docker run -p 8501:8501 ctr-lab
```

---

## Pemecahan Masalah

- **Dataset tidak muncul:** pastikan ekstensi berkas adalah `.csv` atau `.parquet` dan berada di dalam `data/datasets/`.
- **Model berstatus Tidak Lengkap:** periksa apakah `artifact_path`, `preprocessor_path` (bila wajib), dan `input_schema` telah terisi dengan benar pada `data/registry/models_registry.json`.
- **Analitik Model kosong:** tambahkan berkas evaluasi JSON asli pada `evaluation_path`. CTR.LAB tidak memunculkan metrik tiruan.

---

*Watermark halus karya: Marcellio Cholik*
