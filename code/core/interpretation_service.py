"""Layanan penjelasan analitik 5-bagian (APA, CARA MEMBACA, MENGAPA PENTING, INTERPRETASI, KETERBATASAN)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class AnalyticalExplanation:
    """Struktur standar sistem penjelasan analitik CTR.LAB."""

    title: str
    what: str
    how_to_read: str
    why_it_matters: str
    interpretation: str
    limitations: str


def explain_missing_values(missing_table: pd.DataFrame, row_count: int) -> AnalyticalExplanation:
    """Hasilkan penjelasan data kosong berdasarkan nilai aktual."""
    if missing_table.empty or row_count <= 0:
        interp = "Interpretasi belum dapat dihasilkan karena dataset kosong atau belum dimuat."
    else:
        total_miss = int(missing_table["Jumlah Hilang"].sum())
        affected = missing_table[missing_table["Jumlah Hilang"] > 0]
        if total_miss == 0:
            interp = (
                f"Seluruh {row_count:,} baris pada dataset tidak memiliki nilai hilang (0%). "
                "Data berada dalam kondisi lengkap secara struktural untuk tahap eksplorasi dan pemodelan."
            )
        else:
            top_row = affected.iloc[0]
            interp = (
                f"Terdapat {len(affected)} kolom dengan nilai hilang. Kolom dengan kekosongan terbesar adalah "
                f"'{top_row['Kolom']}' ({int(top_row['Jumlah Hilang']):,} baris atau {top_row['Persentase Hilang (%)']:.2f}%). "
                "Kolom ini perlu ditinjau apakah kosong secara acak atau menyimpan makna perilaku tertentu."
            )

    return AnalyticalExplanation(
        title="Analisis Nilai Hilang (Missing Values)",
        what="Ringkasan jumlah dan persentase sel yang tidak terisi pada setiap kolom dataset.",
        how_to_read=(
            "Semakin panjang batang atau semakin tinggi persentase, semakin besar proporsi data yang "
            "kosong pada fitur tersebut. Bandingkan nilai hilang terhadap total baris dataset."
        ),
        why_it_matters=(
            "Dalam pemodelan CTR, nilai hilang yang tidak ditangani dapat menyebabkan error inferensi, "
            "bias estimasi probabilitas, atau hilangnya sinyal perilaku audiens (misalnya pengguna tanpa riwayat)."
        ),
        interpretation=interp,
        limitations=(
            "Pemeriksaan ini hanya mendeteksi nilai null/NaN standar. Placeholder seperti string kosong, "
            "'-', 'unknown', atau angka sentinal seperti -1 tidak otomatis terhitung sebagai missing value."
        ),
    )


def explain_numeric_distribution(series: pd.Series, column_name: str) -> AnalyticalExplanation:
    """Penjelasan distribusi numerik aktual berbasis statistik kuantil & skewness."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        interp = f"Interpretasi untuk kolom '{column_name}' belum dapat dibuat karena tidak ada nilai numerik valid."
    else:
        mean_val = float(clean.mean())
        median_val = float(clean.median())
        std_val = float(clean.std()) if len(clean) > 1 else 0.0
        min_val = float(clean.min())
        max_val = float(clean.max())
        skew = float(clean.skew()) if len(clean) > 2 else 0.0
        shape = (
            "cenderung condong ke kanan (right-skewed)"
            if skew > 0.5
            else "cenderung condong ke kiri (left-skewed)"
            if skew < -0.5
            else "relatif simetris"
        )
        interp = (
            f"Dari {len(clean):,} observasi valid pada '{column_name}', nilai berada pada rentang "
            f"{min_val:,.3f} hingga {max_val:,.3f} dengan rata-rata {mean_val:,.3f}, median {median_val:,.3f}, "
            f"dan simpangan baku {std_val:,.3f}. Bentuk distribusi {shape} (skewness {skew:.2f})."
        )

    return AnalyticalExplanation(
        title=f"Distribusi Numerik — {column_name}",
        what=f"Sebaran frekuensi nilai pada kolom numerik '{column_name}'.",
        how_to_read=(
            "Sumbu horizontal menunjukkan rentang nilai fitur; sumbu vertikal menunjukkan jumlah baris "
            "pada tiap interval. Puncak histogram menandai konsentrasi observasi tertinggi."
        ),
        why_it_matters=(
            "Mengetahui kemiringan (skewness) dan pencilan membantu menentukan apakah model memerlukan "
            "transformasi skala, log-transform, atau binning agar prediksi CTR lebih stabil."
        ),
        interpretation=interp,
        limitations=(
            "Histogram dipengaruhi pilihan jumlah bin dan tidak menampilkan hubungan sebab-akibat maupun "
            "interaksi fitur dengan probabilitas klik secara langsung."
        ),
    )


def explain_categorical_distribution(series: pd.Series, column_name: str) -> AnalyticalExplanation:
    """Penjelasan distribusi kategorikal aktual."""
    clean = series.dropna().astype(str)
    if clean.empty:
        interp = f"Interpretasi untuk kolom '{column_name}' belum tersedia karena seluruh nilai kosong."
    else:
        vc = clean.value_counts()
        top_cat = vc.index[0]
        top_pct = vc.iloc[0] / len(clean) * 100.0
        uniq = int(clean.nunique())
        interp = (
            f"Kolom '{column_name}' memiliki {uniq:,} kategori unik dari {len(clean):,} nilai valid. "
            f"Kategori paling dominan adalah '{top_cat}' dengan porsi {top_pct:.2f}% ({int(vc.iloc[0]):,} baris)."
        )

    return AnalyticalExplanation(
        title=f"Distribusi Kategorikal — {column_name}",
        what=f"Komposisi frekuensi kemunculan tiap kategori pada kolom '{column_name}'.",
        how_to_read=(
            "Bandingkan panjang batang antar kategori untuk melihat dominasi segmen atau keberadaan "
            "kategori langka (long tail). Grafik dibatasi ke kategori teratas agar tetap terbaca."
        ),
        why_it_matters=(
            "Dalam data iklan digital, kardinalitas tinggi dan kategori langka memengaruhi strategi "
            "encoding (one-hot, target encoding, atau frequency encoding) serta risiko overfitting."
        ),
        interpretation=interp,
        limitations=(
            "Jika kategori sangat banyak, hanya sebagian kategori teratas yang divisualisasikan sehingga "
            "segmen minoritas dengan CTR tinggi bisa tidak langsung tampak di grafik ringkasan."
        ),
    )


def explain_correlation_matrix(corr: pd.DataFrame) -> AnalyticalExplanation:
    """Penjelasan korelasi Pearson dari matriks aktual."""
    if corr.empty or corr.shape[0] < 2:
        interp = "Interpretasi korelasi belum dapat dihasilkan karena kolom numerik bervariansi kurang dari dua."
    else:
        pairs = []
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr.iloc[i, j]
                if pd.notna(val):
                    pairs.append((abs(float(val)), float(val), cols[i], cols[j]))
        if not pairs:
            interp = "Tidak ditemukan pasangan kolom numerik dengan korelasi terdefinisi."
        else:
            pairs.sort(reverse=True)
            _, best_val, c1, c2 = pairs[0]
            direction = "positif" if best_val >= 0 else "negatif"
            strength = (
                "kuat"
                if abs(best_val) >= 0.7
                else "sedang"
                if abs(best_val) >= 0.4
                else "lemah"
            )
            interp = (
                f"Korelasi linear terkuat teramati antara '{c1}' dan '{c2}' dengan nilai r = {best_val:.3f} "
                f"(hubungan {direction} {strength})."
            )

    return AnalyticalExplanation(
        title="Matriks Korelasi Numerik (Pearson)",
        what="Ukuran kekuatan dan arah hubungan linear antar pasangan kolom numerik.",
        how_to_read=(
            "Nilai berkisar dari -1 (berlawanan arah sempurna) hingga +1 (searah sempurna). "
            "Warna mendekati putih menandakan tidak ada hubungan linear berarti (mendekati 0)."
        ),
        why_it_matters=(
            "Korelasi tinggi antar fitur dapat menandakan redundansi (multikolinearitas), sementara "
            "korelasi terhadap kolom target memberi petunjuk awal sinyal prediktif."
        ),
        interpretation=interp,
        limitations=(
            "Korelasi Pearson hanya menangkap hubungan linear dan tidak menunjukkan kausalitas. "
            "Pola non-linear pada perilaku klik bisa bernilai r ≈ 0 meski sebenarnya informatif."
        ),
    )


def explain_target_distribution(series: pd.Series, target_col: str) -> AnalyticalExplanation:
    """Penjelasan keseimbangan kelas target."""
    clean = series.dropna()
    if clean.empty:
        interp = f"Interpretasi target '{target_col}' belum tersedia karena tidak ada nilai valid."
    else:
        vc = clean.value_counts()
        top_label = vc.index[0]
        top_pct = vc.iloc[0] / len(clean) * 100.0
        if len(vc) == 2:
            min_label = vc.index[-1]
            min_pct = vc.iloc[-1] / len(clean) * 100.0
            ratio = vc.iloc[0] / max(vc.iloc[-1], 1)
            interp = (
                f"Target biner '{target_col}' memiliki {len(clean):,} label valid: kelas '{top_label}' "
                f"sebanyak {int(vc.iloc[0]):,} ({top_pct:.2f}%) dan kelas '{min_label}' sebanyak "
                f"{int(vc.iloc[-1]):,} ({min_pct:.2f}%), rasio ketidakseimbangan sekitar {ratio:.2f}:1."
            )
        else:
            interp = (
                f"Target '{target_col}' memiliki {len(vc)} nilai unik dari {len(clean):,} baris. "
                f"Kelas terbanyak adalah '{top_label}' ({top_pct:.2f}%)."
            )

    return AnalyticalExplanation(
        title=f"Distribusi Target — {target_col}",
        what=f"Proporsi label aktual pada kolom target '{target_col}'.",
        how_to_read=(
            "Bandingkan tinggi atau persentase tiap kelas. Pada kasus CTR, kelas klik (1) biasanya jauh "
            "lebih jarang dibandingkan tidak klik (0)."
        ),
        why_it_matters=(
            "Ketidakseimbangan kelas menentukan metrik evaluasi yang tepat: akurasi saja dapat menyesatkan, "
            "sehingga PR-AUC, ROC-AUC, Log Loss, dan penyesuaian threshold sangat penting."
        ),
        interpretation=interp,
        limitations=(
            "Distribusi ini mencerminkan sampel dataset saat ini; CTR di produksi dapat bergeser seiring "
            "waktu, musim, audiens, dan perubahan strategi penayangan iklan."
        ),
    )


def explain_metric(metric_key: str, label: str, value: float | None) -> AnalyticalExplanation:
    """Penjelasan analitik terstruktur untuk satu metrik evaluasi model."""
    guides = {
        "accuracy": (
            "Proporsi prediksi yang benar (baik klik maupun tidak klik) dari seluruh sampel evaluasi.",
            "Rentang 0 hingga 1 (atau 0–100%). Semakin tinggi semakin banyak tebakan tepat.",
            "Memberikan gambaran umum ketepatan klasifikasi bila distribusi kelas cukup seimbang.",
            "Sangat mudah menyesatkan pada data CTR yang timpang (misalnya CTR 2% membuat model 'selalu 0' tampak akurat 98%).",
        ),
        "precision": (
            "Dari seluruh tayangan yang diprediksi akan diklik, berapa porsi yang benar-benar diklik.",
            "Rentang 0 hingga 1. Nilai tinggi berarti false positive rendah.",
            "Penting saat anggaran iklan terbatas dan salah menargetkan audiens menimbulkan biaya tinggi.",
            "Tidak memperhitungkan klik aktual yang gagal tertangkap model (false negative).",
        ),
        "recall": (
            "Dari seluruh klik aktual yang terjadi, berapa porsi yang berhasil ditangkap oleh model.",
            "Rentang 0 hingga 1. Nilai tinggi berarti model minim melewatkan peluang klik.",
            "Krusial ketika tujuan kampanye adalah menjaring sebanyak mungkin audiens berpotensi tinggi.",
            "Dapat dinaikkan secara artifisial dengan menurunkan threshold, namun biasanya mengorbankan precision.",
        ),
        "f1_score": (
            "Rata-rata harmonis antara Precision dan Recall pada threshold klasifikasi yang digunakan.",
            "Rentang 0 hingga 1; nilai tinggi hanya tercapai bila Precision dan Recall sama-sama baik.",
            "Berguna sebagai satu indikator keseimbangan antara efisiensi target dan cakupan klik.",
            "Bergantung penuh pada threshold tertentu dan tidak mengevaluasi kualitas peringkat probabilitas.",
        ),
        "roc_auc": (
            "Probabilitas model memberi skor lebih tinggi pada contoh klik dibanding tidak klik secara acak.",
            "Rentang 0,5 (acak) hingga 1,0 (sempurna), independen terhadap pilihan threshold.",
            "Standar utama membandingkan daya diskriminasi lintas model prediksi CTR.",
            "Bisa tampak terlalu optimistis ketika kelas negatif (tidak klik) sangat mendominasi.",
        ),
        "pr_auc": (
            "Luas di bawah kurva Precision–Recall untuk seluruh variasi threshold probabilitas.",
            "Rentang 0 hingga 1; bandingkan dengan baseline berupa prevalensi kelas positif (CTR rata-rata).",
            "Sangat sensitif dan jujur untuk menilai performa pada dataset CTR yang tidak seimbang.",
            "Tidak langsung menunjukkan apakah angka probabilitas model sudah terkalibrasi secara akurat.",
        ),
        "log_loss": (
            "Rata-rata penalti logaritmik atas deviasi antara probabilitas prediksi dan label aktual.",
            "Rentang ≥ 0; semakin rendah nilainya, semakin akurat dan terkalibrasi prediksi probabilitas.",
            "Sangat krusial dalam bidding periklanan (eCPM = bid × pCTR) yang membutuhkan probabilitas presisi.",
            "Sensitif terhadap prediksi ekstrem yang salah (misalnya sangat yakin klik padahal tidak).",
        ),
        "brier_score": (
            "Rata-rata kuadrat selisih antara probabilitas prediksi CTR dan hasil biner aktual (0 atau 1).",
            "Rentang 0 (sempurna) hingga 1; semakin mendekati 0 semakin baik.",
            "Menilai sekaligus ketajaman dan kalibrasi probabilitas model secara intuitif.",
            "Kurang menghukum kesalahan ekstrem dibandingkan Log Loss pada kelas sangat langka.",
        ),
    }
    what, how, why, limit = guides.get(
        metric_key,
        (
            f"Metrik evaluasi '{label}'.",
            "Bandingkan nilai metrik dengan baseline atau model pembanding.",
            "Membantu mengukur kualitas prediksi CTR secara objektif.",
            "Pastikan meninjau beberapa metrik sekaligus sebelum menyimpulkan keunggulan model.",
        ),
    )
    if value is None:
        interp = f"Nilai {label} belum tersedia pada artefak evaluasi model ini sehingga belum dapat diinterpretasikan."
    else:
        interp = f"Hasil evaluasi aktual mencatat {label} = {value:.4f} pada dataset uji yang terdaftar."

    return AnalyticalExplanation(
        title=f"Metrik Evaluasi — {label}",
        what=what,
        how_to_read=how,
        why_it_matters=why,
        interpretation=interp,
        limitations=limit,
    )


def explain_prediction_output(
    mean_prob: float | None,
    min_prob: float | None,
    max_prob: float | None,
    positive_rate: float | None,
    threshold: float | None,
    record_count: int,
) -> AnalyticalExplanation:
    """Penjelasan hasil inferensi CTR aktual."""
    if mean_prob is not None:
        thr_txt = f" dengan threshold klasifikasi {threshold:.2f}" if threshold is not None else ""
        rate_txt = (
            f" Proporsi prediksi kelas klik mencapai {positive_rate * 100:.2f}%."
            if positive_rate is not None
            else ""
        )
        interp = (
            f"Model memproses {record_count:,} baris data nyata{thr_txt}. Probabilitas CTR rata-rata "
            f"tercatat {mean_prob * 100:.2f}% (rentang {min_prob * 100:.2f}% hingga {max_prob * 100:.2f}%).{rate_txt}"
        )
    else:
        interp = (
            f"Model memproses {record_count:,} baris data tanpa keluaran probabilitas (hanya label kelas). "
            "Interpretasi skor peluang CTR tidak dapat dihasilkan untuk model ini."
        )

    return AnalyticalExplanation(
        title="Interpretasi Hasil Prediksi CTR",
        what="Estimasi peluang atau kelas terjadinya klik berdasarkan fitur input dan bobot model terlatih.",
        how_to_read=(
            "Probabilitas CTR 0,10 (10%) berarti model mengestimasi sekitar 10 klik dari 100 tayangan "
            "serupa. Threshold menentukan batas probabilitas untuk memetakan skor menjadi label biner."
        ),
        why_it_matters=(
            "Memahami distribusi skor membantu tim analitik memprioritaskan segmen iklan, mengatur "
            "threshold sesuai biaya kampanye, dan mendeteksi anomali distribusi."
        ),
        interpretation=interp,
        limitations=(
            "Prediksi merupakan estimasi statistik dari pola data historis, bukan kepastian perilaku "
            "individu. Perubahan tren pasar atau kualitas data input dapat menurunkan akurasi."
        ),
    )
