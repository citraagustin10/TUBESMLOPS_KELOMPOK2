import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

# Konfigurasi path
REFERENCE_PATH = Path("data/processed/cleaned_train.csv")
CURRENT_PATH = Path("data/processed/cleaned_new_batch.csv")
REPORTS_DIR = Path("reports")
DRIFT_REPORT_HTML = REPORTS_DIR / "data_drift_report.html"
DRIFT_SUMMARY_JSON = REPORTS_DIR / "drift_summary.json"

PSI_THRESHOLD = 0.2


def detect_text_column(df: pd.DataFrame) -> str:
    """Mendeteksi kolom teks ulasan secara otomatis."""
    for col in ["cleaned_review", "review", "text", "clean_text"]:
        if col in df.columns:
            return col
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if not obj_cols:
        raise ValueError("Tidak ditemukan kolom teks pada dataset.")
    return obj_cols[0]


def extract_text_features(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """Mengekstrak fitur numerik dari teks untuk analisis drift."""
    texts = df[text_col].fillna("").astype(str)
    features = pd.DataFrame()
    features["char_length"] = texts.str.len()
    features["word_count"] = texts.str.split().str.len()
    features["avg_word_length"] = features["char_length"] / features["word_count"].replace(0, 1)
    return features


def calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Menghitung Population Stability Index (PSI) antara data referensi dan data baru."""
    breakpoints = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    eps = 1e-6
    expected_pct = (expected_counts / max(len(expected), 1)) + eps
    actual_pct = (actual_counts / max(len(actual), 1)) + eps

    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(round(psi_value, 4))


def interpret_psi(psi: float) -> str:
    if psi < 0.1:
        return "No significant drift"
    elif psi <= 0.2:
        return "Moderate drift"
    return "Significant drift (Retraining recommended)"


def run_drift_monitoring() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Membaca data referensi dan data baru...")
    ref_df = pd.read_csv(REFERENCE_PATH)
    cur_df = pd.read_csv(CURRENT_PATH)

    ref_text_col = detect_text_column(ref_df)
    cur_text_col = detect_text_column(cur_df)

    print(f"   - Referensi : {REFERENCE_PATH} ({len(ref_df)} baris, kolom='{ref_text_col}')")
    print(f"   - Data baru : {CURRENT_PATH} ({len(cur_df)} baris, kolom='{cur_text_col}')")

    print("2. Mengekstrak fitur teks...")
    ref_features = extract_text_features(ref_df, ref_text_col)
    cur_features = extract_text_features(cur_df, cur_text_col)

    print("3. Menghitung nilai PSI...")
    psi_scores = {}
    for col in ref_features.columns:
        score = calculate_psi(ref_features[col].values, cur_features[col].values)
        status = interpret_psi(score)
        psi_scores[col] = {"psi": score, "status": status}
        print(f"   - {col}: PSI = {score:.4f} ({status})")

    max_psi = max(item["psi"] for item in psi_scores.values())
    drift_detected = max_psi > PSI_THRESHOLD

    print("4. Membuat laporan HTML Evidently...")
    report = Report(metrics=[DataDriftPreset()])
    my_eval = report.run(reference_data=ref_features, current_data=cur_features)
    my_eval.save_html(str(DRIFT_REPORT_HTML))
    print(f"   - Laporan HTML disimpan di: {DRIFT_REPORT_HTML}")

    summary = {
        "reference_file": str(REFERENCE_PATH),
        "current_file": str(CURRENT_PATH),
        "psi_threshold": PSI_THRESHOLD,
        "psi_scores": psi_scores,
        "max_psi": max_psi,
        "drift_detected": drift_detected,
        "retrain_recommended": drift_detected,
    }

    with open(DRIFT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"   - Ringkasan JSON disimpan di: {DRIFT_SUMMARY_JSON}")

    print("\n=== KEPUTUSAN MONITORING ===")
    if drift_detected:
        print(f"TERDETEKSI DRIFT (max PSI = {max_psi:.4f} > {PSI_THRESHOLD}). Disarankan menjalankan retraining!")
    else:
        print(f"AMAN (max PSI = {max_psi:.4f} <= {PSI_THRESHOLD}). Belum perlu retraining.")

    return summary


if __name__ == "__main__":
    run_drift_monitoring()