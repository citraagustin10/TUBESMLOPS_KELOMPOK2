import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

# Konfigurasi path
TRAIN_PATH = Path("data/processed/cleaned_train.csv")
NEW_BATCH_PATH = Path("data/processed/cleaned_new_batch.csv")
TEST_PATH = Path("data/processed/cleaned_test.csv")
DRIFT_SUMMARY_PATH = Path("reports/drift_summary.json")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

EXPERIMENT_NAME = "imdb-sentiment"
REGISTERED_MODEL_NAME = "imdb-sentiment-classifier"
MIN_F1_THRESHOLD = 0.85


def detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Mendeteksi kolom teks dan label secara otomatis."""
    text_col = next(
        (c for c in ["cleaned_review", "review", "text", "clean_text"] if c in df.columns),
        df.select_dtypes(include=["object"]).columns[0],
    )
    label_col = next(
        (c for c in ["sentiment", "label", "target"] if c in df.columns),
        None,
    )
    if label_col is None:
        raise ValueError("Tidak ditemukan kolom label (sentiment/label/target).")
    return text_col, label_col


def encode_labels(series: pd.Series) -> pd.Series:
    """Mengubah label teks (positive/negative) menjadi numerik (1/0) jika perlu."""
    if series.dtype == "object":
        return series.str.lower().str.strip().map({"positive": 1, "negative": 0})
    return series.astype(int)


def should_retrain(force: bool = False) -> bool:
    if force:
        print("[INFO] Mode --force aktif: retraining dijalankan tanpa menunggu drift.")
        return True
    if not DRIFT_SUMMARY_PATH.exists():
        print("[INFO] drift_summary.json tidak ditemukan. Jalankan drift.py terlebih dahulu.")
        return False
    with open(DRIFT_SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return bool(summary.get("retrain_recommended", False))


def run_retraining(force: bool = False) -> dict | None:
    if not should_retrain(force=force):
        print("=== KEPUTUSAN RETRAINING ===")
        print("Tidak ada drift signifikan. Retraining dilewati.")
        print("Gunakan perintah `python src/monitoring/retrain.py --force` jika ingin menjalankan paksa (demo).")
        return None

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Memuat data train, new_batch, dan test...")
    train_df = pd.read_csv(TRAIN_PATH)
    new_df = pd.read_csv(NEW_BATCH_PATH)
    test_df = pd.read_csv(TEST_PATH)

    text_col, label_col = detect_columns(train_df)
    combined_df = pd.concat([train_df, new_df], ignore_index=True)

    X_train = combined_df[text_col].fillna("").astype(str)
    y_train = encode_labels(combined_df[label_col])

    X_test = test_df[text_col].fillna("").astype(str)
    y_test = encode_labels(test_df[label_col])

    print(f"   - Total data latih gabungan : {len(combined_df)} baris")
    print(f"   - Total data uji            : {len(test_df)} baris")

    print("2. Melatih ulang pipeline (TF-IDF + LogisticRegression)...")
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    print("3. Mengevaluasi model pada data test...")
    y_pred = pipeline.predict(X_test)
    metrics = {
        "accuracy": float(round(accuracy_score(y_test, y_pred), 4)),
        "precision": float(round(precision_score(y_test, y_pred), 4)),
        "recall": float(round(recall_score(y_test, y_pred), 4)),
        "f1_score": float(round(f1_score(y_test, y_pred), 4)),
    }
    print(f"   - Accuracy  : {metrics['accuracy']:.4f}")
    print(f"   - Precision : {metrics['precision']:.4f}")
    print(f"   - Recall    : {metrics['recall']:.4f}")
    print(f"   - F1-Score  : {metrics['f1_score']:.4f}")

    # Simpan model lokal
    local_model_path = MODELS_DIR / "retrained_model.joblib"
    joblib.dump(pipeline, local_model_path)
    print(f"   - Model lokal disimpan di: {local_model_path}")

    print("4. Mencatat ke MLflow...")
    mlflow.set_experiment(EXPERIMENT_NAME)
    promoted = metrics["f1_score"] >= MIN_F1_THRESHOLD

    with mlflow.start_run(run_name="automated_retraining"):
        mlflow.log_param("model_type", "TFIDF + LogisticRegression")
        mlflow.log_param("train_samples", len(combined_df))
        mlflow.log_param("forced", force)
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        # Coba set alias challenger / champion jika MLflow mendukung
        try:
            client = mlflow.tracking.MlflowClient()
            versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
            if versions:
                latest_version = max(versions, key=lambda v: int(v.version)).version
                client.set_registered_model_alias(REGISTERED_MODEL_NAME, "challenger", latest_version)
                if promoted:
                    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", latest_version)
                    print(f"   - Model versi {latest_version} dipromosikan ke alias 'champion'!")
                else:
                    print(f"   - Model versi {latest_version} didaftarkan sebagai 'challenger'.")
        except mlflow.exceptions.MlflowException as e:
            print(f"   - [Catatan] Alias MLflow dilewati: {e}")

    summary = {
        "train_samples": len(combined_df),
        "test_samples": len(test_df),
        "metrics": metrics,
        "min_f1_threshold": MIN_F1_THRESHOLD,
        "promoted_to_champion": promoted,
        "local_model_path": str(local_model_path),
    }

    retrain_report_path = REPORTS_DIR / "retrain_summary.json"
    with open(retrain_report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"   - Ringkasan retraining disimpan di: {retrain_report_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated Retraining Pipeline")
    parser.add_argument("--force", action="store_true", help="Paksa retraining walau tidak ada drift")
    args = parser.parse_args()
    run_retraining(force=args.force)