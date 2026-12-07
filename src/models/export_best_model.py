
from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient

from src.models.train import (
    ROOT_DIR,
    MLFLOW_DB_PATH,
    EXPERIMENT_NAME,
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

BEST_RUN_ID = "a247249e7be14edd8820589173d12317"

MODEL_URI = f"runs:/{BEST_RUN_ID}/model"

OUTPUT_DIR = ROOT_DIR / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = OUTPUT_DIR / "imdb_sentiment_optuna_best.joblib"

METADATA_PATH = (
    OUTPUT_DIR / "imdb_sentiment_optuna_best_metadata.json"
)


# =====================================================
# 2. SETUP MLFLOW
# =====================================================

tracking_uri = (
    f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"
)

mlflow.set_tracking_uri(tracking_uri)

client = MlflowClient(tracking_uri=tracking_uri)


# =====================================================
# 3. VALIDATE BEST RUN
# =====================================================

print("=" * 60)
print("EXPORT OPTUNA BEST MODEL")
print("=" * 60)

run = client.get_run(BEST_RUN_ID)

if run.info.status != "FINISHED":
    raise RuntimeError("MLflow Run belum berstatus FINISHED.")

if "test_f1_macro" not in run.data.metrics:
    raise RuntimeError(
        "Test F1 belum ditemukan. Evaluasi model terlebih dahulu."
    )

if run.data.tags.get("test_evaluated") != "true":
    raise RuntimeError(
        "Run belum memiliki tag test_evaluated=true."
    )

print(f"Best Run ID : {BEST_RUN_ID}")
print(f"Validation F1: {run.data.metrics.get('val_f1_macro')}")
print(f"Test F1      : {run.data.metrics.get('test_f1_macro')}")


# =====================================================
# 4. LOAD AND EXPORT MODEL
# =====================================================

print("\nMemuat model dari MLflow...")

model = mlflow.sklearn.load_model(MODEL_URI)

print("Mengekspor model ke format Joblib...")

joblib.dump(
    model,
    MODEL_PATH,
    compress=3,
)

print(f"Model berhasil disimpan: {MODEL_PATH}")


# =====================================================
# 5. EXPORT MODEL METADATA
# =====================================================

metadata = {
    "model_name": "imdb-sentiment",
    "algorithm": "Logistic Regression",
    "experiment_name": EXPERIMENT_NAME,
    "run_id": BEST_RUN_ID,
    "model_uri": MODEL_URI,
    "framework": "scikit-learn",
    "artifact_file": MODEL_PATH.name,
    "params": run.data.params,
    "metrics": run.data.metrics,
    "tags": run.data.tags,
}

METADATA_PATH.write_text(
    json.dumps(metadata, indent=4, ensure_ascii=False),
    encoding="utf-8",
)

print(f"Metadata berhasil disimpan: {METADATA_PATH}")


# =====================================================
# 6. VERIFY EXPORTED FILES
# =====================================================

if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size == 0:
    raise RuntimeError("File model gagal dibuat atau kosong.")

if not METADATA_PATH.exists():
    raise RuntimeError("File metadata gagal dibuat.")

print("\n" + "=" * 60)
print("EXPORT COMPLETED")
print("=" * 60)

print(f"Model file    : {MODEL_PATH.name}")
print(f"Model size    : {MODEL_PATH.stat().st_size:,} bytes")
print(f"Metadata file : {METADATA_PATH.name}")
print(f"Best Run ID   : {BEST_RUN_ID}")

print("\nModel siap untuk dibagikan melalui DVC.")
