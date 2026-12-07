from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.metrics import ConfusionMatrixDisplay

from src.models.train import (
    DATA_FILES,
    MLFLOW_DB_PATH,
    REPORTS_DIR,
    calculate_metrics,
    load_dataset,
)


# =====================================================
# KONFIGURASI
# =====================================================

BEST_RUN_ID = "a247249e7be14edd8820589173d12317"

MODEL_URI = f"runs:/{BEST_RUN_ID}/model"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# SETUP MLFLOW
# =====================================================

tracking_uri = (
    f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"
)

mlflow.set_tracking_uri(tracking_uri)

client = MlflowClient(tracking_uri=tracking_uri)


# =====================================================
# CEK RUN DAN MENCEGAH EVALUASI BERULANG
# =====================================================

run = client.get_run(BEST_RUN_ID)

if "test_f1_macro" in run.data.metrics:
    raise RuntimeError(
        "Run ini sudah memiliki test_f1_macro. "
        "Evaluasi dihentikan agar test set tidak "
        "digunakan berulang kali."
    )


# =====================================================
# LOAD MODEL DAN TEST DATA
# =====================================================

print("=" * 60)
print("FINAL TEST EVALUATION - OPTUNA BEST MODEL")
print("=" * 60)

print(f"Best Run ID : {BEST_RUN_ID}")

model = mlflow.sklearn.load_model(MODEL_URI)

X_test, y_test = load_dataset(DATA_FILES["test"])

print(f"Test data   : {len(X_test)}")


# =====================================================
# PREDICTION DAN METRICS
# =====================================================

predictions = model.predict(X_test)

test_metrics = calculate_metrics(
    y_test,
    predictions,
    "test",
)

print("\nTest Metrics:")

for name, value in test_metrics.items():
    print(f"{name}: {value:.4f}")


# =====================================================
# CONFUSION MATRIX
# =====================================================

confusion_path = (
    REPORTS_DIR / "optuna_test_confusion_matrix.png"
)

display = ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    labels=[0, 1],
    display_labels=["Negative", "Positive"],
    cmap="Blues",
    values_format="d",
)

display.ax_.set_title("Optuna Best Model - Test Confusion Matrix")
display.figure_.tight_layout()

display.figure_.savefig(
    confusion_path,
    dpi=150,
    bbox_inches="tight",
)

import matplotlib.pyplot as plt
plt.close(display.figure_)


# =====================================================
# SAVE TEST REPORT
# =====================================================

report_path = REPORTS_DIR / "best_tuned_test_results.txt"

report_content = [
    "OPTUNA BEST MODEL - TEST EVALUATION",
    "===================================",
    f"Best Run ID: {BEST_RUN_ID}",
    f"Test data size: {len(X_test)}",
    "",
    "Test Metrics:",
]

for name, value in test_metrics.items():
    report_content.append(f"{name}: {value:.6f}")

report_path.write_text(
    "\n".join(report_content),
    encoding="utf-8",
)


# =====================================================
# LOG METRICS DAN ARTIFACT KE MLFLOW
# =====================================================

for name, value in test_metrics.items():
    client.log_metric(
        BEST_RUN_ID,
        name,
        value,
    )

client.set_tag(
    BEST_RUN_ID,
    "test_evaluated",
    "true",
)

client.set_tag(
    BEST_RUN_ID,
    "evaluation_type",
    "final_tuned_model",
)

client.log_artifact(
    BEST_RUN_ID,
    str(confusion_path),
    artifact_path="test_evaluation",
)

client.log_artifact(
    BEST_RUN_ID,
    str(report_path),
    artifact_path="test_evaluation",
)


# =====================================================
# SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("TEST EVALUATION SELESAI")
print("=" * 60)

print(f"Best Run ID : {BEST_RUN_ID}")
print(f"Test F1     : {test_metrics['test_f1_macro']:.4f}")
print(f"Test Acc    : {test_metrics['test_accuracy']:.4f}")

print(f"\nReport     : {report_path}")
print(f"Confusion  : {confusion_path}")

print("\nTest metrics berhasil dicatat ke MLflow.")