"""

Models:
- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes

Minimum: 10 experiment runs
"""

from __future__ import annotations

import gc
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
)


# =========================================================
# 1. KONFIGURASI
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"
REPORTS_DIR = ROOT_DIR / "reports"

MLFLOW_DB_PATH = ROOT_DIR / "mlflow.db"

EXPERIMENT_NAME = "imdb-sentiment"
RANDOM_STATE = 42

LABEL_MAPPING = {
    "negative": 0,
    "positive": 1,
}

DATA_FILES = {
    "train": "cleaned_train.csv",
    "val": "cleaned_val.csv",
    "test": "cleaned_test.csv",
}


# =========================================================
# 2. KONFIGURASI 10 EKSPERIMEN
# =========================================================

EXPERIMENT_CONFIGS = [
    {
        "run_name": "LR_C05_unigram_15k",
        "algorithm": "Logistic Regression",
        "model_type": "logistic_regression",
        "max_features": 15000,
        "ngram_range": (1, 1),
        "C": 0.5,
    },
    {
        "run_name": "LR_C1_unigram_20k",
        "algorithm": "Logistic Regression",
        "model_type": "logistic_regression",
        "max_features": 20000,
        "ngram_range": (1, 1),
        "C": 1.0,
    },
    {
        "run_name": "LR_C1_bigram_20k",
        "algorithm": "Logistic Regression",
        "model_type": "logistic_regression",
        "max_features": 20000,
        "ngram_range": (1, 2),
        "C": 1.0,
    },
    {
        "run_name": "LR_C2_bigram_20k",
        "algorithm": "Logistic Regression",
        "model_type": "logistic_regression",
        "max_features": 20000,
        "ngram_range": (1, 2),
        "C": 2.0,
    },
    {
        "run_name": "SVM_C05_unigram_15k",
        "algorithm": "Linear SVM",
        "model_type": "linear_svm",
        "max_features": 15000,
        "ngram_range": (1, 1),
        "C": 0.5,
    },
    {
        "run_name": "SVM_C1_unigram_20k",
        "algorithm": "Linear SVM",
        "model_type": "linear_svm",
        "max_features": 20000,
        "ngram_range": (1, 1),
        "C": 1.0,
    },
    {
        "run_name": "SVM_C1_bigram_20k",
        "algorithm": "Linear SVM",
        "model_type": "linear_svm",
        "max_features": 20000,
        "ngram_range": (1, 2),
        "C": 1.0,
    },
    {
        "run_name": "NB_alpha01_unigram_15k",
        "algorithm": "Naive Bayes",
        "model_type": "naive_bayes",
        "max_features": 15000,
        "ngram_range": (1, 1),
        "alpha": 0.1,
    },
    {
        "run_name": "NB_alpha05_unigram_20k",
        "algorithm": "Naive Bayes",
        "model_type": "naive_bayes",
        "max_features": 20000,
        "ngram_range": (1, 1),
        "alpha": 0.5,
    },
    {
        "run_name": "NB_alpha1_bigram_20k",
        "algorithm": "Naive Bayes",
        "model_type": "naive_bayes",
        "max_features": 20000,
        "ngram_range": (1, 2),
        "alpha": 1.0,
    },
]


# =========================================================
# 3. MEMBACA DAN MEMVALIDASI DATASET
# =========================================================

def load_dataset(filename: str):
    """Membaca dataset hasil preprocessing."""

    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {file_path}\n"
            "Pastikan DVC repro sudah berhasil dijalankan."
        )

    df = pd.read_csv(file_path)

    required_columns = {"review", "sentiment"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{filename} harus memiliki kolom "
            "'review' dan 'sentiment'."
        )

    if df[["review", "sentiment"]].isnull().any().any():
        raise ValueError(
            f"{filename} memiliki missing values."
        )

    reviews = df["review"].astype(str).str.strip()

    if reviews.eq("").any():
        raise ValueError(
            f"{filename} memiliki review kosong."
        )

    labels = (
        df["sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(LABEL_MAPPING)
    )

    if labels.isnull().any():
        raise ValueError(
            f"Label sentiment tidak valid pada {filename}."
        )

    return reviews, labels.astype(int)


# =========================================================
# 4. INFORMASI VERSI DATA DAN GIT
# =========================================================

def get_data_hash() -> str:
    """Mengambil hash MD5 dari metadata DVC dataset mentah."""

    pointer_file = ROOT_DIR / "data" / "raw" / "IMDB Dataset.csv.dvc"

    if not pointer_file.exists():
        return "unknown"

    with open(pointer_file, "r", encoding="utf-8") as file:
        metadata = yaml.safe_load(file)

    outputs = metadata.get("outs", [])

    if not outputs:
        return "unknown"

    return str(outputs[0].get("md5", "unknown"))


def get_git_info():
    """Mengambil commit dan branch Git aktif."""

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )

    branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )

    return (
        commit.stdout.strip() if commit.returncode == 0 else "unknown",
        branch.stdout.strip() if branch.returncode == 0 else "unknown",
    )


# =========================================================
# 5. MEMBUAT MODEL
# =========================================================

def build_model(config: dict) -> Pipeline:
    """Membuat pipeline TF-IDF dan classifier."""

    model_type = config["model_type"]

    if model_type == "logistic_regression":
        classifier = LogisticRegression(
            C=config["C"],
            max_iter=1000,
            solver="liblinear",
            random_state=RANDOM_STATE,
        )

    elif model_type == "linear_svm":
        classifier = LinearSVC(
            C=config["C"],
            random_state=RANDOM_STATE,
        )

    elif model_type == "naive_bayes":
        classifier = MultinomialNB(
            alpha=config["alpha"],
        )

    else:
        raise ValueError(
            f"Model tidak dikenali: {model_type}"
        )

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=config["max_features"],
                ngram_range=config["ngram_range"],
                dtype=np.float32,
            ),
        ),
        ("classifier", classifier),
    ])

    return pipeline


# =========================================================
# 6. MENGHITUNG METRIK
# =========================================================

def calculate_metrics(y_true, y_pred, prefix: str):
    """Menghitung metrik evaluasi klasifikasi."""

    return {
        f"{prefix}_f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        f"{prefix}_accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        f"{prefix}_precision": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        f"{prefix}_recall": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
    }


# =========================================================
# 7. CONFUSION MATRIX
# =========================================================

def save_confusion_matrix(y_true, y_pred, output_path):
    """Membuat confusion matrix validation."""

    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["Negative", "Positive"],
        cmap="Blues",
        values_format="d",
    )

    display.ax_.set_title("Validation Confusion Matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(display.figure_)


# =========================================================
# 8. MEMBUAT PLOT PERBANDINGAN MODEL
# =========================================================

def create_comparison_artifacts(results):
    """Menyimpan tabel dan plot perbandingan eksperimen."""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "val_f1_macro",
        ascending=False,
    )

    csv_path = REPORTS_DIR / "model_comparison.csv"

    comparison.to_csv(csv_path, index=False)

    plot_path = REPORTS_DIR / "experiment_comparison.png"

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.barh(
        comparison["run_name"],
        comparison["val_f1_macro"],
    )

    ax.invert_yaxis()
    ax.set_xlabel("Validation Macro F1")
    ax.set_ylabel("Experiment Run")
    ax.set_title("MLflow Experiment Comparison")
    ax.set_xlim(0, 1)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")

    plt.close(fig)

    return comparison, csv_path, plot_path


# =========================================================
# 9. TRAINING DAN MLFLOW TRACKING
# =========================================================

def main():

    print("=" * 60)
    print("IMDB SENTIMENT CLASSIFICATION")
    print("MLflow Experiment Tracking")
    print("=" * 60)

    # Load datasets
    X_train, y_train = load_dataset(DATA_FILES["train"])
    X_val, y_val = load_dataset(DATA_FILES["val"])
    X_test, y_test = load_dataset(DATA_FILES["test"])

    print(f"\nTrain data : {len(X_train)}")
    print(f"Val data   : {len(X_val)}")
    print(f"Test data  : {len(X_test)}")

    # Dataset and Git metadata
    data_hash = get_data_hash()
    git_commit, git_branch = get_git_info()

    print(f"\nData hash  : {data_hash}")
    print(f"Git commit : {git_commit}")
    print(f"Git branch : {git_branch}")

    # Local MLflow tracking menggunakan SQLite
    tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []
    best_pipeline = None
    best_run_id = None
    best_val_f1 = -1.0
    best_config = None

    print("\nMemulai eksperimen MLflow...\n")

    # Run 10 experiments
    for index, config in enumerate(EXPERIMENT_CONFIGS, start=1):

        print(
            f"[{index}/{len(EXPERIMENT_CONFIGS)}] "
            f"Training: {config['run_name']}"
        )

        pipeline = build_model(config)

        with mlflow.start_run(
            run_name=config["run_name"]
        ):

            run_id = mlflow.active_run().info.run_id

            # Log parameters
            params = {
                "algorithm": config["algorithm"],
                "vectorizer": "TfidfVectorizer",
                "max_features": config["max_features"],
                "ngram_range": str(config["ngram_range"]),
                "random_state": RANDOM_STATE,
                "data_hash": data_hash,
                "git_commit": git_commit,
                "git_branch": git_branch,
            }

            if "C" in config:
                params["C"] = config["C"]

            if "alpha" in config:
                params["alpha"] = config["alpha"]

            if config["model_type"] == "logistic_regression":
                params["max_iter"] = 1000
                params["solver"] = "liblinear"

            mlflow.log_params(params)

            mlflow.set_tags({
                "algorithm": config["algorithm"],
                "data_version": data_hash,
                "git_commit": git_commit,
                "git_branch": git_branch,
                "project": "IMDb Sentiment Classification",
                "member_nim": "123450061",
            })

            # Training
            pipeline.fit(X_train, y_train)

            # Train and validation prediction
            train_predictions = pipeline.predict(X_train)
            val_predictions = pipeline.predict(X_val)

            # Calculate metrics
            train_metrics = calculate_metrics(
                y_train,
                train_predictions,
                "train",
            )

            val_metrics = calculate_metrics(
                y_val,
                val_predictions,
                "val",
            )

            all_metrics = {
                **train_metrics,
                **val_metrics,
            }

            mlflow.log_metrics(all_metrics)

            # Log validation confusion matrix
            with tempfile.TemporaryDirectory() as temp_dir:

                cm_path = Path(temp_dir) / "confusion_matrix.png"

                save_confusion_matrix(
                    y_val,
                    val_predictions,
                    cm_path,
                )

                mlflow.log_artifact(
                    str(cm_path),
                    artifact_path="confusion_matrix",
                )

            # Log model artifact (MLflow 3 API)
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
            )

            result = {
                "run_id": run_id,
                "run_name": config["run_name"],
                "algorithm": config["algorithm"],
                "val_f1_macro": val_metrics["val_f1_macro"],
                "val_accuracy": val_metrics["val_accuracy"],
                "val_precision": val_metrics["val_precision"],
                "val_recall": val_metrics["val_recall"],
                "train_f1_macro": train_metrics["train_f1_macro"],
            }

            results.append(result)

            current_f1 = val_metrics["val_f1_macro"]

            if current_f1 > best_val_f1:
                best_val_f1 = current_f1
                best_run_id = run_id
                best_pipeline = pipeline
                best_config = config.copy()

            print(
                f"    Train F1 : "
                f"{train_metrics['train_f1_macro']:.4f}"
            )
            print(
                f"    Val F1   : "
                f"{val_metrics['val_f1_macro']:.4f}"
            )
            print(f"    Run ID   : {run_id}\n")

        # Free memory, retain the best pipeline only
        del pipeline
        gc.collect()

    # =====================================================
    # 10. COMPARISON ARTIFACTS
    # =====================================================

    comparison, csv_path, plot_path = (
        create_comparison_artifacts(results)
    )

    # Attach final comparison to every experiment run
    for result in results:

        with mlflow.start_run(run_id=result["run_id"]):

            mlflow.log_artifact(
                str(csv_path),
                artifact_path="comparison",
            )

            mlflow.log_artifact(
                str(plot_path),
                artifact_path="comparison",
            )

    # =====================================================
    # 11. SELECT BEST MODEL AND TEST EVALUATION
    # =====================================================

    if best_pipeline is None or best_run_id is None:
        raise RuntimeError("Tidak ada model yang berhasil dilatih.")

    print("\n" + "=" * 60)
    print("MODEL TERBAIK BERDASARKAN VALIDATION F1")
    print("=" * 60)

    print(f"Algorithm : {best_config['algorithm']}")
    print(f"Run name  : {best_config['run_name']}")
    print(f"Val F1    : {best_val_f1:.4f}")
    print(f"Run ID    : {best_run_id}")

    # Test set is evaluated only once, after model selection
    test_predictions = best_pipeline.predict(X_test)

    test_f1 = float(
        f1_score(
            y_test,
            test_predictions,
            average="macro",
            zero_division=0,
        )
    )

    # Log test metric only to the selected best run
    best_info_path = REPORTS_DIR / "best_model_info.txt"

    best_info_path.write_text(
        f"Algorithm: {best_config['algorithm']}\n"
        f"Run name: {best_config['run_name']}\n"
        f"Run ID: {best_run_id}\n"
        f"Validation F1 Macro: {best_val_f1:.6f}\n"
        f"Test F1 Macro: {test_f1:.6f}\n"
        f"Data hash: {data_hash}\n"
        f"Git commit: {git_commit}\n",
        encoding="utf-8",
    )

    with mlflow.start_run(run_id=best_run_id):

        mlflow.log_metric(
            "test_f1_macro",
            test_f1,
        )

        mlflow.set_tag(
            "selected_by",
            "val_f1_macro",
        )

        mlflow.set_tag(
            "best_model",
            "true",
        )

        mlflow.log_artifact(
            str(best_info_path),
            artifact_path="best_model",
        )

    print(f"\nTest F1 Macro : {test_f1:.4f}")

    print("\nTabel perbandingan:")
    print(
        comparison[
            [
                "run_name",
                "algorithm",
                "val_f1_macro",
                "val_accuracy",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("SEMUA EKSPERIMEN SELESAI")
    print("=" * 60)

    print(f"Total runs       : {len(results)}")
    print(f"Best run ID      : {best_run_id}")
    print(f"Comparison CSV   : {csv_path}")
    print(f"Comparison plot  : {plot_path}")
    print(f"MLflow URI       : {mlflow.get_tracking_uri()}")

    print(
        "\nSimpan Best Run ID tersebut "
        "untuk diserahkan kepada Lia."
    )


# =========================================================
# 12. ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
