
"""
Model:
- Logistic Regression

Features:
- Optuna TPE Sampler
- MLflow Nested Runs
- Parent Run and Child Runs
- Hyperparameter Optimization
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import optuna

from src.models.train import (
    ROOT_DIR,
    DATA_FILES,
    REPORTS_DIR,
    MLFLOW_DB_PATH,
    EXPERIMENT_NAME,
    RANDOM_STATE,
    load_dataset,
    get_data_hash,
    get_git_info,
    build_model,
    calculate_metrics,
    save_confusion_matrix,
)


# =========================================================
# 1. KONFIGURASI
# =========================================================

N_TRIALS = 15

MODEL_NAME = "Logistic Regression"

STUDY_NAME = "imdb-logistic-regression-tuning"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. KONFIGURASI MLFLOW
# =========================================================

def setup_mlflow():
    """Menggunakan database MLflow yang sama dengan train.py."""

    tracking_uri = (
        f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)


# =========================================================
# 3. MEMBUAT KONFIGURASI MODEL DARI OPTUNA
# =========================================================

def create_trial_config(trial):
    """Menentukan hyperparameter yang akan dicari Optuna."""

    C = trial.suggest_float(
        "C",
        0.1,
        5.0,
        log=True,
    )

    max_features = trial.suggest_categorical(
        "max_features",
        [15000, 20000, 25000],
    )

    ngram_type = trial.suggest_categorical(
        "ngram_type",
        ["unigram", "bigram"],
    )

    ngram_range = (
        (1, 1) if ngram_type == "unigram"
        else (1, 2)
    )

    return {
        "run_name": f"OPTUNA_LR_trial_{trial.number + 1:02d}",
        "algorithm": MODEL_NAME,
        "model_type": "logistic_regression",
        "C": C,
        "max_features": max_features,
        "ngram_range": ngram_range,
    }


# =========================================================
# 4. MEMBUAT OBJECTIVE FUNCTION
# =========================================================

def create_objective(
    X_train,
    y_train,
    X_val,
    y_val,
    data_hash,
    git_commit,
    git_branch,
    best_pipeline_holder,
):
    """
    Objective function untuk Optuna.

    Setiap trial akan menjadi child run MLflow.
    Tujuan optimasi adalah memaksimalkan validation F1 macro.
    """

    def objective(trial):

        config = create_trial_config(trial)

        print(
            f"\nTrial {trial.number + 1}/{N_TRIALS}"
        )

        print(f"Run       : {config['run_name']}")
        print(f"C         : {config['C']:.6f}")
        print(f"Features  : {config['max_features']}")
        print(f"N-gram    : {config['ngram_range']}")

        start_time = time.perf_counter()

        # Membuat model
        pipeline = build_model(config)

        # Membuat child run di bawah parent run
        with mlflow.start_run(
            run_name=config["run_name"],
            nested=True,
        ) as child_run:

            run_id = child_run.info.run_id

            # ---------------------------------------------
            # Logging parameters
            # ---------------------------------------------

            mlflow.log_params({
                "algorithm": MODEL_NAME,
                "model_type": "logistic_regression",
                "C": config["C"],
                "max_features": config["max_features"],
                "ngram_range": str(config["ngram_range"]),
                "random_state": RANDOM_STATE,
                "max_iter": 1000,
                "solver": "liblinear",
                "data_hash": data_hash,
                "git_commit": git_commit,
                "git_branch": git_branch,
            })

            mlflow.set_tags({
                "project": "IMDb Sentiment Classification",
                "member_nim": "123450061",
                "experiment_type": "optuna_hyperparameter_tuning",
                "algorithm": MODEL_NAME,
                "data_version": data_hash,
                "git_commit": git_commit,
                "git_branch": git_branch,
            })

            # ---------------------------------------------
            # Training
            # ---------------------------------------------

            pipeline.fit(X_train, y_train)

            train_predictions = pipeline.predict(X_train)

            val_predictions = pipeline.predict(X_val)

            # ---------------------------------------------
            # Calculate metrics
            # ---------------------------------------------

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

            metrics = {
                **train_metrics,
                **val_metrics,
            }

            elapsed_time = time.perf_counter() - start_time

            metrics["training_time_seconds"] = float(
                elapsed_time
            )

            mlflow.log_metrics(metrics)

            mlflow.set_tag(
                "trial_number",
                str(trial.number + 1),
            )

            # Simpan run ID ke metadata Optuna
            trial.set_user_attr(
                "mlflow_run_id",
                run_id,
            )

            # Simpan konfigurasi terbaik di memori
            current_f1 = val_metrics["val_f1_macro"]

            if (
                best_pipeline_holder["pipeline"] is None
                or current_f1 > best_pipeline_holder["score"]
            ):
                best_pipeline_holder["pipeline"] = pipeline
                best_pipeline_holder["score"] = current_f1

            print(
                f"Train F1 : "
                f"{train_metrics['train_f1_macro']:.4f}"
            )

            print(
                f"Val F1   : {current_f1:.4f}"
            )

            print(
                f"Run ID   : {run_id}"
            )

            print(
                f"Duration : {elapsed_time:.2f} seconds"
            )

        del pipeline
        del train_predictions
        del val_predictions

        gc.collect()

        # Objective Optuna
        return current_f1

    return objective


# =========================================================
# 5. VISUALISASI OPTIMIZATION HISTORY
# =========================================================

def save_optimization_history(study, output_path):
    """Membuat grafik perkembangan skor setiap trial."""

    completed_trials = [
        trial for trial in study.trials
        if trial.value is not None
    ]

    trial_numbers = [
        trial.number + 1
        for trial in completed_trials
    ]

    scores = [
        trial.value
        for trial in completed_trials
    ]

    best_scores = np.maximum.accumulate(scores)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        trial_numbers,
        scores,
        marker="o",
        label="Trial Validation F1",
    )

    ax.plot(
        trial_numbers,
        best_scores,
        linestyle="--",
        label="Best Validation F1",
    )

    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation F1 Macro")
    ax.set_title("Optuna Optimization History")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)


# =========================================================
# 6. MAIN OPTUNA TUNING
# =========================================================

def main():

    print("=" * 60)
    print("OPTUNA HYPERPARAMETER TUNING")
    print("IMDb Sentiment Classification")
    print("=" * 60)

    # Setup MLflow
    setup_mlflow()

    # ---------------------------------------------
    # Load train and validation data
    # ---------------------------------------------

    X_train, y_train = load_dataset(
        DATA_FILES["train"]
    )

    X_val, y_val = load_dataset(
        DATA_FILES["val"]
    )

    print(f"\nTrain data : {len(X_train)}")
    print(f"Val data   : {len(X_val)}")

    # Test set sengaja tidak digunakan dalam tuning.
    # Data test digunakan hanya untuk evaluasi final.

    # ---------------------------------------------
    # Metadata
    # ---------------------------------------------

    data_hash = get_data_hash()

    git_commit, git_branch = get_git_info()

    print(f"\nData hash  : {data_hash}")
    print(f"Git commit : {git_commit}")
    print(f"Git branch : {git_branch}")

    # ---------------------------------------------
    # Prepare best pipeline holder
    # ---------------------------------------------

    best_pipeline_holder = {
        "pipeline": None,
        "score": -1.0,
    }

    # ---------------------------------------------
    # Create Optuna study
    # ---------------------------------------------

    study = optuna.create_study(
        study_name=STUDY_NAME,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE,
        ),
    )

    # ---------------------------------------------
    # Parent MLflow run
    # ---------------------------------------------

    with mlflow.start_run(
        run_name="OPTUNA_LogisticRegression_Parent"
    ) as parent_run:

        parent_run_id = parent_run.info.run_id

        print(f"\nParent Run ID: {parent_run_id}")

        mlflow.log_params({
            "algorithm": MODEL_NAME,
            "optimizer": "Optuna TPE Sampler",
            "n_trials": N_TRIALS,
            "objective": "maximize val_f1_macro",
            "random_state": RANDOM_STATE,
            "data_hash": data_hash,
            "git_commit": git_commit,
            "git_branch": git_branch,
        })

        mlflow.set_tags({
            "project": "IMDb Sentiment Classification",
            "member_nim": "123450061",
            "experiment_type": "optuna_parent_run",
            "nested_runs": "true",
        })

        objective_function = create_objective(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            data_hash=data_hash,
            git_commit=git_commit,
            git_branch=git_branch,
            best_pipeline_holder=best_pipeline_holder,
        )

        # ---------------------------------------------
        # Run optimization
        # ---------------------------------------------

        print("\nMemulai proses Optuna...\n")

        study.optimize(
            objective_function,
            n_trials=N_TRIALS,
            gc_after_trial=True,
            show_progress_bar=False,
        )

        # ---------------------------------------------
        # Get best trial
        # ---------------------------------------------

        best_trial = study.best_trial

        best_params = best_trial.params

        best_value = best_trial.value

        best_run_id = best_trial.user_attrs[
            "mlflow_run_id"
        ]

        print("\n" + "=" * 60)
        print("OPTUNA BEST RESULT")
        print("=" * 60)

        print(f"Best Trial : {best_trial.number + 1}")
        print(f"Best F1    : {best_value:.4f}")
        print(f"Best Run   : {best_run_id}")

        print("\nBest Parameters:")

        for key, value in best_params.items():
            print(f"{key}: {value}")

        # ---------------------------------------------
        # Save Optuna trial results
        # ---------------------------------------------

        trials_df = study.trials_dataframe(
            attrs=("number", "value", "params", "state")
        )

        trials_csv = REPORTS_DIR / "optuna_trials.csv"

        trials_df.to_csv(
            trials_csv,
            index=False,
        )

        # ---------------------------------------------
        # Save optimization history
        # ---------------------------------------------

        history_path = (
            REPORTS_DIR / "optuna_optimization_history.png"
        )

        save_optimization_history(
            study,
            history_path,
        )

        # ---------------------------------------------
        # Best model information
        # ---------------------------------------------

        best_info_path = (
            REPORTS_DIR / "best_tuned_model_info.txt"
        )

        best_info_path.write_text(
            "OPTUNA BEST MODEL\n"
            "================\n"
            f"Algorithm: {MODEL_NAME}\n"
            f"Study name: {STUDY_NAME}\n"
            f"Parent run ID: {parent_run_id}\n"
            f"Best child run ID: {best_run_id}\n"
            f"Best trial: {best_trial.number + 1}\n"
            f"Best val_f1_macro: {best_value:.6f}\n"
            f"Best parameters: {best_params}\n"
            f"Data hash: {data_hash}\n"
            f"Git commit: {git_commit}\n"
            f"Git branch: {git_branch}\n",
            encoding="utf-8",
        )

        # ---------------------------------------------
        # Log parent metrics and artifacts
        # ---------------------------------------------

        mlflow.log_metric(
            "best_val_f1_macro",
            float(best_value),
        )

        mlflow.log_param(
            "best_child_run_id",
            best_run_id,
        )

        for key, value in best_params.items():
            mlflow.log_param(
                f"best_{key}",
                value,
            )

        mlflow.log_artifact(
            str(trials_csv),
            artifact_path="optuna_results",
        )

        mlflow.log_artifact(
            str(history_path),
            artifact_path="optuna_results",
        )

        mlflow.log_artifact(
            str(best_info_path),
            artifact_path="optuna_results",
        )

    # =====================================================
    # 7. LOG BEST TUNED MODEL TO BEST CHILD RUN
    # =====================================================

    best_pipeline = best_pipeline_holder["pipeline"]

    if best_pipeline is None:
        raise RuntimeError(
            "Optuna tidak menghasilkan model terbaik."
        )

    best_predictions = best_pipeline.predict(X_val)

    confusion_path = REPORTS_DIR / (
        "optuna_best_confusion_matrix.png"
    )

    save_confusion_matrix(
        y_val,
        best_predictions,
        confusion_path,
    )

    with mlflow.start_run(run_id=best_run_id):

        mlflow.set_tag(
            "best_tuned_model",
            "true",
        )

        mlflow.set_tag(
            "selected_by",
            "val_f1_macro",
        )

        # Simpan model terbaik pada child run
        mlflow.sklearn.log_model(
            best_pipeline,
            name="model",
        )

        mlflow.log_artifact(
            str(confusion_path),
            artifact_path="confusion_matrix",
        )

    # =====================================================
    # 8. FINAL SUMMARY
    # =====================================================

    print("\n" + "=" * 60)
    print("OPTUNA TUNING SELESAI")
    print("=" * 60)

    print(f"Total trials       : {len(study.trials)}")
    print(f"Parent Run ID      : {parent_run_id}")
    print(f"Best Child Run ID  : {best_run_id}")
    print(f"Best Validation F1 : {best_value:.4f}")

    print(f"\nBest parameters:")
    print(best_params)

    print("\nArtifacts:")
    print(f"Trials CSV   : {trials_csv}")
    print(f"History Plot : {history_path}")
    print(f"Best Info    : {best_info_path}")
    print(f"Confusion    : {confusion_path}")

    print("\nModel URI:")
    print(f"runs:/{best_run_id}/model")

    print(
        "\nSimpan Best Child Run ID untuk "
        "diserahkan kepada Lia."
    )

    # Lepaskan model dari memori
    del best_pipeline
    gc.collect()


if __name__ == "__main__":
    main()
