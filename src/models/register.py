
from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient


# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT_DIR / "models" / "imdb_sentiment_optuna_best.joblib"
)

METADATA_PATH = (
    ROOT_DIR / "models" / "imdb_sentiment_optuna_best_metadata.json"
)

MLFLOW_DB_PATH = ROOT_DIR / "mlflow.db"

EXPERIMENT_NAME = "imdb-sentiment"
REGISTERED_MODEL_NAME = "imdb-sentiment"
MODEL_ALIAS = "champion"


# =====================================================
# 2. SETUP MLFLOW
# =====================================================

def setup_mlflow():
    tracking_uri = (
        f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    return tracking_uri


# =====================================================
# 3. REGISTER MODEL
# =====================================================

def main():

    print("=" * 60)
    print("MLFLOW MODEL REGISTRY")
    print("=" * 60)

    # Check files
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata tidak ditemukan: {METADATA_PATH}"
        )

    # Load metadata
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # Setup MLflow
    tracking_uri = setup_mlflow()

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )

    # Load trained model
    print("\nMemuat model terbaik...")
    model = joblib.load(MODEL_PATH)

    print("Model berhasil dimuat.")

    # Create MLflow run
    with mlflow.start_run(
        run_name="register_optuna_best_model"
    ) as active_run:

        run_id = active_run.info.run_id

        mlflow.set_tags({
            "project": "IMDb Sentiment Classification",
            "algorithm": "Logistic Regression",
            "source": "Optuna Hyperparameter Tuning",
            "original_run_id": metadata["run_id"],
        })

        mlflow.log_params({
            "algorithm": metadata["algorithm"],
            "max_features": metadata["params"]["max_features"],
            "C": metadata["params"]["C"],
            "ngram_range": metadata["params"]["ngram_range"],
            "source_run_id": metadata["run_id"],
        })

        # Log model artifact
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
        )

        # Log metadata
        mlflow.log_artifact(
            str(METADATA_PATH),
            artifact_path="metadata",
        )

        model_uri = f"runs:/{run_id}/model"

    print("\nMendaftarkan model ke Registry...")

    # Register model
    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    version = str(registered_model.version)

    # Set champion alias
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=MODEL_ALIAS,
        version=version,
    )

    # Add model version description
    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version,
        description=(
            "Best Logistic Regression model selected "
            "through Optuna hyperparameter tuning."
        ),
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="original_run_id",
        value=metadata["run_id"],
    )

    print("\n" + "=" * 60)
    print("MODEL REGISTRATION SUCCESSFUL")
    print("=" * 60)

    print(f"Registered Model : {REGISTERED_MODEL_NAME}")
    print(f"Model Version    : {version}")
    print(f"Model Alias      : {MODEL_ALIAS}")
    print(f"Original Run ID  : {metadata['run_id']}")
    print(f"Validation F1    : {metadata['metrics']['val_f1_macro']:.4f}")
    print(f"Test F1          : {metadata['metrics']['test_f1_macro']:.4f}")

    print(
        f"\nModel URI: "
        f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
    )


if __name__ == "__main__":
    main()
