
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timezone
import csv

import mlflow
import mlflow.sklearn

from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient

from api.schemas import PredictionRequest, PredictionResponse

# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MLFLOW_DB_PATH = ROOT_DIR / "mlflow.db"

MODEL_NAME = "imdb-sentiment"
MODEL_ALIAS = "champion"

PREDICTION_LOG = ROOT_DIR / "logs" / "predictions.csv"

LABEL_MAPPING = {
    0: "negative",
    1: "positive",
}

# =====================================================
# 2. MLFLOW CONFIGURATION
# =====================================================

def setup_mlflow():
    tracking_uri = (
        f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    return MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )

# =====================================================
# 3. LOAD MODEL FROM REGISTRY
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("=" * 50)
    print("STARTING IMDb SENTIMENT API")
    print("=" * 50)

    client = setup_mlflow()

    try:
        # Get current model version using champion alias
        model_version = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias=MODEL_ALIAS,
        )

        model_uri = (
            f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
        )

        # Load registered model
        model = mlflow.sklearn.load_model(model_uri)

        app.state.model = model
        app.state.model_version = str(model_version.version)

        print("Model successfully loaded.")
        print(f"Model name    : {MODEL_NAME}")
        print(f"Model version : {model_version.version}")
        print(f"Model alias   : {MODEL_ALIAS}")

    except Exception as error:
        raise RuntimeError(
            f"Failed to load champion model: {error}"
        ) from error

    yield

    print("IMDb Sentiment API stopped.")

# =====================================================
# 4. CREATE FASTAPI APPLICATION
# =====================================================

app = FastAPI(
    title="IMDb Sentiment Classification API",
    description=(
        "API untuk klasifikasi sentimen ulasan film "
        "menggunakan Logistic Regression dan MLflow."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# =====================================================
# 5. LOG PREDICTIONS
# =====================================================

def log_prediction(
    review: str,
    label: str,
    probability: float,
    model_version: str,
):
    PREDICTION_LOG.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_exists = (
        PREDICTION_LOG.exists()
        and PREDICTION_LOG.stat().st_size > 0
    )

    fieldnames = [
        "timestamp",
        "review",
        "label",
        "probability",
        "model_version",
    ]

    with open(
        PREDICTION_LOG,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "review": review,
            "label": label,
            "probability": probability,
            "model_version": model_version,
        })

# =====================================================
# 6. HEALTH ENDPOINT
# =====================================================

@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": app.state.model_version,
    }

# =====================================================
# 7. PREDICTION ENDPOINT
# =====================================================

@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict_sentiment(
    request: PredictionRequest,
):

    model = app.state.model

    review = request.review

    try:
        # Predict sentiment
        prediction = int(
            model.predict([review])[0]
        )

        # Map numeric label to sentiment
        if prediction not in LABEL_MAPPING:
            raise ValueError(
                f"Unknown model prediction: {prediction}"
            )

        label = LABEL_MAPPING[prediction]

        # Calculate probability of predicted class
        probabilities = model.predict_proba(
            [review]
        )[0]

        classes = list(model.classes_)

        class_index = classes.index(prediction)

        probability = float(
            probabilities[class_index]
        )

        model_version = app.state.model_version

        # Save prediction log
        log_prediction(
            review=review,
            label=label,
            probability=probability,
            model_version=model_version,
        )

        return PredictionResponse(
            label=label,
            probability=probability,
            model_version=model_version,
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {error}",
        ) from error