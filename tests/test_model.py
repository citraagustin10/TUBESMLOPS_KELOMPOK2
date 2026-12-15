from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

ROOT_DIR = Path(__file__).resolve().parents[1]
MLFLOW_DB_PATH = ROOT_DIR / "mlflow.db"
TEST_DATA_PATH = ROOT_DIR / "data" / "processed" / "test.csv"
MODEL_URI = "models:/imdb-sentiment@champion"
MIN_F1_THRESHOLD = 0.85

FALLBACK_REVIEWS = [
    "Brilliant movie with fantastic acting and great story.",
    "Loved this film, wonderful direction and cast.",
    "Amazing experience, one of the best films ever.",
    "Great humor and heartwarming plot throughout.",
    "Terrible film, complete waste of time and boring.",
    "Awful acting, dull story, very disappointing.",
    "Worst movie ever made, horrible script.",
    "Painfully slow and poorly written movie.",
]
FALLBACK_LABELS = [1, 1, 1, 1, 0, 0, 0, 0]


@pytest.fixture(scope="module")
def champion_model():
    tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    return mlflow.sklearn.load_model(MODEL_URI)


def test_model_output_shape_and_labels(champion_model):
    sample_inputs = [
        "An incredible movie with superb performances.",
        "Boring and predictable plot, total waste of time.",
    ]
    preds = champion_model.predict(sample_inputs)

    assert len(preds) == len(sample_inputs)
    assert set(preds).issubset({0, 1})


def test_model_probability_range(champion_model):
    sample_inputs = [
        "Fantastic cinema experience, truly enjoyable!",
        "Awful movie with terrible editing and weak acting.",
    ]
    probas = champion_model.predict_proba(sample_inputs)

    assert probas.shape == (len(sample_inputs), 2)
    assert np.all(probas >= 0.0)
    assert np.all(probas <= 1.0)
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)


def test_model_f1_macro_threshold(champion_model):
    if TEST_DATA_PATH.exists():
        df = pd.read_csv(TEST_DATA_PATH).dropna(subset=["review", "sentiment"])
        df_sample = df.sample(n=min(500, len(df)), random_state=42)
        reviews = df_sample["review"].tolist()
        y_true = (
            df_sample["sentiment"]
            .map({"negative": 0, "positive": 1})
            .fillna(df_sample["sentiment"])
            .astype(int)
            .tolist()
        )
    else:
        reviews = FALLBACK_REVIEWS
        y_true = FALLBACK_LABELS

    y_pred = champion_model.predict(reviews)
    score = f1_score(y_true, y_pred, average="macro")

    assert score >= MIN_F1_THRESHOLD, (
        f"Model f1_macro ({score:.4f}) di bawah ambang minimum {MIN_F1_THRESHOLD}"
    )