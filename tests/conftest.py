import sys
from contextlib import suppress
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mlflow
import mlflow.sklearn
import pytest
from mlflow.tracking import MlflowClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Cegah skops/sklearn memuat DLL PyTorch lokal Windows yang tidak terpakai
sys.modules.setdefault("torch", None)

MLFLOW_DB_PATH = ROOT_DIR / "mlflow.db"
MODEL_NAME = "imdb-sentiment"
MODEL_ALIAS = "champion"
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn

# Cegah skops/sklearn memuat DLL PyTorch lokal Windows yang tidak terpakai
sys.modules.setdefault("torch", None)

ROOT_DIR = Path(__file__).resolve().parents[1]
MLFLOW_DB_PATH = ROOT_DIR / "mlflow.db"
MODEL_NAME = "imdb-sentiment"
MODEL_ALIAS = "champion"

SAMPLE_REVIEWS = [
    "This movie was fantastic, brilliant acting and gripping story!",
    "An absolute masterpiece, loved every single scene of this film.",
    "Wonderful cinematography and outstanding performances by the cast.",
    "Great direction, heartwarming plot, and highly entertaining.",
    "One of the best movies I have ever watched, truly inspiring.",
    "Superb script and memorable characters, a must watch movie.",
    "Amazing soundtrack and emotional ending, exceeded expectations.",
    "Really enjoyable film with strong pacing and great humor.",
    "Terrible movie, complete waste of time and awful acting.",
    "Boring plot, poorly written dialogue, and very disappointing.",
    "Worst film of the year, dull characters and terrible direction.",
    "Horrible pacing, predictable story, I hated every minute of it.",
    "Painfully slow and unfunny, do not bother watching this trash.",
    "Weak script, bad editing, and completely forgettable movie.",
    "Awful cinematography and wooden performances throughout.",
    "Disappointing sequel with zero originality and bad jokes.",
]
SAMPLE_LABELS = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]


@pytest.fixture(scope="session", autouse=True)
def ensure_champion_model():
    """Pastikan model champion tersedia di MLflow Registry saat CI berjalan."""
    tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    with suppress(Exception):
        client.get_model_version_by_alias(name=MODEL_NAME, alias=MODEL_ALIAS)
        return

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=500, ngram_range=(1, 2))),
            ("clf", LogisticRegression(C=1.0, random_state=42)),
        ]
    )
    pipeline.fit(SAMPLE_REVIEWS, SAMPLE_LABELS)

    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run(run_name="ci_smoke_test_model"):
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            serialization_format="cloudpickle",
        )

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
        version=str(model_info.registered_model_version),
    )
