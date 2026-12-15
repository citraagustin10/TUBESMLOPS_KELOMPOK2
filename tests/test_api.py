
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model_name"] == "imdb-sentiment"
    assert data["model_alias"] == "champion"
    assert data["model_version"]


def test_predict_valid_review(client):
    response = client.post(
        "/predict",
        json={
            "review": "This movie was amazing. I really loved it."
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["label"] in ["positive", "negative"]
    assert 0 <= data["probability"] <= 1
    assert data["model_version"]


def test_predict_empty_review(client):
    response = client.post(
        "/predict",
        json={"review": ""},
    )

    assert response.status_code == 422


def test_predict_whitespace_review(client):
    response = client.post(
        "/predict",
        json={"review": "   "},
    )

    assert response.status_code == 422
