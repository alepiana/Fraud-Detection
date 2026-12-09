from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fraud_detection.api import create_app
from fraud_detection.train import train

PAYLOAD = {"feature1": 0.9, "feature2": 0.1, "feature3": 0.95, "feature4": 0.3}


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    train(path)
    return path


@pytest.fixture
def client(model_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(model_path)) as c:
        yield c


def test_health_reports_model_loaded(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_probability(client: TestClient) -> None:
    resp = client.post("/predict", json=PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["is_fraud"] == (body["probability"] >= 0.5)


def test_predict_rejects_invalid_payload(client: TestClient) -> None:
    resp = client.post("/predict", json={"feature1": "abc"})
    assert resp.status_code == 422


def test_missing_model_returns_503(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "missing.joblib")) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json=PAYLOAD).status_code == 503
