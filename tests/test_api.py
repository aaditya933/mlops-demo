"""API tests: run after evaluate.py has exported serve/model.joblib."""
import os

import pytest
from fastapi.testclient import TestClient

MODEL_FILE = os.path.join("serve", "model.joblib")
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL_FILE),
                                reason="no exported model yet (run evaluate.py)")


@pytest.fixture(scope="module")
def client():
    import sys
    cwd = os.getcwd()
    os.chdir("serve")          # app.py loads model.joblib from its own folder
    sys.path.insert(0, os.getcwd())
    from app import app        # noqa: E402
    yield TestClient(app)
    os.chdir(cwd)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_probability(client):
    order = {"distance_km": 6.5, "is_raining": 1, "orders_in_queue": 8, "hour": 20}
    body = client.post("/predict", json=order).json()
    assert 0.0 <= body["probability_late"] <= 1.0
    assert isinstance(body["late"], bool)


def test_rejects_bad_input(client):
    order = {"distance_km": 2, "is_raining": 5, "orders_in_queue": 1, "hour": 12}
    assert client.post("/predict", json=order).status_code == 422
