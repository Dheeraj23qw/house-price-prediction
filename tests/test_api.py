import pytest
from fastapi.testclient import TestClient

from house_price.api import app
from tests.conftest import requires_model

pytestmark = requires_model


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client):
    body = client.get("/v1/model").json()
    assert body["model_version"] != "unversioned"
    assert body["interval"]["nominal_coverage"] == 0.9


def test_valuate(client, prop):
    r = client.post("/v1/valuate", json={"property": prop})
    assert r.status_code == 200
    body = r.json()
    assert body["low_estimate_lakhs"] < body["predicted_price_lakhs"] < body["high_estimate_lakhs"]
    assert r.headers["x-request-id"]


def test_valuate_rejects_bad_input(client, prop):
    assert client.post("/v1/valuate", json={"property": {**prop, "Area_sqft": -5}}).status_code == 422
    assert client.post("/v1/valuate", json={"property": {**prop, "Floor_level": 50}}).status_code == 422


def test_batch(client, prop):
    r = client.post("/v1/valuate/batch", json={"properties": [prop, prop]})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 2


def test_batch_empty_rejected(client):
    assert client.post("/v1/valuate/batch", json={"properties": []}).status_code == 422
