import pytest
from fastapi.testclient import TestClient

from api.main import app, get_artifacts, get_listings
from tests.helpers import METRICS, tiny_model

BODY = {"city": "x", "sector": "dear", "property_type": "flat", "bhk": 3, "area_sqft": 1500}


@pytest.fixture
def client():
    model = tiny_model()
    app.dependency_overrides[get_artifacts] = lambda: (model, METRICS)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_ok(client):
    assert client.get("/health").status_code == 200


def test_predict_returns_a_range_around_the_estimate(client):
    r = client.post("/predict", json=BODY)
    assert r.status_code == 200
    out = r.json()
    assert out["low_cr"] < out["price_cr"] < out["high_cr"] and out["drivers"]


def test_predict_plot_without_bhk(client):
    r = client.post("/predict", json={"city": "x", "sector": "dear", "property_type": "plot", "area_sqft": 2000})
    assert r.status_code == 200


@pytest.mark.parametrize("bad", [{"bhk": 0}, {"area_sqft": -5}, {"property_type": "villa"}])
def test_invalid_input_is_422(client, bad):
    assert client.post("/predict", json={**BODY, **bad}).status_code == 422


def test_flat_without_bhk_is_422(client):
    assert client.post("/predict", json={"city": "x", "sector": "s", "property_type": "flat", "area_sqft": 1000}).status_code == 422


def test_missing_artifacts_gives_503_with_instruction():
    app.dependency_overrides.clear()
    import api.main as main
    original = main.MODEL_PATH
    main.MODEL_PATH = main.MODEL_PATH.with_name("does_not_exist.joblib")
    try:
        r = TestClient(app).post("/predict", json=BODY)
    finally:
        main.MODEL_PATH = original
    assert r.status_code == 503 and "Run the pipeline" in r.json()["detail"]


def test_recommend_returns_listings(client):
    import pandas as pd
    listings = pd.DataFrame({"property_type": ["flat", "flat"], "city": ["x", "x"], "sector": ["dear", "cheap"],
                             "bedrooms": [3.0, 3.0], "area_sqft": [1500.0, 1400.0], "price_cr": [1.8, 1.2],
                             "link": ["http://a", "http://b"]})
    app.dependency_overrides[get_listings] = lambda: listings
    r = client.post("/recommend", json={"city": "x", "property_type": "flat", "bhk": 3, "budget_cr": 2.0, "top_n": 2})
    assert r.status_code == 200 and len(r.json()["listings"]) == 2
