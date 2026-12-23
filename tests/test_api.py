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
    from api import deps as main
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


def test_site_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "PropIQ" in r.text and "app.js" in r.text


def test_estimate_endpoint_returns_lac_nearby_and_recommendations(client, monkeypatch):
    import pandas as pd

    from api import web

    listings = pd.DataFrame({"city": ["x"] * 4, "sector": ["sector 5", "sector 6", "sector 6", "sector 6"], "property_type": ["flat"] * 4,
                             "bedrooms": [3.0] * 4, "area_sqft": [1500.0] * 4, "price_cr": [1.5, 2.0, 2.2, 1.0], "price_per_sqft": [1.0] * 4,
                             "link": ["https://e.x/1"] * 4, "age": ["1-5 yrs"] * 4})
    monkeypatch.setattr(web, "_fair", lambda model, df: df["price_cr"])
    app.dependency_overrides[get_listings] = lambda: listings
    r = client.post("/api/estimate", json={**BODY, "sector": "sector 6", "budget_lac": 200})
    assert r.status_code == 200
    out = r.json()
    assert out["low_lac"] < out["price_lac"] < out["high_lac"]
    assert out["recommendations"] and "art" in out["recommendations"][0]
    assert out["area_listing_count"] == 3 and len(out["area_listings"]) == 3
    assert {c["sector"] for c in out["area_listings"]} == {"sector 6"}
    assert any("shown below" in w for w in out["warnings"])


def test_predict_returns_a_tighter_core_range_inside_the_wide_one(client):
    out = client.post("/predict", json=BODY).json()
    assert out["low_cr"] < out["core_low_cr"] < out["price_cr"] < out["core_high_cr"] < out["high_cr"]
