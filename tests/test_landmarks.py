import pandas as pd

from src.landmarks import build_landmarks, categorize, parse_places


def test_categorize_picks_kind_and_ignores_banks():
    assert categorize("Huda City Centre Metro Station") == "Metro"
    assert categorize("Gurgaon railway station") == "Railway"
    assert categorize("Indira Gandhi International Airport") == "Airport"
    assert categorize("Hdfc bank") is None


def test_parse_places_handles_junk_and_duplicates():
    assert parse_places("['Hdfc bank', 'Hdfc bank', 'Max Hospital']") == ["Hdfc bank", "Max Hospital"]
    assert parse_places(None) == [] and parse_places("not a list") == []


def test_build_landmarks_ranks_most_mentioned_first():
    raw = pd.DataFrame({"property_id": ["a", "b", "c"], "nearbyLocations": [
        "['Sector 55 Metro Station', 'Max Hospital']", "['Sector 55 Metro Station', 'Hdfc bank']", "['Other Metro Station']"]})
    cleaned = pd.DataFrame({"property_id": ["a", "b", "c"], "sector": ["sector 56"] * 3})
    out = build_landmarks(raw, cleaned)["sector 56"]
    assert out["Metro"][0] == "Sector 55 Metro Station" and out["Hospital"] == ["Max Hospital"] and "Bank" not in out


def test_area_endpoint_includes_landmarks(monkeypatch):
    from fastapi.testclient import TestClient

    from api import web
    from api.deps import get_listings
    from api.main import app

    df = pd.DataFrame({"sector": ["sector 6"], "price_cr": [1.0], "price_per_sqft": [1.0], "property_type": ["flat"]})
    app.dependency_overrides[get_listings] = lambda: df
    monkeypatch.setattr(web, "read_report", lambda name: {"sector 6": {"Metro": ["Sector 6 Metro Station"]}})
    try:
        out = TestClient(app).get("/api/area", params={"sector": "sector 6"}).json()
    finally:
        app.dependency_overrides.clear()
    assert out["landmarks"]["Metro"] == ["Sector 6 Metro Station"]


def test_roads_and_vague_names_are_not_landmarks():
    assert categorize("Golf Course Extension Road") is None
    assert categorize("Sector Metro Station") is None
    assert categorize("Sector 54 Chowk Metro Station") == "Metro"
