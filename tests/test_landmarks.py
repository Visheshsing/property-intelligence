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


def test_parse_distance_units():
    from src.landmarks import parse_distance

    assert parse_distance("2.5 KM") == (2.5, "2.5 km") and parse_distance("800 Meter") == (0.8, "800 m")
    assert parse_distance("450 m")[1] == "450 m" and parse_distance("10 mins drive")[1] == "10 min"
    assert parse_distance("close proximity") is None


def test_project_distances_keep_nearest_of_each_kind():
    from src.landmarks import project_distances

    raw = pd.DataFrame({"PropertyName": ["P"], "LocationAdvantages": [
        "{'Far Metro Station': '9 KM', 'Near Metro Station': '800 Meter', 'IGI Airport': '14 KM', 'Dwarka Expy': '1 KM'}"]})
    out = project_distances(raw)["P"]
    assert out["Metro"] == {"place": "Near Metro Station", "distance": "800 m"} and out["Airport"]["distance"] == "14 km" and len(out) == 2


def test_listing_landmarks_are_per_property_and_skip_non_landmarks():
    from src.landmarks import listing_landmarks

    raw = pd.DataFrame({"property_id": ["a", "b"], "nearbyLocations": [
        "['Hdfc bank', 'Huda City Centre Metro Station', 'Sahara Mall', 'Max Hospital', 'Fortis Hospital', 'Third Hospital']", "['Cafe']"]})
    out = listing_landmarks(raw)
    assert out["a"]["Metro"] == ["Huda City Centre Metro Station"] and out["a"]["Hospital"] == ["Max Hospital", "Fortis Hospital"]
    assert "b" not in out
