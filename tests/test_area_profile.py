import numpy as np
import pandas as pd

from src.features.schema import AREA_FEATURES, FEATURES, add_engineered
from src.landmarks import area_profile


def _inputs():
    raw = pd.DataFrame({"property_id": list("abcd"), "nearbyLocations": [
        "['Sector 55 Metro Station', 'Max Hospital']", "['Sector 55 Metro Station']", "['Cafe']", "['Max Hospital']"]})
    cleaned = pd.DataFrame({"property_id": list("abcd"), "sector": ["sector 56", "sector 56", "sector 6", "sector 6"]})
    return raw, cleaned


def test_area_profile_shares_are_shrunk_toward_the_global_mean_and_in_range():
    raw, cleaned = _inputs()
    p = area_profile(raw, cleaned, shrink=2)
    assert set(p["global"]) == set(AREA_FEATURES) and set(p["sectors"]) == {"sector 56", "sector 6"}
    assert p["global"]["area_metro"] == 0.5  # 2 of 4 listings name a metro
    assert 0.5 < p["sectors"]["sector 56"]["area_metro"] < 1.0 and 0 <= p["sectors"]["sector 6"]["area_metro"] < 0.5


def test_add_engineered_attaches_the_area_profile_and_falls_back_for_unknown_sectors(monkeypatch):
    import src.features.schema as schema

    profile = {"global": {c: 0.1 for c in AREA_FEATURES}, "sectors": {"sector 56": {c: 0.9 for c in AREA_FEATURES}}}
    monkeypatch.setattr(schema, "load_area_profile", lambda: profile)
    df = pd.DataFrame({"sector": ["sector 56", "nowhere"], "area_sqft": [1000.0, 1000.0], "bedrooms": [2.0, 2.0], "bathrooms": [2.0, 2.0],
                       "floor": [1.0, 1.0], "total_floors": [5.0, 5.0]})
    out = add_engineered(df)
    assert out["area_metro"].tolist() == [0.9, 0.1] and set(AREA_FEATURES) <= set(FEATURES)


def test_add_engineered_without_a_profile_gives_nan_not_an_error(monkeypatch):
    import src.features.schema as schema

    monkeypatch.setattr(schema, "load_area_profile", lambda: None)
    out = add_engineered(pd.DataFrame({"sector": ["x"], "area_sqft": [1000.0], "bedrooms": [2.0], "bathrooms": [2.0], "floor": [1.0], "total_floors": [5.0]}))
    assert np.isnan(out["area_metro"].iloc[0])
