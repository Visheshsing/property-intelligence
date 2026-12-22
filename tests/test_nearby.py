import numpy as np
import pandas as pd

from src.nearby import nearby_estimates, nearby_sectors, sector_number
from tests.helpers import tiny_model


def test_sector_number():
    assert sector_number("sector 56") == 56 and sector_number("sector 7a") == 7
    assert np.isnan(sector_number("dlf phase 3")) and np.isnan(sector_number(None))


def test_nearby_sectors_within_window_excluding_itself_sorted_by_distance():
    allsec = ["sector 50", "sector 53", "sector 55", "sector 56", "sector 58", "sector 60", "dlf phase 1"]
    assert nearby_sectors(allsec, "sector 56", window=3) == ["sector 55", "sector 58", "sector 53"]


def test_nearby_sectors_empty_for_non_numbered_area():
    assert nearby_sectors(["sector 1", "dlf phase 1"], "dlf phase 1") == []


def _listings():
    rows = []
    for sec in ["sector 55", "sector 56", "sector 57", "sector 90"]:
        for _ in range(4):
            rows.append({"city": "x", "property_type": "flat", "sector": sec})
    return pd.DataFrame(rows)


def test_nearby_estimates_one_row_per_nearby_area_with_comparison():
    inputs = {"city": "x", "sector": "sector 56", "property_type": "flat", "bhk": 3, "area_sqft": 1500.0}
    out = nearby_estimates(tiny_model(), _listings(), inputs, base_price=2.0, window=3)
    assert set(out["sector"]) == {"sector 55", "sector 57"}  # sector 90 is too far, sector 56 is the area itself
    assert {"sector", "price_cr", "diff_pct", "listings"} <= set(out.columns)
    assert (out["listings"] == 4).all() and np.isfinite(out["price_cr"]).all()
    assert np.allclose(out["diff_pct"], (out["price_cr"] / 2.0 - 1) * 100)


def test_nearby_estimates_empty_when_no_nearby_listings():
    inputs = {"city": "x", "sector": "sector 90", "property_type": "flat", "bhk": 3, "area_sqft": 1500.0}
    assert nearby_estimates(tiny_model(), _listings(), inputs, base_price=2.0).empty
