import numpy as np
import pandas as pd
import pytest

from src.data.projects import load_projects, parse_price_range_cr


@pytest.mark.parametrize("text,exp", [("₹ 2 - 2.4 Cr", (2.0, 2.4)), ("₹ 3.5 Cr", (3.5, 3.5)), ("₹ 85 L - 1.2 Cr", (0.85, 1.2)),
                                      ("₹ 40 - 55 L", (0.4, 0.55)), ("₹ 90 L", (0.9, 0.9))])
def test_price_range_parsing(text, exp):
    assert parse_price_range_cr(text) == pytest.approx(exp)


@pytest.mark.parametrize("text", ["Price on Request", "", None, np.nan])
def test_unparseable_price_range_is_nan(text):
    lo, hi = parse_price_range_cr(text)
    assert np.isnan(lo) and np.isnan(hi)


def _fixture():
    return pd.DataFrame([
        {"PropertyName": "Alpha One", "PropertySubName": "2, 3, 4 BHK Apartment in Sector 113, Gurgaon",
         "Link": "http://x/a", "PriceDetails": str({
             "2 BHK": {"area": "1,370 sq.ft.", "price-range": "₹ 2 - 2.4 Cr"},
             "3 BHK": {"area": "1,850 - 2,050 sq.ft.", "price-range": "₹ 2.25 - 3.59 Cr"},
             "4 BHK": {"area": "2,600 sq.ft.", "price-range": "₹ 3.24 - 4.56 Cr"}})},
        {"PropertyName": "Broken", "PropertySubName": "x", "Link": "http://x/b", "PriceDetails": "not a dict"},
        {"PropertyName": "Land Co", "PropertySubName": "Land, 3 BHK in Sector 63, Gurgaon", "Link": "http://x/c",
         "PriceDetails": str({"Land": {"area": "200 sq.yd.", "price-range": "Price on Request"},
                              "3 BHK": {"area": "1,500 sq.ft.", "price-range": "₹ 1.8 Cr"}})},
    ])


def test_load_projects_one_row_per_bhk(tmp_path):
    path = tmp_path / "p.csv"
    _fixture().to_csv(path, index=False)
    out = load_projects(path)
    alpha = out[out["project"] == "Alpha One"]
    assert sorted(alpha["bhk"]) == [2, 3, 4] and (alpha["sector"] == "sector 113").all()
    assert (out["price_min_cr"] <= out["price_max_cr"]).all()
    row3 = alpha[alpha["bhk"] == 3].iloc[0]
    assert (row3["area_min_sqft"], row3["area_max_sqft"]) == (1850, 2050)


def test_malformed_and_unpriced_entries_are_skipped_not_raised(tmp_path):
    path = tmp_path / "p.csv"
    _fixture().to_csv(path, index=False)
    out = load_projects(path)
    assert "Broken" not in set(out["project"])
    assert out[out["project"] == "Land Co"]["bhk"].tolist() == [3]  # 'Land' entry has no BHK/price
