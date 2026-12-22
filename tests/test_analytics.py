import pandas as pd
from src.analytics import filter_listings, sector_table, summarize


def _df():
    return pd.DataFrame({"city": ["a", "a", "b", "a"], "property_type": ["flat", "house", "flat", "flat"],
                         "bedrooms": [2, 3, 7, 3], "price_cr": [0.8, 2.5, 6.0, 1.5], "price_per_sqft": [8e3, 9e3, 1e4, 7e3],
                         "area_sqft": [1000, 1500, 3000, 1200], "sector": ["s1", "s1", "s2", "s1"]})


def test_no_selection_means_no_filter():
    assert len(filter_listings(_df())) == 4


def test_filters_combine():
    out = filter_listings(_df(), cities=["a"], property_type="Flat", bhks=["3"], bands=["1-2 Cr"])
    assert list(out["price_cr"]) == [1.5]


def test_six_plus_bhk_includes_larger():
    assert list(filter_listings(_df(), bhks=["6+"])["bedrooms"]) == [7]


def test_empty_result_is_safe():
    out = filter_listings(_df(), bands=["Under 1 Cr"], property_type="House")
    assert out.empty and summarize(out)["listings"] == 0 and summarize(out)["median_price_cr"] is None
    assert sector_table(out).empty


def test_sector_table_min_listings_and_sort():
    t = sector_table(_df(), min_listings=3)
    assert list(t["sector"]) == ["s1"] and t.loc[0, "listings"] == 3
