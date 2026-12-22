import pandas as pd

from src.analytics import filter_listings, sector_table, summarize


def _df():
    return pd.DataFrame({"city": ["a", "a", "b", "a"], "property_type": ["flat", "house", "flat", "flat"],
                         "bedrooms": [2, 3, 7, 3], "price_cr": [0.8, 2.5, 6.0, 1.5], "price_per_sqft": [8e3, 9e3, 1e4, 7e3],
                         "area_sqft": [1000, 1500, 3000, 1200], "sector": ["s1", "s1", "s2", "s1"]})


def test_no_selection_means_no_filter():
    assert len(filter_listings(_df())) == 4


def test_filters_combine():
    out = filter_listings(_df(), cities=["a"], property_type="Flat", bhks=["3"], bands=["100-200 Lac"])
    assert list(out["price_cr"]) == [1.5]


def test_six_plus_bhk_includes_larger():
    assert list(filter_listings(_df(), bhks=["6+"])["bedrooms"]) == [7]


def test_empty_result_is_safe():
    out = filter_listings(_df(), bands=["Under 100 Lac"], property_type="House")
    assert out.empty and summarize(out)["listings"] == 0 and summarize(out)["median_price_cr"] is None
    assert sector_table(out).empty


def test_sector_table_min_listings_and_sort():
    t = sector_table(_df(), min_listings=3)
    assert list(t["sector"]) == ["s1"] and t.loc[0, "listings"] == 3


def _market():
    import pandas as pd
    rows = []
    for sector, rate, n in [("sector 1", 20000, 12), ("sector 2", 10000, 12), ("sector 3", 15000, 12), ("sector 4", 5000, 3)]:
        for i in range(n):
            rows.append({"sector": sector, "price_per_sqft": rate + i, "price_cr": rate / 10000, "bedrooms": 2 + (i % 2),
                         "property_type": "flat" if i % 2 else "house", "age": "0-1 yrs" if i % 3 else "10+ yrs"})
    return pd.DataFrame(rows)


def test_value_sectors_are_cheapest_and_need_enough_listings():
    from src.analytics import value_sectors
    out = value_sectors(_market(), top=2, min_listings=10)
    assert out["sector"].tolist() == ["sector 2", "sector 3"]  # sector 4 is cheapest but has only 3 listings


def test_sector_takeaway_mentions_top_area_and_premium():
    from src.analytics import sector_table, sector_takeaway
    text = sector_takeaway(sector_table(_market(), min_listings=10), _market())
    assert "sector 1" in text and "%" in text


def test_takeaways_are_empty_not_errors_on_tiny_data():
    import pandas as pd

    from src.analytics import age_takeaway, bhk_takeaway, sector_takeaway, type_takeaway
    empty = pd.DataFrame(columns=["sector", "price_per_sqft", "price_cr", "bedrooms", "property_type", "age"])
    assert sector_takeaway(empty, empty) == "" and bhk_takeaway(empty) == "" and age_takeaway(empty) == ""
    assert type_takeaway(empty) == ""


def test_bhk_age_and_type_takeaways_have_content():
    from src.analytics import age_takeaway, bhk_takeaway, type_takeaway
    m = _market()
    assert "BHK" in bhk_takeaway(m) and "year" in age_takeaway(m) and ("flat" in type_takeaway(m).lower())
