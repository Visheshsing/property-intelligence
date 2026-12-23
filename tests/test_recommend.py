import numpy as np
import pandas as pd
import pytest

from src.recommend import deal_label, recommend


def _listings():
    return pd.DataFrame({
        "sector": ["sector 56", "sector 57", "sector 82", "sector 56", "sector 10"],
        "bedrooms": [3, 3, 3, 2, 3], "area_sqft": [1500, 1450, 1500, 1100, 1500],
        "price_cr": [1.9, 1.95, 1.8, 1.2, 3.5]})


def test_respects_budget_with_tolerance():
    out = recommend(_listings(), budget_cr=2.0, bhk=3, area_sqft=1500, sector="sector 56", top_n=10)
    assert out["price_cr"].max() <= 2.2 and out["within_budget"].all()


def test_same_bhk_and_sector_ranked_first():
    out = recommend(_listings(), 2.0, 3, 1500, "sector 56", top_n=3)
    assert out.loc[0, "sector"] == "sector 56" and out.loc[0, "bedrooms"] == 3
    assert "same sector" in out.loc[0, "reason"]


def test_budget_too_low_still_returns_flagged_options():
    out = recommend(_listings(), budget_cr=0.5, bhk=3, top_n=2)
    assert len(out) == 2 and not out["within_budget"].any()
    assert out["reason"].str.contains("above your budget").all()


def test_impossible_budget_ranks_best_fit_above_cheaper_bad_fit():
    listings = pd.DataFrame({"sector": ["sector 1", "sector 1"], "bedrooms": [1, 3], "area_sqft": [500, 1500],
                             "price_cr": [0.9, 1.1]})
    out = recommend(listings, budget_cr=0.3, bhk=3, area_sqft=1500, top_n=2)
    assert out.loc[0, "bedrooms"] == 3 and out.loc[0, "price_cr"] == 1.1


@pytest.mark.parametrize("asking,fair,label", [(0.85, 1.0, "Good deal"), (1.0, 1.0, "Fair price"),
                                               (1.2, 1.0, "Above market"), (1.0, np.nan, ""), (1.0, 0.0, "")])
def test_deal_label(asking, fair, label):
    assert deal_label(asking, fair) == label


def test_recommend_adds_deal_label_when_fair_prices_given():
    listings = _listings()
    fair = pd.Series([2.5, 1.95, 1.8, 1.2, 3.5], index=listings.index)
    out = recommend(listings, 2.0, 3, 1500, "sector 56", top_n=5, fair_price=fair)
    row = out[out["price_cr"] == 1.9].iloc[0]
    assert row["deal_label"] == "Good deal" and row["fair_price_cr"] == 2.5


def test_empty_listings_safe_and_top_n_respected():
    assert recommend(_listings().iloc[0:0], 1.0, 2).empty
    assert len(recommend(_listings(), 5.0, 3, top_n=2)) == 2


def _projects():
    return pd.DataFrame({"project": ["A", "B", "C", "D"], "sector": ["sector 1"] * 4, "bhk": [3, 3, 3, 2],
                         "area_min_sqft": [1500] * 4, "area_max_sqft": [1700] * 4,
                         "price_min_cr": [1.0, 1.8, 3.0, 0.9], "price_max_cr": [1.5, 2.6, 4.0, 1.2], "link": list("abcd")})


def test_new_launches_match_bhk_and_budget_and_explain_fit():
    from src.recommend import new_launches
    out = new_launches(_projects(), budget_cr=2.0, bhk=3)
    assert out["project"].tolist() == ["B", "A"]  # B's range contains the budget; A is comfortably below it; C/D excluded
    assert out["fit"].tolist() == ["Budget falls in the price range", "Comfortably within budget"]


def test_new_launches_empty_when_nothing_fits_and_safe_on_empty_input():
    from src.recommend import new_launches
    assert new_launches(_projects(), budget_cr=0.2, bhk=3).empty
    assert new_launches(_projects().iloc[0:0], budget_cr=2.0, bhk=3).empty


def test_featured_listings_mix_types_and_prefer_biggest_discounts():
    from src.recommend import featured_listings
    df = pd.DataFrame({"property_type": ["flat"] * 4 + ["house"] * 2 + ["plot"] * 2,
                       "price_cr": [1.4, 1.5, 2.0, 2.5, 3.0, 4.0, 2.0, 5.0], "link": [f"u{i}" for i in range(8)]})
    fair = pd.Series([2.0, 1.6, 2.1, 2.5, 3.3, 4.0, 2.1, 5.0], index=df.index)
    out = featured_listings(df, fair, n=3)
    assert set(out["property_type"]) == {"flat", "house", "plot"}  # one of each first
    assert out[out["property_type"] == "flat"].iloc[0]["price_cr"] == 1.4  # flat with the biggest discount


def test_featured_listings_safe_on_empty_and_small_input():
    from src.recommend import featured_listings
    assert featured_listings(pd.DataFrame(columns=["property_type", "price_cr", "link"]), pd.Series(dtype=float)).empty


def test_featured_listings_skip_discounts_too_big_to_be_real():
    from src.recommend import featured_listings
    df = pd.DataFrame({"property_type": ["flat", "flat", "flat"], "price_cr": [0.1, 1.4, 1.9], "link": ["a", "b", "c"]})
    fair = pd.Series([2.45, 2.0, 2.0], index=df.index)  # first is 96% below fair: almost certainly a data error
    out = featured_listings(df, fair, n=3)
    assert "a" not in set(out["link"]) and out.iloc[0]["link"] == "b"
