import pandas as pd
from src.recommend import recommend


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


def test_budget_too_low_returns_closest_flagged():
    out = recommend(_listings(), budget_cr=0.5, bhk=3, top_n=2)
    assert len(out) == 2 and not out["within_budget"].any() and out["price_cr"].iloc[0] == 1.2


def test_empty_listings_safe_and_top_n_respected():
    assert recommend(_listings().iloc[0:0], 1.0, 2).empty
    assert len(recommend(_listings(), 5.0, 3, top_n=2)) == 2
