import numpy as np
import pandas as pd
import pytest

from src.features.schema import FEATURES
from src.predict import (
    Estimate,
    apply_filters,
    budget_message,
    build_input_row,
    estimate,
    slider_bounds,
    unusual_combination,
)
from tests.helpers import METRICS, tiny_model


def test_input_row_matches_training_columns():
    row = build_input_row(city="Gurgaon", sector="Sector 56", property_type="flat", bhk=3, area_sqft=1500)
    assert list(row.columns) == FEATURES and row.loc[0, "sector"] == "sector 56" and row.loc[0, "city"] == "gurgaon"
    assert row.loc[0, "bathrooms"] == 3 and row.loc[0, "log_area"] == pytest.approx(np.log1p(1500))


def test_plot_row_has_no_fake_house_values():
    row = build_input_row(city="Gurgaon", sector="Sector 33", property_type="plot", area_sqft=2000, open_sides=2)
    assert list(row.columns) == FEATURES
    assert row.loc[0, "open_sides"] == 2 and row.loc[0, "area_kind"] == "plot"
    assert all(np.isnan(row.loc[0, c]) for c in ["bedrooms", "bathrooms", "floor", "total_floors", "room_density"])


def test_input_row_validates():
    with pytest.raises(ValueError):
        build_input_row(city="Gurgaon", sector="s", property_type="villa", bhk=3, area_sqft=1000)
    with pytest.raises(ValueError):
        build_input_row(city="Gurgaon", sector="s", property_type="flat", bhk=0, area_sqft=1000)
    with pytest.raises(ValueError):
        build_input_row(city="Gurgaon", sector="s", property_type="flat", area_sqft=1000)  # a flat needs a BHK


def test_unusual_combination_warns_only_for_odd_sizes():
    assert unusual_combination(6, 300) and unusual_combination(1, 20000)
    assert unusual_combination(3, 1500) is None


def test_estimate_returns_range_drivers_and_warnings():
    est = estimate(tiny_model(), METRICS, city="x", sector="dear", property_type="flat", bhk=6, area_sqft=300)
    assert isinstance(est, Estimate) and est.low_cr < est.price_cr < est.high_cr
    assert est.drivers and est.warnings  # 6 BHK in 300 sq ft is flagged


def test_estimate_for_a_plot_has_no_warning():
    est = estimate(tiny_model(), METRICS, city="x", sector="dear", property_type="plot", area_sqft=2000)
    assert est.warnings == [] and est.price_cr > 0


def test_unseen_sector_still_estimates():
    est = estimate(tiny_model(), METRICS, city="x", sector="brand new sector", property_type="flat", bhk=3, area_sqft=1500)
    assert np.isfinite(est.price_cr)


def test_budget_message_directions():
    assert "below" in budget_message(1.5, 2.0) and "above" in budget_message(3.0, 2.0) and "in line" in budget_message(2.0, 2.0)


def test_slider_bounds_none_for_empty_or_constant():
    assert slider_bounds(pd.Series([], dtype=float)) is None and slider_bounds(pd.Series([2, 2])) is None
    assert slider_bounds(pd.Series([1, 5])) == (1.0, 5.0)


def test_apply_filters_can_return_empty_without_error():
    df = pd.DataFrame({"property_type": ["flat"], "price_cr": [1.0], "bedrooms": [2]})
    assert apply_filters(df, ["house"]).empty and len(apply_filters(df, ["flat"], (0, 2), [2])) == 1


def test_fair_prices_one_per_listing_and_keeps_index():
    from src.predict import fair_prices
    from tests.helpers import synthetic_xy
    X, _ = synthetic_xy(n=20)
    X.index = range(100, 120)
    out = fair_prices(tiny_model(), X)
    assert list(out.index) == list(range(100, 120)) and (out > 0).all()
