import numpy as np
import pandas as pd
import pytest
from src.features.schema import FEATURES
from src.predict import apply_filters, budget_message, build_input_row, estimate_with_range, slider_bounds


def test_input_row_matches_training_columns():
    row = build_input_row(city="Gurgaon", sector="Sector 56", property_type="flat", bhk=3, area_sqft=1500)
    assert list(row.columns) == FEATURES and row.loc[0, "sector"] == "sector 56" and row.loc[0, "city"] == "gurgaon" and row.loc[0, "bathrooms"] == 3


def test_input_row_validates():
    with pytest.raises(ValueError):
        build_input_row(city="Gurgaon", sector="s", property_type="villa", bhk=3, area_sqft=1000)
    with pytest.raises(ValueError):
        build_input_row(city="Gurgaon", sector="s", property_type="flat", bhk=0, area_sqft=1000)


class _M:
    def predict(self, X):
        return np.array([2.0])


def test_estimate_range_brackets_estimate():
    m = {"best_model": "x", "models": {"x": {"log_ratio_p10": -0.3, "log_ratio_p90": 0.3}}}
    est, lo, hi = estimate_with_range(_M(), None, m)
    assert lo < est < hi and est == 2.0


def test_budget_message_directions():
    assert "below" in budget_message(1.5, 2.0) and "above" in budget_message(3.0, 2.0) and "in line" in budget_message(2.0, 2.0)


def test_slider_bounds_none_for_empty_or_constant():
    assert slider_bounds(pd.Series([], dtype=float)) is None and slider_bounds(pd.Series([2, 2])) is None
    assert slider_bounds(pd.Series([1, 5])) == (1.0, 5.0)


def test_apply_filters_can_return_empty_without_error():
    df = pd.DataFrame({"property_type": ["flat"], "price_cr": [1.0], "bedrooms": [2]})
    assert apply_filters(df, ["house"]).empty and len(apply_filters(df, ["flat"], (0, 2), [2])) == 1
