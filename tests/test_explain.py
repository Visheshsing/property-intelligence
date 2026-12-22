import numpy as np
import pandas as pd
import pytest

from src.explain import FRIENDLY_LABELS, global_importance, top_drivers
from src.features.schema import CATEGORICAL, FEATURES, NUMERIC, make_X_and_y
from src.models.train import build_model

SMALL = {"ridge": {}, "lightgbm": {"n_estimators": 60, "min_child_samples": 2}, "xgboost": {"n_estimators": 60},
         "catboost": {"iterations": 60}}


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    d = {c: rng.uniform(1, 3, n) for c in NUMERIC}
    d["area_sqft"] = rng.uniform(600, 3000, n)
    d["bedrooms"] = rng.integers(1, 5, n).astype(float)
    for c in CATEGORICAL:
        d[c] = rng.choice(["a", "b"], n)
    d["sector"] = rng.choice(["cheap", "dear"], n)
    d["price_cr"] = d["area_sqft"] / 1000 + np.where(d["sector"] == "dear", 2.0, 0.0) + rng.normal(0, 0.05, n)
    d["price_per_sqft"] = 1.0
    return make_X_and_y(pd.DataFrame(d))


def test_every_feature_has_a_friendly_label():
    assert set(FEATURES) <= set(FRIENDLY_LABELS)


@pytest.mark.parametrize("name", list(SMALL))
def test_big_expensive_listing_is_pushed_up_by_size_and_location(name):
    X, y = _data()
    model = build_model(name, SMALL[name]).fit(X, y)
    row = X.iloc[[0]].copy()
    row["area_sqft"], row["sector"] = 2900.0, "dear"
    drivers = top_drivers(model, row, n=6)
    by_label = {d["label"]: d for d in drivers}
    assert by_label["Size of the property"]["direction"] == "up"
    assert by_label["Location"]["direction"] == "up"
    assert all((d["effect_cr"] > 0) == (d["direction"] == "up") for d in drivers)


def test_drivers_are_sorted_by_strength_and_limited_to_n():
    X, y = _data()
    model = build_model("lightgbm", SMALL["lightgbm"]).fit(X, y)
    drivers = top_drivers(model, X.iloc[[1]], n=3)
    assert len(drivers) == 3
    assert [abs(d["effect_cr"]) for d in drivers] == sorted([abs(d["effect_cr"]) for d in drivers], reverse=True)


def test_global_importance_ranks_size_and_location_first():
    X, y = _data()
    model = build_model("xgboost", SMALL["xgboost"]).fit(X, y)
    imp = global_importance(model, X.head(100))
    assert set(imp.columns) == {"feature", "label", "importance"}
    assert set(imp["label"].head(2)) == {"Size of the property", "Location"}
