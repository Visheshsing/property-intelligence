"""Shared test fixtures: a tiny synthetic dataset and a quickly-fitted model with the real schema."""
import numpy as np
import pandas as pd

from src.features.schema import CATEGORICAL, NUMERIC, make_X_and_y
from src.models.train import build_model


def synthetic_xy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    d = {c: rng.uniform(1, 3, n) for c in NUMERIC}
    d["area_sqft"] = rng.uniform(600, 3000, n)
    d["bedrooms"] = rng.integers(1, 5, n).astype(float)
    for c in CATEGORICAL:
        d[c] = rng.choice(["a", "b"], n)
    d["sector"] = rng.choice(["cheap", "dear"], n)
    d["property_type"] = rng.choice(["flat", "house"], n)
    d["price_cr"] = d["area_sqft"] / 1000 + np.where(d["sector"] == "dear", 2.0, 0.0) + rng.normal(0, 0.05, n)
    d["price_per_sqft"] = 1.0
    return make_X_and_y(pd.DataFrame(d))


def tiny_model(name="lightgbm"):
    X, y = synthetic_xy()
    params = {"lightgbm": {"n_estimators": 60, "min_child_samples": 2}}.get(name, {})
    return build_model(name, params).fit(X, y)


CONFORMAL = {"q_low": -0.3, "q_high": 0.3, "coverage": 0.8, "n_calibration": 100}
METRICS = {"best_model": "lightgbm", "baseline_mae_cr": 0.8, "n_train": 10, "n_calibration": 10, "n_test": 10,
           "models": {"lightgbm": {"test_mae_cr": 0.5, "test_r2": 0.8, "cv_mae_cr": 0.5}}, "conformal": CONFORMAL,
           "coverage_on_test": 0.79, "segments": []}
