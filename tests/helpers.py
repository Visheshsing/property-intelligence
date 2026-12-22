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
METRICS = {"best_model": "lightgbm", "baseline_mae_cr": 0.8, "baseline_mdape": 0.12, "n_train": 10, "n_calibration": 10, "n_test": 10,
           "models": {"lightgbm": {"test_mae_cr": 0.5, "test_mdape": 0.12, "test_r2": 0.8, "cv_mae_cr": 0.5}}, "conformal": CONFORMAL, "conformal_core": {**CONFORMAL, "q_low": -0.1, "q_high": 0.1, "coverage": 0.5},
           "coverage_on_test": 0.79, "segments": []}


def write_artifacts(root):
    """Lay out tiny but real artifacts (listings, projects, model, metrics, reports) the way the pipeline would."""
    import json

    import joblib

    from src.data.datacleaning import OUTPUT_COLUMNS

    rng = np.random.default_rng(1)
    n = 240
    ptype = rng.choice(["flat", "house", "plot"], n)
    is_plot = ptype == "plot"
    area = rng.uniform(600, 3000, n)
    sector = rng.choice([f"sector {i}" for i in range(1, 7)], n)
    price = area / 1000 * 0.9 + (pd.Series(sector).str[-1].astype(int).to_numpy() * 0.3) + rng.normal(0, 0.05, n)
    df = pd.DataFrame({
        "property_id": [f"P{i}" for i in range(n)], "property_type": ptype, "city": "testville",
        "society": rng.choice(["alpha", "beta", None], n), "sector": sector, "price_cr": price, "area_sqft": area,
        "area_kind": np.where(is_plot, "plot", "super"), "price_per_sqft": price * 1e7 / area,
        "open_sides": np.where(is_plot, 1.0, np.nan), "bedrooms": np.where(is_plot, np.nan, rng.integers(1, 5, n)),
        "bathrooms": np.where(is_plot, np.nan, 2.0), "balconies": np.where(is_plot, np.nan, 1.0),
        "floor": np.where(is_plot, np.nan, 3.0), "total_floors": np.where(is_plot, np.nan, 8.0),
        "age": rng.choice(["0-1 yrs", "1-5 yrs", "10+ yrs"], n), "facing": "east", "furnish_items": 2.0, "feature_count": 5.0,
        "has_servant_room": 0, "has_study_room": 0, "has_pooja_room": 0, "has_store_room": 0,
        "link": [f"http://example.com/{i}" for i in range(n)]})[OUTPUT_COLUMNS]
    (root / "data" / "cleaned").mkdir(parents=True)
    df.to_csv(root / "data" / "cleaned" / "listings_cleaned.csv", index=False)
    pd.DataFrame({"project": ["Alpha One"], "sector": ["sector 2"], "bhk": [3], "area_min_sqft": [1500.0], "area_max_sqft": [1700.0],
                  "price_min_cr": [1.5], "price_max_cr": [2.5], "link": ["http://example.com/p"]}).to_csv(
        root / "data" / "cleaned" / "projects_cleaned.csv", index=False)
    X, y = make_X_and_y(df)
    (root / "models").mkdir()
    joblib.dump(build_model("lightgbm", {"n_estimators": 60, "min_child_samples": 2}).fit(X, y), root / "models" / "best_model.joblib")
    metrics = {**METRICS, "segments": [{"property_type": "flat", "price_band": "100-200 Lac", "mae_cr": 0.3, "mape": 0.2, "n": 10}]}
    (root / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (root / "reports").mkdir()
    (root / "reports" / "model_card.json").write_text(json.dumps({"limitations": ["Asking prices, not sale prices."]}), encoding="utf-8")
    (root / "reports" / "data_quality.json").write_text(json.dumps({"rows": n, "missing": [{"column": "floor", "missing": 5, "pct": 22.0}]}),
                                                      encoding="utf-8")
