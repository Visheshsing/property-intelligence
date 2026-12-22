import numpy as np
import pandas as pd
import pytest

from src.features.schema import CATEGORICAL, FEATURES, NUMERIC, make_X_and_y
from src.models.tracking import track
from src.models.train import build_model, tune

SMALL = {"ridge": {}, "lightgbm": {"n_estimators": 20, "min_child_samples": 2}, "xgboost": {"n_estimators": 20},
         "catboost": {"iterations": 20}}


def _synthetic(n=80, seed=0):
    rng = np.random.default_rng(seed)
    d = {c: rng.uniform(1, 5, n) for c in NUMERIC}
    d["area_sqft"] = rng.uniform(600, 3000, n)
    for c in CATEGORICAL:
        d[c] = rng.choice(["a", "b", "c"], n)
    d["bedrooms"] = rng.integers(1, 5, n).astype(float)
    d["floor"] = np.where(rng.random(n) < 0.2, np.nan, d["floor"])  # missing values must be tolerated
    d["price_cr"] = d["area_sqft"] / 1000 * 0.9 + rng.normal(0, 0.1, n) + 0.5
    d["price_per_sqft"] = 1.0
    return make_X_and_y(pd.DataFrame(d))


@pytest.mark.parametrize("name", list(SMALL))
def test_each_model_fits_and_predicts_positive_prices(name):
    X, y = _synthetic()
    pred = build_model(name, SMALL[name]).fit(X, y).predict(X.head(7))
    assert pred.shape == (7,) and (pred > 0).all() and np.isfinite(pred).all()


@pytest.mark.parametrize("name", ["catboost", "lightgbm", "xgboost", "ridge"])
def test_unseen_category_and_missing_values_do_not_raise(name):
    X, y = _synthetic()
    model = build_model(name, SMALL[name]).fit(X, y)
    row = X.head(1).copy()
    row["sector"], row["society"], row["floor"] = "never seen", np.nan, np.nan
    assert np.isfinite(model.predict(row)).all()


def test_tune_returns_best_params_for_ridge():
    X, y = _synthetic()
    best = tune("ridge", X, y, n_trials=3, cv_folds=2)
    assert set(best) == {"alpha"} and best["alpha"] > 0


def test_tune_boosted_model_returns_known_params():
    X, y = _synthetic()
    best = tune("lightgbm", X, y, n_trials=2, cv_folds=2)
    assert {"learning_rate", "num_leaves"} <= set(best)


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        build_model("magic")


def test_track_writes_a_run(tmp_path):
    import mlflow
    uri = f"sqlite:///{(tmp_path / 't.db').as_posix()}"
    track("unit-test", {"alpha": 1.0}, {"cv_mae_cr": 0.5}, tracking_uri=uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("property-price")
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1 and runs[0].data.metrics["cv_mae_cr"] == 0.5 and runs[0].data.params["alpha"] == "1.0"
