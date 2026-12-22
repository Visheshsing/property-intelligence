import numpy as np
import pandas as pd

from src.features.schema import (
    CATEGORICAL,
    FEATURES,
    LEAKY,
    NUMERIC,
    add_engineered,
    build_linear_preprocessor,
    catboost_columns,
    make_X_and_y,
)


def _df(sectors):
    n = len(sectors)
    d = {c: [1.0] * n for c in NUMERIC}
    d.update({c: ["a"] * n for c in CATEGORICAL})
    d["sector"] = sectors
    d["city"] = ["gurgaon"] * n
    d["price_cr"] = [1.0] * n
    d["price_per_sqft"] = [1.0] * n
    return pd.DataFrame(d)


def test_leaky_columns_never_features():
    X, y = make_X_and_y(_df(["s"] * 3))
    assert not set(LEAKY) & set(X.columns) and list(X.columns) == FEATURES


def test_engineered_features_values():
    df = pd.DataFrame({"area_sqft": [1200.0], "bedrooms": [3.0], "bathrooms": [2.0], "floor": [4.0], "total_floors": [8.0]})
    out = add_engineered(df).iloc[0]
    assert out["floor_ratio"] == 0.5 and out["bath_per_bed"] == 2 / 3 and out["room_density"] == 400.0
    assert out["log_area"] == np.log1p(1200.0)


def test_floor_ratio_nan_when_total_floors_missing_or_zero():
    df = pd.DataFrame({"area_sqft": [1000.0, 1000.0], "bedrooms": [2.0, 2.0], "bathrooms": [2.0, 2.0],
                       "floor": [3.0, 3.0], "total_floors": [np.nan, 0.0]})
    assert add_engineered(df)["floor_ratio"].isna().all()


def test_plot_without_bedrooms_gets_nan_ratios_not_errors():
    df = pd.DataFrame({"area_sqft": [2000.0], "bedrooms": [np.nan], "bathrooms": [np.nan], "floor": [np.nan],
                       "total_floors": [np.nan]})
    out = add_engineered(df).iloc[0]
    assert np.isnan(out["room_density"]) and np.isnan(out["bath_per_bed"])


def test_unseen_sector_transforms_without_error():
    train = _df(["sector 1"] * 6 + ["sector 2"] * 6)
    pre = build_linear_preprocessor().fit(train[FEATURES])
    out = pre.transform(_df(["sector 999"])[FEATURES])
    assert out.shape[0] == 1 and out.shape[1] == pre.transform(train[FEATURES]).shape[1]


def test_linear_preprocessor_drops_society_but_catboost_keeps_it():
    assert "society" in CATEGORICAL and "society" in catboost_columns() and catboost_columns() == CATEGORICAL
    train = _df(["sector 1"] * 6 + ["sector 2"] * 6)
    with_society = build_linear_preprocessor().fit(train[FEATURES])
    names = " ".join(with_society.get_feature_names_out())
    assert "society" not in names
