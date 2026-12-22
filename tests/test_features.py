import pandas as pd
from src.features.schema import CATEGORICAL, FEATURES, LEAKY, NUMERIC, build_preprocessor, make_X_and_y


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


def test_unseen_sector_transforms_without_error():
    train = _df(["sector 1"] * 6 + ["sector 2"] * 6)
    pre = build_preprocessor().fit(train[FEATURES])
    out = pre.transform(_df(["sector 999"])[FEATURES])
    assert out.shape[0] == 1 and out.shape[1] == pre.transform(train[FEATURES]).shape[1]
