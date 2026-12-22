import pandas as pd

from src.data.datacleaning import drop_near_duplicates, split_three_way


def _df(n=100):
    return pd.DataFrame({"property_id": [f"P{i}" for i in range(n)], "price_cr": range(n)})


def test_near_duplicates_collapse():
    base = {"society": "s", "sector": "sector 1", "bedrooms": 3.0}
    df = pd.DataFrame([
        {**base, "area_sqft": 1201.0, "price_cr": 1.501, "property_id": "A"},
        {**base, "area_sqft": 1203.0, "price_cr": 1.504, "property_id": "B"},  # same after rounding
        {**base, "area_sqft": 1800.0, "price_cr": 2.2, "property_id": "C"},
    ])
    out = drop_near_duplicates(df)
    assert out["property_id"].tolist() == ["A", "C"]


def test_split_sizes_70_15_15():
    train, calib, test = split_three_way(_df(), test_size=0.15, calib_size=0.15, seed=42)
    assert abs(len(test) - 15) <= 1 and abs(len(calib) - 15) <= 1 and abs(len(train) - 70) <= 1
    assert len(train) + len(calib) + len(test) == 100


def test_split_parts_are_disjoint_and_deterministic():
    a = split_three_way(_df(), 0.15, 0.15, seed=42)
    b = split_three_way(_df(), 0.15, 0.15, seed=42)
    ids = [set(p["property_id"]) for p in a]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert all(x["property_id"].tolist() == y["property_id"].tolist() for x, y in zip(a, b))
