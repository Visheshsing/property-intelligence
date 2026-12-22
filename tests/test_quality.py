import numpy as np
import pandas as pd

from src.quality.report import (build_report, group_difference, iqr_outliers, isolation_outliers, missing_report,
                                zscore_outliers)


def test_iqr_flags_the_extreme_value():
    assert iqr_outliers(pd.Series([1, 2, 3, 4, 100])).tolist() == [False, False, False, False, True]


def test_zscore_flags_extreme_in_larger_sample():
    s = pd.Series(list(np.linspace(10, 12, 50)) + [100])
    flags = zscore_outliers(s)
    assert flags.iloc[-1] and flags.sum() == 1


def test_missing_report_percentages():
    df = pd.DataFrame({"a": [1, 2, 3, None], "b": [1, 2, 3, 4]})
    rep = missing_report(df).set_index("column")
    assert rep.loc["a", "missing"] == 1 and rep.loc["a", "pct"] == 25.0
    assert rep.loc["b", "pct"] == 0.0


def test_isolation_outliers_flags_far_point():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": np.append(rng.normal(0, 1, 200), 50.0), "y": np.append(rng.normal(0, 1, 200), 50.0)})
    flags = isolation_outliers(df, ["x", "y"], contamination=0.02)
    assert flags.iloc[-1]


def test_group_difference_two_groups_uses_mann_whitney():
    df = pd.DataFrame({"v": [1, 2, 3, 4, 10, 11, 12, 13], "g": ["flat"] * 4 + ["house"] * 4})
    out = group_difference(df, "v", "g")
    assert out["test"] == "mannwhitneyu" and 0 <= out["p_value"] <= 1


def test_group_difference_single_group_is_none():
    assert group_difference(pd.DataFrame({"v": [1, 2], "g": ["a", "a"]}), "v", "g") is None


def test_build_report_has_expected_keys():
    df = pd.DataFrame({"price_cr": [1.0, 1.2, 1.1, 1.3, 1.2, 30.0], "price_per_sqft": [9e3, 9.5e3, 1e4, 1.1e4, 1e4, 3e5],
                       "area_sqft": [1000, 1100, 1200, 1300, 1250, 1000], "bedrooms": [2, 3, 3, 3, 2, 4],
                       "property_type": ["flat", "flat", "flat", "house", "house", "house"]})
    rep = build_report(df)
    assert {"rows", "missing", "outliers_price_cr", "flat_vs_house"} <= set(rep)
    assert rep["rows"] == 6 and rep["outliers_price_cr"]["iqr"] >= 1
