import pandas as pd
import pytest

from src.models.evaluation import baseline_mae, segment_metrics, select_best


def test_best_model_is_chosen_by_cv_mae_not_test_mae():
    results = {"a": {"cv_mae_cr": 0.50, "test_mae_cr": 0.90}, "b": {"cv_mae_cr": 0.60, "test_mae_cr": 0.10}}
    assert select_best(results) == "a"


def test_segment_metrics_one_row_per_group_and_counts_sum():
    df = pd.DataFrame({"property_type": ["flat", "flat", "house", "plot"], "price_cr": [0.8, 1.5, 4.0, 6.0]})
    out = segment_metrics(df, pd.Series([1.0, 1.5, 3.0, 6.0]).to_numpy())
    assert out["n"].sum() == 4 and len(out) == 4
    flat_low = out[(out["property_type"] == "flat") & (out["price_band"] == "Under 100 Lac")].iloc[0]
    assert flat_low["mae_cr"] == pytest.approx(0.2) and flat_low["mape"] == pytest.approx(0.25)


def test_baseline_uses_train_sector_median_and_falls_back_for_unseen_sector():
    train = pd.DataFrame({"property_type": ["flat"] * 3, "sector": ["s1"] * 3, "price_per_sqft": [10000.0] * 3})
    test = pd.DataFrame({"property_type": ["flat", "flat"], "sector": ["s1", "zzz"], "area_sqft": [1000.0, 1000.0],
                         "price_cr": [1.0, 1.0]})
    assert baseline_mae(train, test) == pytest.approx(0.0)


def test_median_ape_is_the_typical_percentage_error():
    from src.models.evaluation import median_ape
    assert median_ape([1.0, 2.0, 10.0], [1.1, 1.0, 10.0]) == pytest.approx(0.1)  # errors 10%, 50%, 0% -> median 10%


def test_baseline_predictions_match_baseline_mae():
    from src.models.evaluation import baseline_predictions
    train = pd.DataFrame({"property_type": ["flat"] * 3, "sector": ["s1"] * 3, "price_per_sqft": [10000.0] * 3})
    test = pd.DataFrame({"property_type": ["flat"], "sector": ["s1"], "area_sqft": [2000.0], "price_cr": [2.5]})
    assert baseline_predictions(train, test).tolist() == [2.0] and baseline_mae(train, test) == pytest.approx(0.5)
