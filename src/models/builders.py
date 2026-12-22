"""Model construction. Lives in its own module (not train.py) so saved models unpickle no matter which
script trained them: pickles store the module path of these functions and classes."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

from src.features.schema import CATEGORICAL, NUMERIC, build_linear_preprocessor, catboost_columns

MODEL_NAMES = ("ridge", "lightgbm", "xgboost", "catboost")


def _fill_missing_categories(X: pd.DataFrame) -> pd.DataFrame:
    """String categories with no missing values (a missing society/sector becomes 'unknown')."""
    X = X.copy()
    for col in CATEGORICAL:
        X[col] = X[col].astype("object").where(X[col].notna(), "unknown").astype(str)
    return X


def _tree_preprocessor() -> Pipeline:
    """Trees need numbers: ordinal-code categories (unseen -> -1); numeric NaN is handled natively by the trees."""
    cats = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return Pipeline([("fill", FunctionTransformer(_fill_missing_categories)),
                     ("code", ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", cats, CATEGORICAL)]))])


class _CatBoost(CatBoostRegressor):
    """CatBoost that always treats the schema's categorical columns natively.
    The columns are given at fit time (not in the constructor) because scikit-learn's clone() rejects a
    cat_features list that CatBoost normalises."""

    def fit(self, X, y=None, **kwargs):
        return super().fit(X, y, cat_features=catboost_columns(), **kwargs)


def _regressor(name: str, params: dict):
    if name == "ridge":
        return Ridge(**params)
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(**{"n_estimators": 400, "random_state": 42, "verbose": -1, **params})
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**{"n_estimators": 400, "random_state": 42, **params})
    return _CatBoost(**{"iterations": 500, "random_seed": 42, "verbose": 0, "allow_writing_files": False,
                         "boosting_type": "Plain", "max_ctr_complexity": 1, **params})


def build_model(name: str, params: dict | None = None) -> Pipeline:
    """Preprocessing + log-price target + regressor in ONE object, so training and the app transform identically."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {name!r}. Choose from {MODEL_NAMES}")
    if name == "ridge":
        prep = build_linear_preprocessor()
    elif name == "catboost":
        prep = FunctionTransformer(_fill_missing_categories)
    else:
        prep = _tree_preprocessor()
    target = TransformedTargetRegressor(regressor=_regressor(name, params or {}), func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", prep), ("model", target)])
