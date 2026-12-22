"""Stage: tune each model with Optuna (cross-validation on the training split only), fit it, save it, log it to MLflow."""
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config  # noqa: E402
from src.features.schema import CATEGORICAL, NUMERIC, build_linear_preprocessor, catboost_columns, make_X_and_y  # noqa: E402
from src.models.tracking import track  # noqa: E402
from src.paths import MODELS_DIR, PROCESSED_DIR, make_logger  # noqa: E402

logger = make_logger("train", "train.log")
MODEL_NAMES = ("ridge", "lightgbm", "xgboost", "catboost")
CATBOOST_MAX_TRIALS = 8  # CatBoost is ~10x slower per fit than the others on this data; a small search is enough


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


def _suggest(name: str, trial: optuna.Trial) -> dict:
    if name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 0.01, 100.0, log=True)}
    if name == "lightgbm":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 800),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0), "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0)}
    if name == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 800),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0)}
    return {"iterations": trial.suggest_int("iterations", 200, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.25, log=True),
            "depth": trial.suggest_int("depth", 4, 6), "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0)}


def tune(name: str, X: pd.DataFrame, y: pd.Series, n_trials: int, cv_folds: int, seed: int = 42) -> dict:
    """Best hyper-parameters by cross-validated mean absolute error (in ₹ crore) on the data given (train only)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        model = build_model(name, _suggest(name, trial))
        return float(-cross_val_score(model, X, y, cv=folds, scoring="neg_mean_absolute_error").mean())

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    if name == "lightgbm":
        best["subsample_freq"] = 1
    return best


def main() -> None:
    cfg = load_config()
    fast = bool(os.environ.get("PROPERTY_FAST"))  # smoke-test mode used by the pipeline test
    n_trials, folds = (2, 2) if fast else (cfg.tuning.n_trials, cfg.tuning.cv_folds)
    X, y = make_X_and_y(pd.read_csv(PROCESSED_DIR / "train.csv"))
    MODELS_DIR.mkdir(exist_ok=True)
    summary = {}
    for name in cfg.models:
        trials = min(n_trials, CATBOOST_MAX_TRIALS) if name == "catboost" else n_trials
        logger.info("Tuning %s (%s trials, %s-fold CV)", name, trials, folds)
        best = tune(name, X, y, trials, folds, cfg.tuning.seed)
        cv_mae = float(-cross_val_score(build_model(name, best), X, y, scoring="neg_mean_absolute_error",
                                        cv=KFold(folds, shuffle=True, random_state=cfg.tuning.seed)).mean())
        joblib.dump(build_model(name, best).fit(X, y), MODELS_DIR / f"{name}.joblib")
        track(f"train-{name}", best, {"cv_mae_cr": cv_mae}, tags={"stage": "train", "n_trials": str(n_trials)})
        summary[name] = {"params": best, "cv_mae_cr": cv_mae}
        logger.info("%s: CV MAE %.3f Cr", name, cv_mae)
    (MODELS_DIR / "best_params.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Training failed")
        sys.exit(1)
