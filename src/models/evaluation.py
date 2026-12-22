"""Stage 5: score every model on the test set, pick the best by cross-validated MAE on train."""
import json
import os
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.schema import make_X_and_y  # noqa: E402
from src.paths import INTERIM_DIR, MODELS_DIR, PROCESSED_DIR, ROOT, make_logger  # noqa: E402

logger = make_logger("evaluation", "evaluation.log")


def sector_baseline_mae(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """What a naive 'median ₹/sqft of the sector x area' guess scores; the model must beat it."""
    med = train.groupby("sector")["price_per_sqft"].median()
    pred = test["sector"].map(med).fillna(train["price_per_sqft"].median()) * test["area_sqft"] / 1e7
    return float(mean_absolute_error(test["price_cr"], pred))


def error_range(y_true, y_pred) -> dict:
    """10th/90th percentile of log(actual/predicted): lets the app show a 'likely range'."""
    ratio = np.log(np.asarray(y_true) / np.asarray(y_pred))
    return {"log_ratio_p10": float(np.quantile(ratio, 0.10)), "log_ratio_p90": float(np.quantile(ratio, 0.90))}


def main() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    folds = params.get("evaluation", {}).get("cv_folds", 5)
    X_tr, y_tr = make_X_and_y(pd.read_csv(PROCESSED_DIR / "train.csv"))
    X_te, y_te = make_X_and_y(pd.read_csv(PROCESSED_DIR / "test.csv"))
    interim_tr, interim_te = pd.read_csv(INTERIM_DIR / "train.csv"), pd.read_csv(INTERIM_DIR / "test.csv")

    results = {}
    for cfg in params["models"]:
        name = cfg["name"]
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        pred = model.predict(X_te)
        cv = -cross_val_score(model, X_tr, y_tr, cv=folds, scoring="neg_mean_absolute_error", n_jobs=1)
        results[name] = {"test_mae_cr": float(mean_absolute_error(y_te, pred)), "test_r2": float(r2_score(y_te, pred)),
                         "cv_mae_cr": float(cv.mean()), **error_range(y_te, pred)}
        logger.info("%s: %s", name, results[name])

    best = min(results, key=lambda n: results[n]["cv_mae_cr"])  # chosen on train CV, not on test
    shutil.copy(MODELS_DIR / f"{best}.joblib", MODELS_DIR / "best_model.joblib")
    metrics = {"best_model": best, "baseline_sector_median_mae_cr": sector_baseline_mae(interim_tr, interim_te),
               "n_train": len(X_tr), "n_test": len(X_te), "models": results}
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ROOT / "run_information.json").write_text(json.dumps({"model_name": best, "artifact": "models/best_model.joblib"}, indent=2))
    logger.info("Best model: %s | baseline MAE %.3f Cr", best, metrics["baseline_sector_median_mae_cr"])

    if os.environ.get("DAGSHUB_REPO_OWNER"):  # optional experiment tracking
        try:
            import dagshub
            import mlflow
            owner, repo = os.environ["DAGSHUB_REPO_OWNER"], os.environ["DAGSHUB_REPO_NAME"]
            dagshub.init(repo_owner=owner, repo_name=repo, mlflow=True)
            mlflow.set_experiment("property-price")
            with mlflow.start_run(run_name=best):
                mlflow.log_metrics({k: v for k, v in results[best].items()})
        except Exception:
            logger.exception("MLflow logging skipped")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Evaluation failed")
        sys.exit(1)
