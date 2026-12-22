"""Stage: score the models, pick the best by cross-validation, calibrate its price range, write the model card."""
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.analytics import BUDGET_BANDS
from src.config import load_config
from src.features.schema import FEATURES, make_X_and_y
from src.models.conformal import fit_conformal, interval
from src.models.tracking import track
from src.paths import INTERIM_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, ROOT, make_logger

logger = make_logger("evaluation", "evaluation.log")


def select_best(results: dict) -> str:
    """Best = lowest cross-validated error on the training split. The test set never influences the choice."""
    return min(results, key=lambda name: results[name]["cv_mae_cr"])


def baseline_predictions(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """The naive guess to beat: median ₹/sqft of the same property type and sector (type median if the sector is new)."""
    by_sector = train.groupby(["property_type", "sector"])["price_per_sqft"].median()
    by_type = train.groupby("property_type")["price_per_sqft"].median()
    keys = list(zip(test["property_type"], test["sector"]))
    rate = pd.Series([by_sector.get(k, by_type.get(k[0], train["price_per_sqft"].median())) for k in keys], index=test.index)
    return rate * test["area_sqft"] / 1e7


def baseline_mae(train: pd.DataFrame, test: pd.DataFrame) -> float:
    return float(mean_absolute_error(test["price_cr"], baseline_predictions(train, test)))


def median_ape(y_true, y_pred) -> float:
    """Median absolute percentage error: 'typically off by X%'. Robust to a few very expensive listings."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.median(np.abs(y_true - y_pred) / y_true))


def _band(price: float) -> str:
    return next(name for name, (lo, hi) in BUDGET_BANDS.items() if lo <= price < hi)


def segment_metrics(df_test: pd.DataFrame, y_pred) -> pd.DataFrame:
    """Error per property type and price band, so weak spots are visible instead of averaged away."""
    d = pd.DataFrame({"property_type": df_test["property_type"].to_numpy(), "actual": df_test["price_cr"].to_numpy(),
                      "pred": np.asarray(y_pred, dtype=float)})
    d["price_band"] = d["actual"].map(_band)
    d["abs_err"] = (d["actual"] - d["pred"]).abs()
    d["ape"] = d["abs_err"] / d["actual"]
    out = (d.groupby(["property_type", "price_band"]).agg(mae_cr=("abs_err", "mean"), mape=("ape", "mean"), n=("actual", "size"))
           .reset_index())
    return out


def main() -> None:
    cfg = load_config()
    X_te, y_te = make_X_and_y(pd.read_csv(PROCESSED_DIR / "test.csv"))
    X_ca, y_ca = make_X_and_y(pd.read_csv(PROCESSED_DIR / "calib.csv"))
    n_train = len(pd.read_csv(PROCESSED_DIR / "train.csv"))
    interim_tr, interim_te = pd.read_csv(INTERIM_DIR / "train.csv"), pd.read_csv(INTERIM_DIR / "test.csv")
    trained = json.loads((MODELS_DIR / "best_params.json").read_text(encoding="utf-8"))

    results, preds = {}, {}
    for name in cfg.models:
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        preds[name] = model.predict(X_te)
        results[name] = {"test_mae_cr": float(mean_absolute_error(y_te, preds[name])),
                         "test_r2": float(r2_score(y_te, preds[name])), "test_mdape": median_ape(y_te, preds[name]),
                         "cv_mae_cr": float(trained[name]["cv_mae_cr"])}
        logger.info("%s: %s", name, results[name])

    best = select_best(results)
    best_model = joblib.load(MODELS_DIR / f"{best}.joblib")
    conformal = fit_conformal(y_ca, best_model.predict(X_ca), cfg.conformal.coverage)
    conformal_core = fit_conformal(y_ca, best_model.predict(X_ca), cfg.conformal.core_coverage)
    core_bounds = np.array([interval(p, conformal_core) for p in preds[best]])
    core_coverage = float(((y_te.to_numpy() >= core_bounds[:, 0]) & (y_te.to_numpy() <= core_bounds[:, 1])).mean())
    bounds = np.array([interval(p, conformal) for p in preds[best]])
    coverage = float(((y_te.to_numpy() >= bounds[:, 0]) & (y_te.to_numpy() <= bounds[:, 1])).mean())
    segments = segment_metrics(interim_te, preds[best])
    baseline = baseline_mae(interim_tr, interim_te)
    baseline_mdape = median_ape(interim_te["price_cr"], baseline_predictions(interim_tr, interim_te))

    shutil.copy(MODELS_DIR / f"{best}.joblib", MODELS_DIR / "best_model.joblib")
    metrics = {"best_model": best, "baseline_mae_cr": baseline, "baseline_mdape": baseline_mdape, "n_train": n_train, "n_calibration": len(X_ca),
               "n_test": len(X_te), "models": results, "conformal": conformal, "coverage_on_test": coverage,
               "conformal_core": conformal_core, "core_coverage_on_test": core_coverage,
               "segments": segments.round(4).to_dict("records")}
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    REPORTS_DIR.mkdir(exist_ok=True)
    card = {"model": best, "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "intended_use": "Estimate the asking price of a property from its location, size and features, with a likely range.",
            "features": FEATURES, "rows": {"train": n_train, "calibration": len(X_ca), "test": len(X_te)},
            "test_mae_cr": results[best]["test_mae_cr"], "test_r2": results[best]["test_r2"],
            "test_mdape": results[best]["test_mdape"], "baseline_mae_cr": baseline,
            "baseline_mdape": baseline_mdape, "range_coverage_target": cfg.conformal.coverage, "range_coverage_on_test": coverage,
            "limitations": ["Trained on asking prices from listings, not final sale prices.",
                            "Covers only the cities present in the training data.",
                            "Areas with few listings give less reliable estimates."]}
    (REPORTS_DIR / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    track(f"eval-{best}", trained[best]["params"], {**results[best], "baseline_mae_cr": baseline, "baseline_mdape": baseline_mdape, "coverage_on_test": coverage},
          tags={"stage": "evaluate", "best": "true"})
    logger.info("Best: %s | test MAE %.3f Cr vs baseline %.3f | range coverage %.2f", best, results[best]["test_mae_cr"],
                baseline, coverage)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Evaluation failed")
        sys.exit(1)
