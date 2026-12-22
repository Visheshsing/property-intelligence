# Property Intelligence: MLOps Rebuild — Design

Written for: the builder of the rebuild plan, and Vishesh Singh (owner, resume project).

## Intent
The repo was cloned from a friend. Make it Vishesh Singh's own, portfolio-grade project: a complete, modern, reproducible ML pipeline plus a polished, plain-language Streamlit app. The existing code is the reference; keep what is sound, remove everything irrelevant.

## Decisions (from the owner, 2026-12-22)
1. **Identity:** delete the friend's notebook (it holds `/Users/mdaltafshekh/...` paths); author/owner is **Vishesh Singh** in packaging, LICENSE, README and docs. No friend's name, handle or paths anywhere.
2. **Stack:** "full MLOps" without deployment: the project's own `venv/` (pip + `pyproject.toml`), Optuna tuning, SHAP, MLflow (local file store, free), FastAPI service (local only), DVC (local), GitHub Actions CI. **No Docker, no hosting, no paid services, no DagsHub.**
3. **UI:** polished Streamlit.
4. **Helper code:** its useful ideas (missing-value report, IQR/z-score/IsolationForest outliers, statistical tests) become one data-quality stage; the rest, which are titanic/credit-card demos, is deleted.

## Data (all four files in `data/external/` are used)
Flats (3,028 rows) and independent houses (1,095) train the price model with residential land (2,422) as a third type, `plot`. The 246 new-launch projects (price range per BHK) are not model rows: they feed a "New launches" list in Recommendations.

## Page flow (owner)
Prediction: filters, then estimate, then recommendations that follow the same filters. Recommendation: full browser plus new launches. Analytics: friendly, one-line takeaway per chart.

## Goals
- One command (`dvc repro` or `make all`) takes raw CSVs to a registered best model, metrics, quality report and explanations.
- Estimates come with an honest, calibrated range and a plain-language "why".
- Recommendations flag good deals (asking price vs model fair price).
- Every UI state (missing files, no match, bad input) shows a helpful message, never a traceback.

## Non-goals / anti-goals
- No deployment, containers, cloud accounts or paid APIs.
- No React front end. Only the supplied city's data for now; the code and all user-facing copy stay city-neutral (never "Gurgaon only").
- Anti-goal: a pipeline that looks impressive but leaks the target (price, price per sqft) into features, or reports accuracy measured on data used for tuning.

## My improvements (my calls, owner may veto)
- Near-duplicate listing removal before splitting (same society, sector, area, BHK, price) so the test score is not inflated.
- Three-way split: train / calibration / test. Tuning uses CV on train only; **split conformal** intervals use calibration; test is touched once.
- CatBoost (native categorical handling, handles unseen sectors/societies) alongside LightGBM, XGBoost and a Ridge baseline; drop RandomForest/GradientBoosting.
- SHAP explanations per estimate and globally.
- "Deal score" in the recommender; recommender ranks by fit even when nothing is in budget.
- pandera data contract on the cleaned table; model card JSON; per-segment error table.

## Constraints
- Python 3.13; pandas 3.x installed in `venv`; pin versions in `pyproject.toml`.
- Raw data in `data/external/` is never modified. Target `price_cr`; `price_per_sqft` and the price never enter features; budget never enters the model.
- Stages exit non-zero on failure; no absolute paths.

## Approaches considered
- Minimal cleanup only: cheap, but not a complete pipeline (rejected by owner).
- Moderate upgrade (no FastAPI, no MLflow): rejected by owner in favour of full MLOps minus deployment.
- **Chosen:** full MLOps with **MLflow included**, local-only, Streamlit UI. "Local-only" means everything runs on the owner's computer: MLflow logs every training run (settings, error scores, the saved model) to a `mlruns/` folder in the project and is viewed with `mlflow ui` at http://localhost:5000. Nothing is uploaded to any online service, and nothing is hosted. Moving MLflow to a free hosted tracker later is a one-line change of the tracking address.

## Left to the builder
Chart styling details, exact copy wording (within "plain language, no jargon"), Optuna trial counts (default 40, configurable in `params.yaml`).
