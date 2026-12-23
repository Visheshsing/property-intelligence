# PropIQ

**Property intelligence for smarter home decisions.**

_Built by Vishesh Singh._

Estimate what a flat, independent house or plot should cost, understand **why**, and see real listings that fit your budget.
An end-to-end, reproducible ML project: data cleaning and validation, tuned models, calibrated price ranges, SHAP
explanations, a local prediction API and a plain HTML/CSS/JS website.

![PropIQ home page](docs/screenshots/home.png)

## What you can do in the app
The home page has a drawn banner and a catalog of featured listings; the pages sit in a horizontal bar at the top.

- **Price estimate**: choose city, property type, area, size and budget, then click **Predict price**. Get a price, a likely range, a plain-language
  "what drives this estimate" chart, a budget check, a comparison with **nearby areas**, and recommended listings that follow the same filters.
- **Find listings**: real listings ranked by fit, each labelled _Good deal_, _Fair price_ or _Above market_ against the
  model's fair price, plus a **New launches** tab for projects whose price range fits your budget.
- **Market insights**: clickable filters; each chart has a one-line takeaway (costliest areas, price per extra bedroom,
  effect of age, best-value areas, flats vs houses vs plots).
- **How accurate is this?**: error versus a simple baseline, range reliability, accuracy by segment, what matters most.

The budget never feeds the price model; it only filters and ranks listings.

## Results (held-out test split, `metrics.json`)
| | Typical % error | Average error (₹ Lac) |
|---|---|---|
| **XGBoost (best by cross-validation)** | **11.2%** | **59** |
| Simple baseline (area's median ₹/sq ft × size) | 11.7% | 74 |

- The "likely range" covers **80.3%** of unseen listings (target 80%): split-conformal prediction, calibrated on its own split.
- Models compared (CV error / test error, ₹ Lac): Ridge 95 / 93, LightGBM 62 / 61, **XGBoost 62 / 59**, CatBoost 64 / 62. Prices are shown in Lac below 1 Cr and in Cr from 1 Cr up (100 Lac = 1 Cr).
- Honest reading: for a _typical_ listing the model is about as close as a strong area-average baseline. It is better on
  unusual and expensive properties (20% lower average error), and it adds a reliable range and the reasons behind each
  estimate. Landmark information (which metro, railway, mall and similar places listings in an area name as nearby) is a model input and cut the average error by about 10%. Listing prices are **asking prices**, which limits how accurate any model can be on this data.

## Quick start (Windows PowerShell shown; use `venv/bin` on Linux/macOS)
```powershell
python -m venv venv
venv\Scripts\python -m pip install -e ".[dev]"
venv\Scripts\python -m dvc repro            # or: make pipeline   (ingest -> clean -> quality -> features -> train -> evaluate)
venv\Scripts\python -m uvicorn api.main:app    # make app, then open http://localhost:8000
venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///mlflow.db   # make mlflow-ui
venv\Scripts\python -m pytest -q            # make test
```
Put the 99acres CSVs in `data/external/` and list them in `params.yaml` (`data.sources`). Everything runs locally; there
is no deployment, container or paid service. Set `PROPERTY_FAST=1` for a quick 2-model, 2-trial run.

## How it works
See [docs/architecture.md](docs/architecture.md) for the diagram.

| Stage | What it does |
|---|---|
| ingest | merges flats, houses and plots into one table |
| clean | parses messy text (prices, sq.ft/sq.yd areas, floors), validates with pandera, removes near-duplicates, splits 70/15/15 |
| quality | writes `reports/data_quality.json` (missing values, outliers, flat-vs-house test) |
| features | adds size, room and floor ratios; never uses price or ₹/sq ft as input |
| train | Optuna tuning (cross-validation on train only) of Ridge, LightGBM, XGBoost, CatBoost; runs logged to MLflow |
| evaluate | picks the best by CV, calibrates the price range, scores the test split once, writes `metrics.json` and a model card |

Design choices worth knowing: one scikit-learn `Pipeline` is the saved model, so training, API and app transform data
identically; the best model is chosen by CV, not by the test set; near-duplicate listings are removed before splitting so the
test score is not inflated; SHAP values are grouped into friendly factors.

## Limits
Asking prices, not sale prices. Only the cities in the training data. Areas with few listings (the app warns) give rougher
estimates. Plots and 5 Cr+ houses are the hardest to estimate (see the accuracy page).

## Future recommendations
Ideas for taking the project further, roughly in order of payoff. None of these are built yet.

**Better data and accuracy**
- Add coordinates, the builder or project, and the exact floor. They are the biggest limit on accuracy today, and they would also allow true distances to metro and railway stations and a map view.
- Cover more cities by adding listing files under `data.sources` in `params.yaml`.
- Make the price range adaptive: narrower for common properties (a 3 BHK in a busy sector) and wider for rare ones, instead of the same percentage for every property.
- Extract distances from listing descriptions ("2 km from metro"). The wording is messy, so it needs careful checking first.

**Product**
- A compare view for 2–3 listings side by side (price, fair price, size, landmarks).
- Shareable estimates: put the inputs in the page address so a result can be bookmarked or sent.
- Sorting and filters on the listings pages, such as by deal, price or size.
- A phone-sized layout check and keyboard and screen-reader accessibility.
- Browser tests (for example Playwright) covering the search bar and the estimate flow.

**MLOps**
- Data drift and quality checks that compare new listings with the training data, as a pipeline stage.
- Register the winning model in the local MLflow registry and have the API load it by name and version.
- API hardening: request logging, a rate limit and a version endpoint, plus a CI status badge.
- A short architecture write-up with a pipeline diagram.

## Layout
`src/data` cleaning, validation, projects · `src/features` schema · `src/models` builders, tuning, evaluation, conformal ·
`src/explain.py` SHAP · `src/predict.py`, `src/recommend.py`, `src/analytics.py` app logic · `web/` website (HTML, CSS, JS) ·
`api/` FastAPI server and JSON API · `tests/` · `dvc.yaml`, `params.yaml` pipeline.

## License
MIT, © 2026 Vishesh Singh.
