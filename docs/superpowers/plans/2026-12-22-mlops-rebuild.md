# Property Intelligence MLOps Rebuild Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the cloned repo into Vishesh Singh's portfolio-grade, local-only MLOps project: a reproducible pipeline (validate, clean, quality-report, features, tune, evaluate with calibrated ranges, explain) and a polished Streamlit app.

**Architecture:** Keep the existing stage layout (`src/data`, `src/features`, `src/models`, DVC stages) and its reusable code (parsers in `datacleaning.py`, `recommend.py`, `analytics.py`). Add `src/quality/` (ported from `helpercode/`), `src/config.py` (typed `params.yaml`), `src/explain.py` (SHAP), `src/models/conformal.py`, `api/` (FastAPI), and a themed multi-page Streamlit app. One saved artifact (`models/best_model.joblib`, a sklearn `Pipeline`) is used by train, evaluation, API and app.

**Tech Stack:** Python 3.13 in the project's existing `venv/` (pip + `pyproject.toml`; no uv), pandas 3, scikit-learn, LightGBM, XGBoost, CatBoost, Optuna, SHAP, MLflow (local `mlruns/`), pandera, FastAPI, Streamlit, plotly, DVC (local), pytest, ruff, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-22-mlops-rebuild-design.md`

## Global Constraints

- Owner/author is `Vishesh Singh` everywhere; the strings `mdaltafshekh` and `altaf` appear nowhere in tracked text files.
- Packages live in the project `venv/` (git-ignored), installed with `venv\Scripts\python -m pip install -e ".[dev]"`; `pyproject.toml` is the single dependency list and `requirements.txt` is deleted.
- UI/API/README copy never says "Gurgaon only" or puts the city in a heading; the city appears only as a selector value taken from the data (currently one city). Code stays city-neutral.
- Data used: all four files in `data/external/` (flats, independent houses, residential land as property type `plot`, new-launch projects as a separate `projects` table). Projects are never model training rows.
- Local and free only: no Docker, hosting, DagsHub, paid APIs. MLflow uses `file:./mlruns`.
- Target `price_cr`; `price_per_sqft` and `price_cr` never in model features; user budget never enters the model.
- Split once: 70/15/15 train/calibration/test, `random_state=42`, after de-duplication. Tuning = CV on train only; conformal uses calibration only; test scored once.
- `data/external/` is never modified. Stages exit non-zero on failure. No absolute paths.
- UI copy: plain language, ₹ crore, no stack traces, no jargon (say "likely range", not "prediction interval").

## Review Focus

- Header rows repeated in the CSVs, "Price on Request", sq.yd vs sq.ft areas: dropped/converted, never crash (existing tests stay green).
- Sector or society not seen in training: estimate still returned (CatBoost handles it); UI says the area has little data.
- Plot inputs: a plot has no BHK/floor; the Estimate page hides those fields for `plot` and the model never receives fake values for them.
- Project price ranges like `₹ 2 - 2.4 Cr` or a single value, and `Land, 3, 4 BHK Independent Floor` titles, parse without crashing; unparseable rows are dropped and counted in the quality report.
- Budget below every listing: clear message and nearest options ranked by fit, not just cheapest.
- Missing `models/best_model.joblib`, `metrics.json` or cleaned data: every page and the API show/return a "run the pipeline" instruction, not an exception.
- Absurd inputs (area 100 sq ft with 6 BHK, 20,000 sq ft with 1 BHK): estimate shown with an "unusual combination" warning.

---

### Task 1: Identity cleanup and project scaffolding

**Files:**
- Delete: `notebooks/`, `src.egg-info/`, `docs/*.rst`, `docs/conf.py`, `docs/Makefile`, `docs/make.bat`, `references/`, `reports/.gitkeep` dirs, `src/visualization/`, `src/log/*.log`, `tox.ini`, `setup.py`, `Makefile`, `.dvc/config` cache line `dir = ../.dvc_cache`, `run_information.json`, `docs/superpowers/plans/2026-12-22-bug-fixes.md`, all `__pycache__`/`.pytest_cache`
- Create: `pyproject.toml`, `LICENSE` (MIT, `Copyright (c) 2026 Vishesh Singh`), `.streamlit/config.toml` (empty placeholder filled in Task 12), `.github/workflows/ci.yml`, `Makefile` (new, simple targets: `install`, `pipeline`, `app`, `api`, `test`, `lint`, each calling `venv/Scripts/python -m ...`)
- Keep until Task 3 ports them: `helpercode/`
- Test: `tests/test_repo_hygiene.py`

**Interfaces:**
- Produces: installable package `property_intel` is NOT introduced; keep `src` as the import root, declared in `pyproject.toml` (`[project] name="gurgaon-property-intelligence"`, `authors=[{name="Vishesh Singh"}]`, `requires-python=">=3.13"`, dependencies per Tech Stack, `[tool.ruff] line-length=120`, `[tool.pytest.ini_options] testpaths=["tests"]`).

- [ ] **Step 1: Write failing test** `test_no_friend_traces`: walk repo text files (skip `venv`, `.git`, `data/`, `mlruns`, `.dvc_cache`), assert none contains `mdaltafshekh` or `altaf`; `test_author_is_vishesh`: `pyproject.toml` and `LICENSE` contain `Vishesh Singh`; `test_no_legacy_files`: `notebooks`, `setup.py`, `src.egg-info` do not exist.
- [ ] **Step 2: Run** `pytest tests/test_repo_hygiene.py -v` → FAIL.
- [ ] **Step 3: Perform the deletions and create the files above.** In `README.md` replace the author/ownership wording with Vishesh Singh (full README rewrite happens in Task 14). Delete `requirements.txt`. CI workflow: checkout, `actions/setup-python` 3.13, `python -m venv venv`, `pip install -e ".[dev]"`, `ruff check`, `pytest`.
- [ ] **Step 4: Run** `venv\Scripts\python -m pip install -e ".[dev]"` then `venv\Scripts\python -m pytest -v` → all hygiene tests PASS; existing tests still pass (imports resolve via `pyproject`).
- [ ] **Step 5: Commit** `git add -A && git commit -m "scaffold: owner identity, pyproject, remove legacy files"` (run `git init` first; repo is not yet under git).

### Task 2: Typed config and data contract

**Files:**
- Create: `src/config.py`, `src/data/contract.py`
- Modify: `params.yaml`
- Test: `tests/test_config.py`, `tests/test_contract.py`

**Interfaces:**
- Produces: `load_config() -> Config` (pydantic `BaseModel`) with `.data.sources: list[Source]`, `.data.default_city: str`, `.split.test_size=0.15`, `.split.calib_size=0.15`, `.tuning.n_trials=40`, `.tuning.cv_folds=5`, `.models: list[str]` (`ridge`, `lightgbm`, `xgboost`, `catboost`), `.conformal.coverage=0.8`. `validate_cleaned(df) -> pd.DataFrame` (pandera `DataFrameSchema`; raises `SchemaError` on violation).

- [ ] **Step 1: Tests:** `load_config().tuning.n_trials == 40`; invalid `coverage=1.5` raises `ValidationError`; `validate_cleaned` accepts a valid 2-row frame, rejects `price_cr<=0`, `bedrooms` not in 1..10, `property_type` not in {flat, house, plot}, and duplicate `property_id`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** both modules; rewrite `params.yaml` to the new keys (keep `data.sources`, `data.default_city`).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `add typed config and pandera contract`.

### Task 3: Data-quality stage (ported from helpercode)

**Files:**
- Create: `src/quality/__init__.py`, `src/quality/report.py`, `src/data/quality_stage.py`
- Delete: entire `helpercode/` after this task passes
- Test: `tests/test_quality.py`

**Interfaces:**
- Produces: `missing_report(df) -> pd.DataFrame` (columns `column, missing, pct`); `iqr_outliers(s: pd.Series, k: float = 1.5) -> pd.Series[bool]`; `zscore_outliers(s, threshold: float = 3.0) -> pd.Series[bool]`; `isolation_outliers(df, columns, contamination: float = 0.02, seed: int = 42) -> pd.Series[bool]`; `group_difference(df, value, group) -> dict` (Mann-Whitney for two groups, Kruskal otherwise: `{test, statistic, p_value}`); `build_report(df) -> dict`. Stage writes `reports/data_quality.json` from `data/cleaned/listings_cleaned.csv` and a `reports/figures/missing.png`-style plot only if matplotlib is present (skip silently otherwise).

- [ ] **Step 1: Tests:** `iqr_outliers(pd.Series([1,2,3,4,100])).tolist() == [F,F,F,F,T]`; `zscore_outliers` flags 100 in a 50-value series; `missing_report` percent for a column with 1 of 4 missing is `25.0`; `group_difference` on flats vs houses returns `test == "mannwhitneyu"`; `build_report` contains keys `rows, missing, outliers_price_cr, flat_vs_house`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** with scipy/sklearn (functions, not the old Strategy classes). The report records outliers; it does not drop rows (dropping stays in `datacleaning.LIMITS`).
- [ ] **Step 4: Run** → PASS; then `git rm -r helpercode`.
- [ ] **Step 5: Commit** `port helper analytics into quality stage; remove legacy helpercode`.

### Task 4: Cleaning upgrade (de-duplication, 3-way split, contract)

**Files:**
- Modify: `src/data/datacleaning.py`, `tests/test_datacleaning.py`
- Test: `tests/test_split.py`

**Interfaces:**
- Consumes: `Config` (Task 2), `validate_cleaned`.
- Produces: `drop_near_duplicates(df) -> pd.DataFrame` (key: `society, sector, bedrooms, area_sqft` rounded to 10 sq ft, `price_cr` rounded to 2 decimals; keep first); `split_three_way(df, test_size, calib_size, seed=42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]` returning `(train, calib, test)`; stage writes `data/interim/{train,calib,test}.csv` and validates `listings_cleaned.csv` with `validate_cleaned`.

- [ ] **Step 1: Tests:** two rows identical on the key collapse to one; split sizes are 70/15/15 of 100 rows (±1), no `property_id` appears in two parts, same seed gives same split; existing parser tests unchanged.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `dedupe near-duplicates and split train/calibration/test`.

### Task 5: Plots and new-launch projects

**Files:**
- Modify: `params.yaml` (add sources `{file: "residential-land - residential-land.csv", property_type: plot}` and `data.projects_file`), `src/data/dataingetion.py`, `src/data/datacleaning.py`, `src/data/contract.py`
- Create: `src/data/projects.py`
- Test: `tests/test_plots.py`, `tests/test_projects.py`

**Interfaces:**
- Consumes: `Config`, `validate_cleaned`, `parse_price_cr`, `extract_sector`, `SQM_TO_SQFT` from `datacleaning`.
- Produces: `parse_plot_area_sqft(value) -> float` ('(209 sq.m.) Plot Area' -> 2249.7); `parse_open_sides(value) -> float`; the cleaned table gains `open_sides` (NaN for flats/houses) and plots have `bedrooms` NaN (contract: `bedrooms` required only when `property_type != "plot"`, plot `area_sqft` limit 100–200000). `parse_price_range_cr(text) -> tuple[float, float]` ('₹ 2 - 2.4 Cr' -> (2.0, 2.4); '₹ 3.5 Cr' -> (3.5, 3.5); junk -> (nan, nan)); `load_projects(path) -> pd.DataFrame` with one row per project and BHK: `project, sector, bhk, area_min_sqft, area_max_sqft, price_min_cr, price_max_cr, link`; stage writes `data/cleaned/projects_cleaned.csv`.

- [ ] **Step 1: Tests:** the plot area and range parsers return the values above; the sq.yd plot row converts through the `sq.m.` figure; `load_projects` on a 2-project fixture yields one row per BHK key (2 BHK, 3 BHK, 4 BHK for the first project) with min <= max; a project with a malformed `PriceDetails` is skipped, not raised; `validate_cleaned` accepts a plot row with NaN bedrooms and rejects a flat row with NaN bedrooms.
- [ ] **Step 2: Run** `pytest tests/test_plots.py tests/test_projects.py -v` → FAIL.
- [ ] **Step 3: Implement.** Parse `PriceDetails` with `ast.literal_eval` (already used in `datacleaning._as_list`); plots reuse sector extraction and the existing price and limit checks.
- [ ] **Step 4: Run** → PASS; full `pytest` still green.
- [ ] **Step 5: Commit** `add plots and new-launch projects`.

### Task 6: Feature schema and engineering

**Files:**
- Modify: `src/features/schema.py`, `src/features/featureeng.py`, `tests/test_features.py`

**Interfaces:**
- Produces: `NUMERIC` adds `open_sides` (plots; NaN otherwise) and `log_area` (`log1p(area_sqft)`), `floor_ratio` (`floor / total_floors`, NaN if unknown), `bath_per_bed`, `room_density` (`area_sqft / bedrooms`); `CATEGORICAL` adds `society`. `add_engineered(df) -> pd.DataFrame` (pure, no target use). `build_linear_preprocessor() -> ColumnTransformer` (impute + one-hot with `min_frequency=5`, drops `society`) for Ridge; `catboost_columns() -> list[str]` returns categorical names for CatBoost. `make_X_and_y(df)` unchanged signature.

- [ ] **Step 1: Tests:** `add_engineered` on one row gives `floor_ratio == floor/total_floors`; `price_cr`, `price_per_sqft` absent from `FEATURES`; linear preprocessor transforms an unseen sector without error; `floor_ratio` NaN when `total_floors` NaN.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `engineered features and society category`.

### Task 7: Training, Optuna tuning, MLflow tracking

**Files:**
- Modify: `src/models/train.py`; delete `src/models/resister_model.py`
- Create: `src/models/tune.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `make_X_and_y`, `build_linear_preprocessor`, `catboost_columns`, `Config`.
- Produces: `build_model(name: str, params: dict | None = None) -> sklearn Pipeline` for `ridge | lightgbm | xgboost | catboost`, each wrapped in `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`; `tune(name, X, y, n_trials, cv_folds, seed=42) -> dict` returns best params (Optuna TPE, CV MAE on the original ₹ scale); `main()` tunes each model on train, fits on train, saves `models/<name>.joblib`, logs params and CV MAE to MLflow (`mlflow.set_tracking_uri("file:./mlruns")`, experiment `gurgaon-price`), writes `models/best_params.json`.

- [ ] **Step 1: Tests:** each `build_model(name)` fits on a 60-row synthetic frame and predicts positive values of the right length; `tune("ridge", X, y, n_trials=3, cv_folds=2)` returns a dict; unseen category at predict time does not raise for `catboost`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS (`n_trials` small in tests).
- [ ] **Step 5: Commit** `tuned multi-model training with MLflow`.

### Task 8: Evaluation, calibrated ranges, model card

**Files:**
- Modify: `src/models/evaluation.py`
- Create: `src/models/conformal.py`
- Test: `tests/test_conformal.py`, `tests/test_evaluation.py`

**Interfaces:**
- Produces: `fit_conformal(y_true, y_pred, coverage: float = 0.8) -> dict` returning `{"q_low": float, "q_high": float}` as the finite-sample-corrected quantiles of `log(y_true/y_pred)`; `interval(estimate: float, conformal: dict) -> tuple[float, float]`; `segment_metrics(df_test, y_pred) -> pd.DataFrame` by `property_type` and price band (`mae_cr, mape, n`); `main()` selects best by CV MAE (not test), fits conformal on **calibration**, scores **test once**, writes `metrics.json` (adds `conformal`, `coverage_on_test`, `baseline_mae_cr`, `segments`) and `reports/model_card.json`, copies best to `models/best_model.joblib`, logs to MLflow.

- [ ] **Step 1: Tests:** on synthetic multiplicative noise, empirical coverage of `interval` on a fresh sample is within 0.05 of 0.8; `q_low < 0 < q_high`; `segment_metrics` has one row per (type, band) with `n` summing to the test size; best model is chosen by `cv_mae_cr`, asserted with a stub results dict.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `conformal ranges, segment metrics, model card`.

### Task 9: Explainability

**Files:**
- Create: `src/explain.py`
- Test: `tests/test_explain.py`

**Interfaces:**
- Produces: `top_drivers(model, row: pd.DataFrame, n: int = 4) -> list[dict]` each `{"feature": str, "label": str, "effect_cr": float, "direction": "up"|"down"}` using `shap.TreeExplainer` on the fitted tree model (Ridge falls back to coefficient × value); `FRIENDLY_LABELS: dict[str, str]` (e.g. `log_area -> "Size of the property"`, `sector -> "Location"`); `global_importance(model, X_sample) -> pd.DataFrame` (`feature, label, importance`).

- [ ] **Step 1: Tests:** for the trained synthetic model, the drivers' `effect_cr` signs match direction; increasing area raises the estimate and `Size of the property` is `up`; every feature in `FEATURES` has a friendly label.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `SHAP explanations with friendly labels`.

### Task 10: Prediction service layer and FastAPI

**Files:**
- Modify: `src/predict.py`, `tests/test_predict.py`
- Create: `api/__init__.py`, `api/main.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: conformal `interval`, `top_drivers`, `build_input_row`.
- Produces: `@dataclass Estimate(price_cr, low_cr, high_cr, drivers: list[dict], warnings: list[str])`; `estimate(model, metrics, **inputs) -> Estimate`; `unusual_combination(bhk, area_sqft) -> str | None` (area per BHK outside 250–2500 sq ft); `build_input_row` accepts `property_type` in `flat|house|plot` (plot: `bhk`, floors and bathrooms optional and sent as NaN, `open_sides` added); FastAPI: `GET /health -> {"status","model"}`, `POST /predict` (pydantic request mirroring `build_input_row` args, response `Estimate`), `POST /recommend`; 503 with `{"detail": "Run the pipeline first: make pipeline"}` when artifacts missing; 422 on invalid input.

- [ ] **Step 1: Tests** (FastAPI `TestClient`, stub model): `/health` 200; `/predict` valid body → 200 with `low_cr < price_cr < high_cr`; `bhk=0` → 422; missing model → 503 with the instruction text; `unusual_combination(6, 300)` returns a warning, `(3, 1500)` returns `None`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `Estimate service and FastAPI endpoints`.

### Task 11: Recommender upgrade with deal score

**Files:**
- Modify: `src/recommend.py`, `tests/test_recommend.py`

**Interfaces:**
- Produces: `recommend(listings, budget_cr, bhk, area_sqft=None, sector=None, top_n=5, tolerance=0.10, fair_price=None) -> DataFrame` (same columns as today plus `deal_label`); `fair_price: pd.Series | None` aligned to listings (model estimate); `deal_label(asking, fair) -> str` returns `"Good deal"` if asking ≤ 0.90 × fair, `"Fair price"` within ±10%, `"Above market"` if > 1.10 × fair, `""` if fair is NaN. When nothing is within budget, rank by fit score among the 30 cheapest instead of price alone (reason still says `above your budget`).

- [ ] **Step 1: Tests:** `deal_label(0.85, 1.0) == "Good deal"`, `(1.0, 1.0) == "Fair price"`, `(1.2, 1.0) == "Above market"`, `(1.0, nan) == ""`; with an impossible budget the result is non-empty and the best-fit (same BHK) row ranks above a cheaper 1-BHK row; existing tests unchanged.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `recommender: fit-first fallback and deal labels`.

### Task 12: Polished Streamlit app

**Files:**
- Create: `.streamlit/config.toml` (theme: primary `#4F46E5`, dark-friendly), `streamlit_app/ui.py` (shared CSS, `hero()`, `metric_card()`, `empty_state(msg)`, `friendly_error(msg)`, `takeaway(text)`), `streamlit_app/pages/4_Model_Transparency.py`, `tests/test_app.py`
- Modify: `streamlit_app/Home.py`, `common.py`, `pages/1_Prediction.py`, `2_Recommendation.py`, `3_Analytics.py`
- Consumes: `estimate`, `recommend` (with `fair_price` from `model.predict` on listings, cached), `load_projects` output, `src.analytics`.

**Page behaviour (owner's spec, 2026-12-22):**
1. **Prediction** (top to bottom): filter bar (city, sector, property type incl. plot, BHK, area, budget, "More options" for floor/age/furnishing/facing; plot hides BHK/floor and shows open sides) → estimate card with price, likely range and "What drives this estimate" chart → budget message → **"Recommended for you"** listings that use the *same filters*, deal badges, "open" links. Everything updates when a filter changes.
2. **Recommendation:** fuller browser with the same filters plus deal filter, sort and count; a second section **New launches** lists projects whose BHK price range overlaps the budget.
3. **Analytics** (user-friendly): filter pills; each chart has a one-line plain takeaway under its title (e.g. "Sector 56 costs about 40% more per sq ft than the median"), generated from the data by `takeaway()`; sections: costliest areas (click to focus), price by BHK, age effect, best-value areas (>=10 listings), property types compared, the listings table.
4. **Model Transparency:** metrics vs baseline, coverage on test, segment error table, global importance, data-quality summary, limits in plain words.
5. **Home:** hero pitch, three cards linking to pages, live headline numbers. No page names the city in a heading or says "only".

- [ ] **Step 1: Tests** with `streamlit.testing.v1.AppTest`: each page runs without exception with real artifacts; with artifacts renamed each page shows the "Run the pipeline" message and no exception; Prediction for `bhk=6, area=300` shows the unusual-combination warning; choosing `plot` hides the BHK field; the recommended table on Prediction only contains the selected property type; no page text contains "only Gurgaon" or "Gurgaon only".
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** per the behaviour above.
- [ ] **Step 4: Run** `pytest tests/test_app.py -v` → PASS; run `streamlit run streamlit_app/Home.py`, open each page, confirm no console errors.
- [ ] **Step 5: Commit** `polished Streamlit UI: filters, estimate, recommendations, analytics`.

### Task 13: DVC pipeline wiring

**Files:**
- Modify: `dvc.yaml`, `.dvc/config`, `.gitignore`
- Test: `tests/test_pipeline_smoke.py`

- [ ] **Step 1: Test** `test_pipeline_end_to_end`: with `n_trials=2` via env override `PROPERTY_FAST=1`, run the stage mains in order on the real data; assert `metrics.json`, `models/best_model.joblib`, `reports/data_quality.json`, `reports/model_card.json` exist and `coverage_on_test` is between 0.7 and 0.9.
- [ ] **Step 2: Run** → FAIL. **Step 3: Rewrite `dvc.yaml`:** stages `ingest → clean → quality → features → train → evaluate`, with `params:` entries for every `params.yaml` section each stage reads (including `data`), `metrics: [metrics.json]`; `.gitignore` ignores `mlruns/`, `.dvc_cache/`, `models/*.joblib`. **Step 4: Run** the test, then `dvc repro` → PASS.
- [ ] **Step 5: Commit** `dvc pipeline with params and metrics`.

### Task 14: README and portfolio polish

**Files:**
- Rewrite: `README.md`; Create: `docs/architecture.md` (one mermaid diagram of the pipeline), `docs/screenshots/` (captured from the running app)

- [ ] **Step 1:** README sections: what it does (one paragraph), screenshots, architecture diagram, quickstart (`python -m venv venv`, activate, `pip install -e ".[dev]"`, `make pipeline`, `make app`, `make api`), results table copied from `metrics.json` (baseline vs best, coverage), design decisions (leak-free features, conformal ranges, why asking-price caveat), project layout, author: Vishesh Singh. State plainly that deployment is not included.
- [ ] **Step 2: Verify:** every command in the quickstart runs from a fresh `venv`; README numbers equal `metrics.json`; `pytest tests/test_repo_hygiene.py` PASS.
- [ ] **Step 3: Commit** `README, architecture diagram, screenshots`.
