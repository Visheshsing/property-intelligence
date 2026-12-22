# Property Price Studio (FastAPI + web UI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Streamlit app with a FastAPI service and a custom single-page web UI, delete everything unrelated to the 99acres dataset, and keep the working ML pipeline.

**Architecture:** The existing pipeline (`src/`: ingest → clean → features → train → evaluate) is kept; it produces `models/best_model.joblib`, `metrics.json` and `data/cleaned/listings_cleaned.csv`. A thin FastAPI layer (`api/`) loads those artifacts once and exposes JSON endpoints that call the already-tested pure functions (`src/predict.py`, `src/recommend.py`, `src/analytics.py`). A static frontend (`web/`) calls the API; it is served by FastAPI itself, so one process serves everything.

**Tech Stack:** Python 3.13, FastAPI + Uvicorn, Pydantic v2, pandas, scikit-learn 1.6.1, xgboost 3.0.0, plain HTML/CSS/JavaScript (no build step), Plotly.js (CDN), pytest + FastAPI TestClient, Docker.

**Spec:** `docs/superpowers/plans/2026-12-22-bug-fixes.md` (approved product behaviour: estimate + range, budget comparison, recommendations, clickable analytics, city-neutral). This plan changes only the delivery layer and the repo contents. The stack (FastAPI + vanilla JS + Plotly.js) is my call; it can be swapped (Gradio/Dash) without touching Tasks 1–2.

## Global Constraints

- Data source is the 99acres CSVs in `data/external/` only; the `price_per_sqft` and price columns are never model inputs; the budget never enters the price model.
- City-neutral: no city name in code, titles, routes or file names (cities come from the data).
- No absolute user paths; every stage and the API start from `Path(__file__)`-relative paths.
- Pinned runtime versions: `scikit-learn==1.6.1`, `xgboost==3.0.0`, `pandas==2.2.3`, `numpy` as installed with them (the saved model must load).
- The frontend must render listing text with `textContent` (never `innerHTML`) and open only `https://` links.
- Keep `LICENSE` untouched (authorship decision belongs to the user).
- No account or paid service is required to run anything.

## Review Focus

- Invalid request (area ≤ 0, unknown city/sector/property type, BHK 0): API returns 422 JSON with a readable message; the UI shows it next to the form and does not blank the page.
- Sector with very few listings or absent from training: estimate still returns (unseen category handled), no 500.
- Filters that match nothing: `/api/analytics` returns `n: 0` and empty lists, UI shows "no listings match", no chart errors.
- Artifacts missing (fresh clone, pipeline not run): `/api/health` says `ready: false` with the missing paths; the UI shows run instructions instead of a broken page; the server still starts.
- `top_n`/`limit` abuse (e.g. 10⁶) is capped; listing text containing `<script>` is displayed as text.

---

## Final repository layout

```
api/            main.py  schemas.py  service.py
web/            index.html  app.js  styles.css
src/            paths.py predict.py recommend.py analytics.py
                data/{dataingetion,datacleaning}.py  features/{schema,featureeng}.py  models/{train,evaluation}.py
tests/          (existing 5 files) + test_api_*.py
data/external/  the 99acres CSVs (git-ignored: raw data)
params.yaml  dvc.yaml  pyproject.toml  requirements.txt  Dockerfile  README.md  LICENSE
```

## Deletions (Task 1 executes these after the user approves this plan)

`helpercode/`, `notebooks/`, `references/`, `reports/`, `streamlit_app/`, `venv/` (Mac virtualenv), `src.egg-info/`, `src/visualization/`, `src/models/resister_model.py` (needs an external DagsHub account), `Makefile`, `tox.ini` (cookiecutter leftovers), `docs/{Makefile,make.bat,conf.py,index.rst,commands.rst,getting-started.rst}` (empty Sphinx; only `docs/superpowers/` stays), `.gitmodules`, `run_information.json`, `.env.example` (DagsHub vars), `setup.py` (replaced by `pyproject.toml`). **Needs your call:** `setup.py` and `docs/conf.py` carry your friend's name as author; deleting them removes that credit. `LICENSE` stays.

---

### Task 1: Clean the repository and trim the pipeline

**Files:** delete the list above; Modify `dvc.yaml`, `requirements.txt`, `.gitignore`, `src/models/evaluation.py`; Create `pyproject.toml`.

**Interfaces:**
- Produces: `pyproject.toml` (`name="property-price-studio"`, `requires-python=">=3.11"`, packages `src`, `api`) so `import src...` works after `pip install -e .`.
- `evaluation.py` no longer imports `dagshub`/`mlflow`; it still writes `metrics.json` and `models/best_model.joblib`.
- `dvc.yaml` stages: `dataingetion, datacleaning, featureeng, model_building, evaluation` (no `model_register`).

- [ ] **Step 1: Write failing test** `tests/test_repo_layout.py::test_no_legacy_or_external_service_code`: assert `helpercode`, `streamlit_app`, `notebooks`, `venv` directories do not exist; no `.py` file under `src/` or `api/` contains `dagshub` or `streamlit`; `dvc.yaml` has no `model_register`.
- [ ] **Step 2: Run** `pytest tests/test_repo_layout.py -v`. Expected: FAIL.
- [ ] **Step 3: Delete** the listed paths; remove the MLflow block from `evaluation.py`; edit `dvc.yaml`; write `pyproject.toml`; rewrite `requirements.txt` (pinned versions above plus `fastapi`, `uvicorn[standard]`, `pydantic>=2`, `pyyaml`, `pytest`, `httpx`; `dvc` optional comment); add `data/external/` to `.gitignore`.
- [ ] **Step 4: Run** `pytest -q` and the five stage scripts in order. Expected: all tests pass; `metrics.json` regenerated; `test_mae_cr` within 0.02 of 0.56.

### Task 2: Service layer

**Files:** Create `api/__init__.py`, `api/service.py`; Test `tests/test_api_service.py`.

**Interfaces:**
- Produces: `class ArtifactsMissing(Exception)` with `.missing: list[str]`; `@dataclass class Artifacts: listings: pd.DataFrame; model: object; metrics: dict`; `load_artifacts(root: Path = ROOT) -> Artifacts` (raises `ArtifactsMissing` listing absent relative paths); `meta(a: Artifacts) -> dict` with keys `cities, sectors (city→list), ages, facings, furnishing, bhk, budget_bands, model {name,test_mae_cr,test_r2,baseline_mae_cr}, listings`; `estimate(a, req: dict) -> dict` with keys `estimate_cr, low_cr, high_cr, budget_message, options`; `recommend_items(a, city, property_type, bhk, budget_cr, sector, area_sqft, top_n) -> dict {within_budget, items}`; `analytics(a, cities, property_type, bhks, bands, sectors, sort) -> dict {n, summary, sectors, by_bhk, by_age, comparison, listings}`; `to_listing(row) -> dict` with keys `city, sector, property_type, bedrooms, bathrooms, area_sqft, price_cr, price_per_sqft, age, link, reason`. `top_n` capped at 50, `listings` at 200.

- [ ] **Step 1: Write failing tests** (use a small tmp artifacts fixture built from `data/cleaned` sample + a stub model with `predict`): `test_load_artifacts_reports_missing_paths`, `test_meta_lists_sectors_per_city_with_min_5_listings`, `test_estimate_returns_range_and_options` (`low_cr < estimate_cr < high_cr`), `test_unknown_sector_still_estimates`, `test_analytics_empty_filter_returns_n_zero`, `test_top_n_is_capped_at_50`.
- [ ] **Step 2: Run** them. Expected: FAIL (`ModuleNotFoundError: api.service`).
- [ ] **Step 3: Implement** by composing `src.predict.build_input_row/estimate_with_range/budget_message`, `src.recommend.recommend`, `src.analytics.*`; NaN → `None` in outputs so JSON is valid.
- [ ] **Step 4: Run** the tests. Expected: PASS.

### Task 3: HTTP API

**Files:** Create `api/schemas.py`, `api/main.py`; Test `tests/test_api_http.py`.

**Interfaces:**
- Consumes: Task 2 functions.
- Produces: `app: FastAPI` in `api/main.py`. Routes: `GET /api/health -> {ready: bool, missing: list[str]}`; `GET /api/meta`; `POST /api/estimate` (body `EstimateRequest`: `city, sector, property_type: Literal["flat","house"], bhk: int 1..10, area_sqft: float 100..20000, budget_cr: float >0, bathrooms?, balconies?, floor?, total_floors?, furnishing?, age?, facing?, servant_room?`); `GET /api/recommend`; `GET /api/analytics` (list params as repeated query keys `bhks=3&bhks=4`); `GET /` serves `web/index.html`, `/static` serves `web/`. When artifacts are missing every data route returns 503 `{detail: {ready:false, missing:[...]}}`.

- [ ] **Step 1: Write failing tests** with `TestClient`: `test_health_ready_true_with_artifacts`, `test_estimate_422_on_zero_area_with_message`, `test_estimate_422_on_unknown_property_type`, `test_missing_artifacts_gives_503_and_health_not_ready`, `test_analytics_filters_match_service`, `test_root_serves_html`.
- [ ] **Step 2: Run**. Expected: FAIL.
- [ ] **Step 3: Implement** with a lifespan that tries `load_artifacts` and stores result or the `ArtifactsMissing` on `app.state`; unknown city/sector → 422 via validator against `meta`.
- [ ] **Step 4: Run** tests, then `uvicorn api.main:app` and `curl /api/health`. Expected: PASS; `{"ready":true,...}`.

### Task 4: Frontend shell and Estimate tab

**Files:** Create `web/index.html`, `web/app.js`, `web/styles.css`; Test `tests/test_web_static.py`.

**Interfaces:** `app.js` exposes `api(path, options) -> Promise<json>` (throws `Error(message)` using the 422/503 detail), `renderEstimate(res)`, tab switching by `data-tab`. Estimate tab: city/sector/type/BHK/area/budget controls plus "More options"; result card shows estimate, range bar, budget message and an options table; updates 300 ms after the last input change (debounced).

- [ ] **Step 1: Write failing tests**: `test_index_has_three_tabs` (HTML contains `data-tab="estimate"`, `"explore"`, `"market"`), `test_app_js_never_uses_innerhtml` (regex on `web/app.js` finds no `innerHTML`), `test_external_links_are_https_only` (the JS contains the `startsWith("https://")` guard).
- [ ] **Step 2: Run**. Expected: FAIL.
- [ ] **Step 3: Implement** the shell: header with model accuracy badge from `/api/meta`, tab bar, Estimate tab, error banner, "not ready" screen showing `missing` paths and the pipeline commands.
- [ ] **Step 4: Run** tests; open `http://127.0.0.1:8000/`, change BHK and area. Expected: estimate updates without a page reload; setting area to 0 shows the API message inline.

### Task 5: Explore (recommendations) tab

**Files:** Modify `web/app.js`, `web/index.html`, `web/styles.css`.

**Interfaces:** Consumes `GET /api/recommend`. Cards (not a table): price, BHK, size, sector, reason chips ("same BHK", "nearby sector"), "Open listing" link; a banner when `within_budget` is false.

- [ ] **Step 1: Write failing test** `tests/test_api_http.py::test_recommend_flags_when_nothing_fits_budget` (budget 0.1 → `within_budget` false, items sorted by price ascending).
- [ ] **Step 2: Run**. Expected: FAIL if the endpoint ignores the flag, otherwise PASS (guards Task 3).
- [ ] **Step 3: Implement** the tab: pill controls for BHK, slider for budget, optional sector/area, results re-render on change.
- [ ] **Step 4: Run** `pytest -q`; manual check of the tab with budget 0.1. Expected: warning banner plus cheapest cards.

### Task 6: Market (analytics) tab

**Files:** Modify `web/app.js`, `web/index.html`, `web/styles.css`.

**Interfaces:** Consumes `GET /api/analytics`. Filter bar: city/BHK/budget pills, type segmented control, "Reset". Summary cards, Plotly horizontal bar of sectors (click a bar toggles it into the `sectors` filter and refetches), grouped bar by BHK, bar by age, comparison table, listings table with sortable headers.

- [ ] **Step 1: Write failing test** `test_analytics_sector_click_filters_everything`: `sectors=sector 56` gives `n` equal to the count of that sector in the data and every returned listing has that sector.
- [ ] **Step 2: Run**. Expected: FAIL if `sectors` is not applied end to end.
- [ ] **Step 3: Implement** the tab; clicking the chart background or Reset clears `sectors`; empty `n==0` shows a message instead of charts.
- [ ] **Step 4: Run** `pytest -q`; manual: click two bars, then a BHK pill, then Reset. Expected: cards and charts follow each click.

### Task 7: Packaging, docs, deploy

**Files:** Create `Dockerfile`, `.dockerignore`; Modify `README.md`.

**Interfaces:** `docker run -p 8000:8000 <image>` serves the app; image contains `api/ web/ src/ models/best_model.joblib metrics.json data/cleaned/listings_cleaned.csv` only (no raw data).

- [ ] **Step 1: Write failing test** `tests/test_repo_layout.py::test_dockerfile_excludes_raw_data` (`.dockerignore` lists `data/external` and `data/raw`).
- [ ] **Step 2: Run**. Expected: FAIL.
- [ ] **Step 3: Write** `Dockerfile` (`python:3.13-slim`, install pinned requirements, copy the artifacts above, `CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}`), `.dockerignore`, and a README covering: what it does, screenshots placeholder, run locally (`pip install -r requirements.txt`, pipeline commands, `uvicorn api.main:app --reload`), tests, adding another city (`params.yaml` `data.sources`), free deploy on Hugging Face Spaces (Docker) or Render, accuracy table from `metrics.json`.
- [ ] **Step 4: Run** `pytest -q`. Expected: all pass. If Docker is installed, `docker build .` and `curl localhost:8000/api/health`.

---

## Self-review

- **Coverage:** reconstruct from dataset (Tasks 1–2 keep and verify the pipeline); remove irrelevant things (Task 1 list); replace Streamlit with a better UI (Tasks 3–6); free deploy (Task 7); the five Review Focus items each have a test in Tasks 2–6.
- **Consistency:** `Artifacts`, `load_artifacts`, `to_listing` and endpoint names are defined in Tasks 2–3 and used unchanged in 4–6.
- **Risks:** (1) deletion is destructive and the folder is not a git repo, so there is no undo: back the folder up first. (2) The frontend can only be checked by opening it in a browser; unit tests cover the API and static rules only. (3) Plotly.js loads from a CDN, so the Market tab needs an internet connection unless the file is vendored into `web/`.
