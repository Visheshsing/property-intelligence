"""JSON endpoints behind the website (web/). Every price sent to the browser is in Lac (1 Cr = 100 Lac)."""
import json

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import Field

from api.deps import PredictRequest, get_artifacts, get_listings, get_projects, read_report
from src.analytics import (
    age_takeaway,
    bhk_takeaway,
    sector_table,
    sector_takeaway,
    summarize,
    type_takeaway,
    value_sectors,
)
from src.art import hero_art, property_art
from src.explain import global_importance
from src.features.schema import FEATURES, add_engineered
from src.money import cr_to_lac, lac_to_cr
from src.nearby import nearby_estimates, nearby_sectors
from src.predict import AGES, FACINGS, FURNISH_LEVELS, PROPERTY_TYPES, budget_message, estimate, fair_prices
from src.recommend import deal_label, featured_listings, new_launches, recommend

router = APIRouter(prefix="/api")
_fair_cache: dict = {}
TYPE_NAMES = {"flat": "Flat", "house": "Independent house", "plot": "Plot"}


def _fair(model, listings: pd.DataFrame) -> pd.Series:
    key = (id(model), len(listings))
    if key not in _fair_cache:
        _fair_cache.clear()
        _fair_cache[key] = fair_prices(model, listings)
    return _fair_cache[key]


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))  # NaN becomes null


def _places(sector: str) -> dict:
    return read_report("landmarks.json").get(sector, {})


def _listing_places() -> dict:
    return read_report("listing_landmarks.json")


def _lac(x) -> float | None:
    return None if x is None or pd.isna(x) else round(float(cr_to_lac(x)), 1)


def _areas(listings: pd.DataFrame) -> pd.Series:
    counts = listings["sector"].value_counts()
    return counts[(counts >= 3) & (counts.index != "other")]


def _listing_cards(df: pd.DataFrame) -> list[dict]:
    out, places = [], _listing_places()
    for i, r in df.iterrows():
        beds = None if pd.isna(r.get("bedrooms")) else int(r["bedrooms"])
        out.append({
            "title": f"{TYPE_NAMES.get(r['property_type'], 'Property')} in {str(r['sector']).title()}",
            "type": r["property_type"], "sector": r["sector"], "bhk": beds, "area_sqft": round(float(r["area_sqft"])),
            "price_lac": _lac(r["price_cr"]), "fair_lac": _lac(r.get("fair_price_cr")),
            "deal": r.get("deal_label"), "reason": r.get("reason"), "within_budget": bool(r.get("within_budget", True)),
            "places": places.get(r.get("property_id"), {}), "link": r["link"] if isinstance(r.get("link"), str) else None, "art": property_art(r["property_type"], seed=int(i)),
        })
    return out


@router.get("/home")
def home(listings: pd.DataFrame = Depends(get_listings), artifacts=Depends(get_artifacts)):
    model, metrics = artifacts
    best = metrics["models"][metrics["best_model"]]
    areas = _areas(listings)
    return {
        "hero_art": hero_art(),
        "stats": {"listings": len(listings), "areas": int(listings["sector"].nunique()),
                  "error_pct": best.get("test_mdape"), "coverage": metrics["coverage_on_test"]},
        "areas": [{"sector": s, "count": int(n)} for s, n in areas.sort_index().items()],
        "featured": _listing_cards(featured_listings(listings, _fair(model, listings), n=6).assign(
            deal_label=lambda d: [deal_label(a, f) for a, f in zip(d["price_cr"], d["fair_price_cr"])]) if len(listings) else listings),
    }


@router.get("/options")
def options(listings: pd.DataFrame = Depends(get_listings)):
    sectors: dict = {}
    for (city, ptype), g in listings.groupby(["city", "property_type"]):
        counts = g["sector"].value_counts()
        sectors.setdefault(city, {})[ptype] = sorted(s for s in counts[counts >= 3].index if s != "other")
    return {"cities": sorted(listings["city"].unique()), "property_types": list(PROPERTY_TYPES), "sectors": sectors,
            "ages": AGES, "facings": FACINGS, "furnishing": list(FURNISH_LEVELS)}


@router.get("/area")
def area(sector: str, listings: pd.DataFrame = Depends(get_listings)):
    here = listings[listings["sector"] == sector]
    if here.empty:
        raise HTTPException(status_code=404, detail="We have no listings in that area.")
    return {"sector": sector, "median_price_lac": _lac(here["price_cr"].median()),
            "median_per_sqft": round(float(here["price_per_sqft"].median())), "listings": len(here),
            "by_type": {t: int(n) for t, n in here["property_type"].value_counts().items()},
            "landmarks": _places(sector)}


class EstimateRequest(PredictRequest):
    budget_lac: float = Field(200, gt=0, le=100000)


@router.post("/estimate")
def estimate_price(req: EstimateRequest, listings: pd.DataFrame = Depends(get_listings), artifacts=Depends(get_artifacts)):
    model, metrics = artifacts
    inputs = req.model_dump(exclude={"budget_lac"})
    try:
        est = estimate(model, metrics, **inputs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    budget = lac_to_cr(req.budget_lac)
    n_area = int((listings["sector"] == req.sector).sum())
    warnings = list(est.warnings)
    if n_area < 10:
        warnings.append(f"We only have {n_area} listing{'s' if n_area != 1 else ''} in this area, so treat the estimate as a rough guide. They are shown below.")
    nearby = nearby_estimates(model, listings, inputs, est.price_cr)
    pool = listings[(listings["property_type"] == req.property_type) & (listings["city"] == req.city)]
    fair = _fair(model, listings)
    here = pool[pool["sector"] == req.sector]
    here = here.assign(fair_price_cr=fair.reindex(here.index))
    here = here.assign(deal_label=[deal_label(a, f) for a, f in zip(here["price_cr"], here["fair_price_cr"])])
    here = here.iloc[(here["area_sqft"] - req.area_sqft).abs().argsort()].head(6)  # closest in size first
    recs = recommend(pool, budget, req.bhk or 3, req.area_sqft, req.sector, top_n=6, fair_price=fair)
    return {
        "price_lac": _lac(est.price_cr), "low_lac": _lac(est.low_cr), "high_lac": _lac(est.high_cr),
        "core_low_lac": _lac(est.core_low_cr), "core_high_lac": _lac(est.core_high_cr),
        "core_coverage": metrics.get("conformal_core", {}).get("coverage"),
        "coverage": metrics["conformal"]["coverage"], "budget_message": budget_message(budget, est.price_cr),
        "warnings": warnings, "landmarks": _places(req.sector),
        "drivers": [{"label": d["label"], "effect_lac": _lac(d["effect_cr"]), "direction": d["direction"]} for d in est.drivers],
        "nearby": [{"sector": r.sector, "price_lac": _lac(r.price_cr), "diff_pct": round(float(r.diff_pct), 1), "listings": int(r.listings)}
                   for r in nearby.itertuples()],
        "area_listings": _listing_cards(here), "area_listing_count": n_area,
        "recommendations": _listing_cards(recs), "nothing_in_budget": bool(len(recs) and not recs["within_budget"].any()),
    }


@router.get("/listings")
def listing_search(city: str, property_type: str = Query(pattern="^(flat|house|plot)$"), budget_lac: float = Query(200, gt=0),
                   bhk: int = Query(3, ge=1, le=10), sector: str | None = None, nearby_only: bool = False,
                   listings: pd.DataFrame = Depends(get_listings), artifacts=Depends(get_artifacts)):
    model, _ = artifacts
    budget = lac_to_cr(budget_lac)
    pool = listings[(listings["property_type"] == property_type) & (listings["city"] == city)]
    if sector and nearby_only:
        pool = pool[pool["sector"].isin([sector, *nearby_sectors(pool["sector"].unique(), sector)])]
    recs = recommend(pool, budget, bhk, None, sector, top_n=12, fair_price=_fair(model, listings))
    projects = get_projects()
    launches = new_launches(projects, budget, bhk, sector) if len(projects) else projects
    keep = [c for c in ("project", "sector", "bhk", "price_min_cr", "price_max_cr", "fit", "link") if c in launches.columns]
    distances = read_report("project_distances.json")
    launch_rows = [{**{k: v for k, v in r.items() if k not in ("price_min_cr", "price_max_cr")},
                    "min_lac": _lac(r.get("price_min_cr")), "max_lac": _lac(r.get("price_max_cr")),
                    "distances": distances.get(r.get("project"), {})}
                   for r in _records(launches[keep])] if len(launches) else []
    return {"listings": _listing_cards(recs), "launches": launch_rows,
            "nothing_in_budget": bool(len(recs) and not recs["within_budget"].any())}


@router.get("/market")
def market(property_type: str = "All", listings: pd.DataFrame = Depends(get_listings)):
    df = listings if property_type == "All" else listings[listings["property_type"] == property_type]
    if df.empty:
        raise HTTPException(status_code=404, detail="No listings for that selection.")
    top = sector_table(df, "Most expensive", top=12)
    s = summarize(df)
    bhk = df[(df["bedrooms"] >= 1) & (df["bedrooms"] <= 6)].groupby("bedrooms")["price_cr"].median().sort_index()
    ages = df.groupby("age")["price_per_sqft"].median()
    return {
        "summary": {"listings": s["listings"], "median_price_lac": _lac(s["median_price_cr"]),
                    "median_per_sqft": round(s["median_price_per_sqft"]), "median_area_sqft": round(s["median_area_sqft"])},
        "expensive": [{"sector": r.sector, "per_sqft": round(r.median_price_per_sqft), "price_lac": _lac(r.median_price_cr), "listings": int(r.listings)}
                      for r in top.itertuples()],
        "value": [{"sector": r.sector, "per_sqft": round(r.median_price_per_sqft), "price_lac": _lac(r.median_price_cr), "listings": int(r.listings)}
                  for r in value_sectors(df).itertuples()],
        "bhk": [{"bhk": int(k), "price_lac": _lac(v)} for k, v in bhk.items()],
        "age": [{"age": k, "per_sqft": round(float(v))} for k, v in ages.items() if k in AGES and k != "unknown"],
        "takeaways": [t for t in (sector_takeaway(top, df), bhk_takeaway(df), age_takeaway(df), type_takeaway(df)) if t],
    }


@router.get("/model")
def model_info(listings: pd.DataFrame = Depends(get_listings), artifacts=Depends(get_artifacts)):
    model, metrics = artifacts
    best = metrics["models"][metrics["best_model"]]
    sample = add_engineered(listings.sample(min(300, len(listings)), random_state=0))[FEATURES]
    imp = global_importance(model, sample).head(8)
    quality = read_report("data_quality.json")
    return {
        "model": metrics["best_model"],
        "typical_error_pct": best.get("test_mdape"), "baseline_error_pct": metrics.get("baseline_mdape"),
        "mae_lac": _lac(best["test_mae_cr"]), "baseline_mae_lac": _lac(metrics["baseline_mae_cr"]),
        "coverage_target": metrics["conformal"]["coverage"], "coverage": metrics["coverage_on_test"],
        "importance": [{"label": r.label, "importance": round(float(r.importance), 4)} for r in imp.itertuples()],
        "segments": [{"type": s["property_type"], "band": s["price_band"], "mae_lac": _lac(s["mae_cr"]), "mape": s["mape"], "n": s["n"]}
                     for s in metrics.get("segments", [])],
        "data": {"listings": len(listings), "train": metrics["n_train"], "calibration": metrics["n_calibration"], "test": metrics["n_test"],
                 "missing": [m for m in quality.get("missing", []) if m["pct"] > 10][:3]},
        "limitations": read_report("model_card.json").get("limitations", ["Prices are asking prices from listings, not final sale prices."]),
    }
