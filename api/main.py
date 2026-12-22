"""PropIQ server: the JSON API plus the plain HTML/CSS/JS site in web/, served from one process."""
import json
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI
from fastapi.staticfiles import StaticFiles

from api.deps import (  # noqa: F401
    LISTINGS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NOT_READY,
    PredictRequest,
    RecommendRequest,
    get_artifacts,
    get_listings,
)
from api.web import router as web_router
from src.predict import estimate
from src.recommend import recommend

app = FastAPI(title="PropIQ", version="1.0.0")


@app.get("/health")
def health():
    ready = MODEL_PATH.exists() and METRICS_PATH.exists()
    name = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["best_model"] if ready else None
    return {"status": "ok", "model": name}


@app.post("/predict")
def predict(req: PredictRequest, artifacts=Depends(get_artifacts)):
    model, metrics = artifacts
    return estimate(model, metrics, **req.model_dump()).to_dict()


@app.post("/recommend")
def recommend_listings(req: RecommendRequest, listings: pd.DataFrame = Depends(get_listings)):
    pool = listings[(listings["property_type"] == req.property_type) & (listings["city"] == req.city.lower())]
    recs = recommend(pool, req.budget_cr, req.bhk, req.area_sqft, req.sector, top_n=req.top_n)
    return {"listings": json.loads(recs.to_json(orient="records"))}


app.include_router(web_router)
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent.parent / "web", html=True), name="web")  # keep last
