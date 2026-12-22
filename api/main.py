"""Small local prediction API: the same estimate and recommendation logic the Streamlit app uses."""
import json
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.paths import CLEANED_DIR, MODELS_DIR, ROOT
from src.predict import AGES, FACINGS, FURNISH_LEVELS, PROPERTY_TYPES, estimate
from src.recommend import recommend

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = ROOT / "metrics.json"
LISTINGS_PATH = CLEANED_DIR / "listings_cleaned.csv"
NOT_READY = "Run the pipeline first: `make pipeline` (or `dvc repro`)."

app = FastAPI(title="Property Intelligence API", version="1.0.0")


def get_artifacts():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail=NOT_READY)
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def get_listings() -> pd.DataFrame:
    if not LISTINGS_PATH.exists():
        raise HTTPException(status_code=503, detail=NOT_READY)
    return pd.read_csv(LISTINGS_PATH)


class PredictRequest(BaseModel):
    city: str
    sector: str
    property_type: Literal[PROPERTY_TYPES]
    area_sqft: float = Field(gt=0, le=200000)
    bhk: int | None = Field(None, ge=1, le=10)
    bathrooms: int | None = Field(None, ge=1, le=10)
    balconies: int = Field(1, ge=0, le=10)
    floor: int | None = Field(None, ge=-1, le=100)
    total_floors: int | None = Field(None, ge=1, le=100)
    furnishing: Literal[tuple(FURNISH_LEVELS)] = "Unfurnished"
    age: Literal[tuple(AGES)] = "1-5 yrs"
    facing: Literal[tuple(FACINGS)] = "unknown"
    servant_room: bool = False
    society: str | None = None
    open_sides: float | None = Field(None, ge=1, le=4)

    @model_validator(mode="after")
    def _flat_or_house_needs_bhk(self):
        if self.property_type != "plot" and self.bhk is None:
            raise ValueError("bhk is required for a flat or house")
        return self


class RecommendRequest(BaseModel):
    city: str
    property_type: Literal[PROPERTY_TYPES]
    budget_cr: float = Field(gt=0, le=1000)
    bhk: int = Field(3, ge=1, le=10)
    area_sqft: float | None = Field(None, gt=0)
    sector: str | None = None
    top_n: int = Field(5, ge=1, le=50)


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
