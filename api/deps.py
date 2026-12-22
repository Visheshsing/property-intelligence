"""Shared loaders and request models for the API and the web pages. Artifacts are read once per process."""
import json
from functools import cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import HTTPException
from pydantic import BaseModel, Field, model_validator

from src.paths import CLEANED_DIR, MODELS_DIR, REPORTS_DIR, ROOT
from src.predict import AGES, FACINGS, FURNISH_LEVELS, PROPERTY_TYPES

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = ROOT / "metrics.json"
LISTINGS_PATH = CLEANED_DIR / "listings_cleaned.csv"
PROJECTS_PATH = CLEANED_DIR / "projects_cleaned.csv"
NOT_READY = "Run the pipeline first: `make pipeline` (or `dvc repro`)."


@cache
def _model():
    return joblib.load(MODEL_PATH)


@cache
def _metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@cache
def _listings() -> pd.DataFrame:
    return pd.read_csv(LISTINGS_PATH)


def get_artifacts():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail=NOT_READY)
    return _model(), _metrics()


def get_listings() -> pd.DataFrame:
    if not LISTINGS_PATH.exists():
        raise HTTPException(status_code=503, detail=NOT_READY)
    return _listings()


@cache
def get_projects() -> pd.DataFrame:
    return pd.read_csv(PROJECTS_PATH) if PROJECTS_PATH.exists() else pd.DataFrame()


def read_report(name: str) -> dict:
    path = REPORTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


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
