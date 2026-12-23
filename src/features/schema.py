"""Single source of truth for which columns the model may see, plus the (target-free) feature engineering."""
import json
from functools import cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "price_cr"
# What listings in the area say is nearby (share naming a metro, railway, ...). Built from the listing text only, never from prices.
AREA_FEATURES = ["area_metro", "area_railway", "area_airport", "area_mall", "area_hospital", "area_school", "area_college",
                 "area_leisure", "area_total"]
ENGINEERED = ["log_area", "floor_ratio", "bath_per_bed", "room_density"]
NUMERIC = ["area_sqft", "bedrooms", "bathrooms", "balconies", "floor", "total_floors", "furnish_items", "feature_count",
           "open_sides", "has_servant_room", "has_study_room", "has_pooja_room", "has_store_room"] + ENGINEERED + AREA_FEATURES
CATEGORICAL = ["city", "property_type", "sector", "society", "area_kind", "age", "facing"]
FEATURES = NUMERIC + CATEGORICAL
# Never model inputs: they are the answer (or derived from it).
LEAKY = ["price_cr", "price_per_sqft"]


@cache
def load_area_profile() -> dict | None:
    """reports/area_profile.json (written by the landmarks stage), or None when the pipeline has not produced it yet."""
    from src.paths import REPORTS_DIR  # local: paths reads PROPERTY_ROOT at import time

    path = REPORTS_DIR / "area_profile.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _attach_area_profile(out: pd.DataFrame) -> pd.DataFrame:
    """Add the area_* columns the frame lacks, by sector; unknown sectors get the all-area average, no profile gives NaN."""
    missing = [c for c in AREA_FEATURES if c not in out.columns]
    if not missing:
        return out
    profile = load_area_profile()
    for c in missing:
        if profile is None or "sector" not in out.columns:
            out[c] = np.nan
        else:
            default = profile["global"][c]
            out[c] = out["sector"].map(lambda s, c=c, default=default: profile["sectors"].get(s, {}).get(c, default))
    return out


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features from inputs only (no price). Safe to call twice; plots/unknowns give NaN, not errors."""
    out = df.copy()
    out["log_area"] = np.log1p(out["area_sqft"].astype(float))
    floors = out["total_floors"].astype(float).where(out["total_floors"] > 0)
    out["floor_ratio"] = out["floor"].astype(float) / floors
    beds = out["bedrooms"].astype(float).where(out["bedrooms"] > 0)
    out["bath_per_bed"] = out["bathrooms"].astype(float) / beds
    out["room_density"] = out["area_sqft"].astype(float) / beds
    return _attach_area_profile(out)


def catboost_columns() -> list[str]:
    """Categorical columns CatBoost encodes natively (including the high-cardinality society)."""
    return list(CATEGORICAL)


def build_linear_preprocessor() -> ColumnTransformer:
    """Impute + scale numerics and one-hot the small categoricals, for models that need numeric input (Ridge).
    `society` has too many values for one-hot, so linear models skip it."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False)
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, [c for c in CATEGORICAL if c != "society"])])


def make_X_and_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = add_engineered(df)
    return df[FEATURES].copy(), df[TARGET]
