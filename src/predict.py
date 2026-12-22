"""App-facing helpers: build a model input row, estimate with a range, safe filtering."""
import numpy as np
import pandas as pd

from src.features.schema import FEATURES, add_engineered

FURNISH_LEVELS = {"Unfurnished": 0, "Semi-furnished": 4, "Fully furnished": 10}  # ~ median / 75th pct of items listed
AGES = ["0-1 yrs", "1-5 yrs", "5-10 yrs", "10+ yrs", "under construction", "unknown"]
FACINGS = ["unknown", "north", "south", "east", "west", "north-east", "north-west", "south-east", "south-west"]


def build_input_row(*, city: str, sector: str, property_type: str, bhk: int, area_sqft: float, bathrooms: int | None = None,
                    balconies: int = 1, floor: int | None = None, total_floors: int | None = None,
                    furnishing: str = "Unfurnished", age: str = "1-5 yrs", facing: str = "unknown",
                    servant_room: bool = False, society: str | None = None) -> pd.DataFrame:
    """One row with exactly the model's feature columns, in training order."""
    if property_type not in ("flat", "house"):
        raise ValueError(f"property_type must be 'flat' or 'house', got {property_type!r}")
    if bhk < 1 or area_sqft <= 0:
        raise ValueError("bhk must be >= 1 and area_sqft > 0")
    row = {
        "area_sqft": float(area_sqft), "bedrooms": float(bhk),
        "bathrooms": float(bathrooms if bathrooms is not None else bhk), "balconies": float(balconies),
        "floor": np.nan if floor is None else float(floor),
        "total_floors": np.nan if total_floors is None else float(total_floors),
        "furnish_items": float(FURNISH_LEVELS[furnishing]), "feature_count": np.nan,
        "open_sides": np.nan, "has_servant_room": int(servant_room), "has_study_room": 0, "has_pooja_room": 0, "has_store_room": 0,
        "city": city.lower(), "society": np.nan if not society else society.lower(), "property_type": property_type, "sector": sector.lower(),
        "area_kind": "super" if property_type == "flat" else "built", "age": age, "facing": facing,
    }
    return add_engineered(pd.DataFrame([row]))[FEATURES]


def estimate_with_range(model, row: pd.DataFrame, metrics: dict) -> tuple[float, float, float]:
    """(estimate, low, high) in Cr. The range comes from held-out test errors of the chosen model."""
    est = float(model.predict(row)[0])
    stats = metrics["models"][metrics["best_model"]]
    return est, est * float(np.exp(stats["log_ratio_p10"])), est * float(np.exp(stats["log_ratio_p90"]))


def budget_message(budget_cr: float, estimate_cr: float) -> str:
    diff = (budget_cr - estimate_cr) / estimate_cr
    if abs(diff) <= 0.05:
        return "Your budget is in line with the estimated market price."
    if diff < 0:
        return f"Your budget is about {abs(diff):.0%} below the estimated price: expect to compromise on size, floor or location."
    return f"Your budget is about {diff:.0%} above the estimated price: you have room to negotiate or upgrade."


def slider_bounds(series: pd.Series):
    """(min, max) for a slider, or None if the series is empty or constant (sliders crash on that)."""
    s = series.dropna()
    if s.empty or s.min() == s.max():
        return None
    return float(s.min()), float(s.max())


def apply_filters(df: pd.DataFrame, property_types=None, price_range=None, bedrooms=None) -> pd.DataFrame:
    out = df
    if property_types:
        out = out[out["property_type"].isin(property_types)]
    if price_range:
        out = out[out["price_cr"].between(*price_range)]
    if bedrooms:
        out = out[out["bedrooms"].isin(bedrooms)]
    return out
