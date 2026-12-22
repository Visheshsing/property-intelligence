"""App-facing helpers: build a model input row, estimate with a calibrated range and reasons, safe filtering."""
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.explain import top_drivers
from src.features.schema import FEATURES, add_engineered
from src.models.conformal import interval

FURNISH_LEVELS = {"Unfurnished": 0, "Semi-furnished": 4, "Fully furnished": 10}  # ~ median / 75th pct of items listed
AGES = ["0-1 yrs", "1-5 yrs", "5-10 yrs", "10+ yrs", "under construction", "unknown"]
FACINGS = ["unknown", "north", "south", "east", "west", "north-east", "north-west", "south-east", "south-west"]
PROPERTY_TYPES = ("flat", "house", "plot")


@dataclass
class Estimate:
    price_cr: float
    low_cr: float
    high_cr: float
    drivers: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    core_low_cr: float | None = None  # tighter "most likely" range (lower coverage than low_cr..high_cr)
    core_high_cr: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def build_input_row(*, city: str, sector: str, property_type: str, area_sqft: float, bhk: int | None = None,
                    bathrooms: int | None = None, balconies: int = 1, floor: int | None = None,
                    total_floors: int | None = None, furnishing: str = "Unfurnished", age: str = "1-5 yrs",
                    facing: str = "unknown", servant_room: bool = False, society: str | None = None,
                    open_sides: float | None = None) -> pd.DataFrame:
    """One row with exactly the model's feature columns, in training order. Plots carry no rooms/floors (NaN)."""
    if property_type not in PROPERTY_TYPES:
        raise ValueError(f"property_type must be one of {PROPERTY_TYPES}, got {property_type!r}")
    if area_sqft is None or area_sqft <= 0:
        raise ValueError("area_sqft must be > 0")
    is_plot = property_type == "plot"
    if not is_plot and (bhk is None or bhk < 1):
        raise ValueError("bhk must be >= 1 for a flat or house")
    nan = np.nan
    row = {
        "area_sqft": float(area_sqft), "bedrooms": nan if is_plot else float(bhk),
        "bathrooms": nan if is_plot else float(bathrooms if bathrooms is not None else bhk),
        "balconies": nan if is_plot else float(balconies),
        "floor": nan if (is_plot or floor is None) else float(floor),
        "total_floors": nan if (is_plot or total_floors is None) else float(total_floors),
        "furnish_items": nan if is_plot else float(FURNISH_LEVELS[furnishing]), "feature_count": nan,
        "open_sides": float(open_sides if open_sides is not None else 1) if is_plot else nan,
        "has_servant_room": 0 if is_plot else int(servant_room), "has_study_room": 0, "has_pooja_room": 0, "has_store_room": 0,
        "city": city.lower(), "property_type": property_type, "sector": sector.lower(),
        "society": nan if not society else society.lower(),
        "area_kind": "plot" if is_plot else ("super" if property_type == "flat" else "built"),
        "age": "unknown" if is_plot else age, "facing": "unknown" if is_plot else facing,
    }
    return add_engineered(pd.DataFrame([row]))[FEATURES]


def unusual_combination(bhk: int | None, area_sqft: float) -> str | None:
    """A gentle warning when size and rooms don't fit together (e.g. 6 BHK in 300 sq ft)."""
    if not bhk:
        return None
    per_room = area_sqft / bhk
    if per_room < 250:
        return "That is very little space per bedroom, so the estimate may be less reliable. Please double-check the area and BHK."
    if per_room > 2500:
        return "That is a lot of space per bedroom, so the estimate may be less reliable. Please double-check the area and BHK."
    return None


def estimate(model, metrics: dict, **inputs) -> Estimate:
    """Price estimate, a calibrated likely range, the top reasons, and any warnings about unusual inputs."""
    row = build_input_row(**inputs)
    price = float(model.predict(row)[0])
    low, high = interval(price, metrics["conformal"])
    warning = unusual_combination(inputs.get("bhk"), inputs["area_sqft"]) if inputs["property_type"] != "plot" else None
    core = interval(price, metrics["conformal_core"]) if "conformal_core" in metrics else (None, None)
    return Estimate(price_cr=price, low_cr=low, high_cr=high, core_low_cr=core[0], core_high_cr=core[1], drivers=top_drivers(model, row), warnings=[warning] if warning else [])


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


def fair_prices(model, listings: pd.DataFrame) -> pd.Series:
    """The model's fair price (₹ crore) for every listing, aligned to the listings' index. Used for deal labels."""
    frame = add_engineered(listings)[FEATURES]
    return pd.Series(model.predict(frame), index=listings.index, name="fair_price_cr")
