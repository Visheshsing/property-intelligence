"""Nearby areas. Location data is only the sector name, so 'nearby' means a sector with a close number
(sector 56 -> 53..59). It is not real distance; there are no map coordinates in the data."""
import re

import numpy as np
import pandas as pd

from src.predict import build_input_row


def sector_number(sector) -> float:
    m = re.match(r"sector (\d+)", str(sector))
    return float(m.group(1)) if m else np.nan


def nearby_sectors(all_sectors, sector: str, window: int = 3) -> list[str]:
    """Other numbered sectors within `window` of `sector`, closest first. Empty if `sector` has no number."""
    base = sector_number(sector)
    if np.isnan(base):
        return []
    found = [(abs(sector_number(s) - base), sector_number(s), s) for s in dict.fromkeys(all_sectors)
             if s != sector and abs(sector_number(s) - base) <= window]
    return [s for _, _, s in sorted(found)]


def nearby_estimates(model, listings: pd.DataFrame, inputs: dict, base_price: float, window: int = 3) -> pd.DataFrame:
    """The model's price for the same property in each nearby area, versus the chosen area's `base_price`."""
    cols = ["sector", "price_cr", "diff_pct", "listings"]
    pool = listings[(listings["city"] == inputs["city"]) & (listings["property_type"] == inputs["property_type"])]
    counts = pool["sector"].value_counts()
    sectors = nearby_sectors(counts.index, inputs["sector"], window)
    if not sectors:
        return pd.DataFrame(columns=cols)
    rows = pd.concat([build_input_row(**{**inputs, "sector": s}) for s in sectors], ignore_index=True)
    prices = model.predict(rows)
    return pd.DataFrame({"sector": sectors, "price_cr": prices, "diff_pct": (prices / base_price - 1) * 100,
                         "listings": [int(counts[s]) for s in sectors]})[cols]
