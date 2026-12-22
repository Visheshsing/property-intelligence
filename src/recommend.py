"""Recommend real listings that fit a budget. The budget only filters/ranks; it never feeds the price model."""
import re

import numpy as np
import pandas as pd


def _sector_number(sector) -> float:
    m = re.match(r"sector (\d+)", str(sector))
    return float(m.group(1)) if m else np.nan


def _reason(row, bhk: int, sector: str | None) -> str:
    parts = []
    if row["bedrooms"] == bhk:
        parts.append("same BHK")
    elif row["bedrooms"] < bhk:
        parts.append(f"{int(bhk - row['bedrooms'])} BHK smaller")
    else:
        parts.append(f"{int(row['bedrooms'] - bhk)} BHK bigger")
    if sector:
        if row["sector"] == sector:
            parts.append("same sector")
        elif row["sector_gap"] <= 3:
            parts.append("nearby sector")
        else:
            parts.append("different area")
    if not row["within_budget"]:
        parts.append("above your budget")
    return ", ".join(parts)


def recommend(listings: pd.DataFrame, budget_cr: float, bhk: int, area_sqft: float | None = None,
              sector: str | None = None, top_n: int = 5, tolerance: float = 0.10) -> pd.DataFrame:
    """Return up to `top_n` listings with a `reason` column, best first.

    Listings up to budget*(1+tolerance) qualify. If none do, the closest-priced listings are returned
    and flagged with within_budget=False, so the caller can say so.
    """
    if listings.empty:
        return listings.assign(reason=pd.Series(dtype=str), within_budget=pd.Series(dtype=bool))
    df = listings.copy()
    limit = budget_cr * (1 + tolerance)
    df["within_budget"] = df["price_cr"] <= limit
    pool = df[df["within_budget"]]
    fallback = pool.empty
    if fallback:  # nothing affordable: show the cheapest options, cheapest first
        pool = df.nsmallest(top_n, "price_cr")

    pool = pool.copy()
    target = _sector_number(sector) if sector else np.nan
    gap = (pool["sector"].map(_sector_number) - target).abs() if sector else pd.Series(np.nan, index=pool.index)
    pool["sector_gap"] = gap.fillna(99)
    penalty = 2.0 * (pool["bedrooms"] - bhk).abs()
    if area_sqft:
        penalty += 2.0 * (pool["area_sqft"] - area_sqft).abs() / area_sqft
    if sector:
        penalty += np.where(pool["sector"] == sector, 0.0, 0.5 + np.minimum(pool["sector_gap"], 20) / 20)
    pool["score"] = penalty
    top = pool.sort_values("price_cr") if fallback else pool.nsmallest(top_n, "score")
    top["reason"] = top.apply(_reason, axis=1, bhk=bhk, sector=sector)
    return top.drop(columns="sector_gap").reset_index(drop=True)
