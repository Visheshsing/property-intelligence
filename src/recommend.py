"""Recommend real listings that fit a budget. The budget only filters/ranks; it never feeds the price model."""
import re

import numpy as np
import pandas as pd


def _sector_number(sector) -> float:
    m = re.match(r"sector (\d+)", str(sector))
    return float(m.group(1)) if m else np.nan


def deal_label(asking_cr: float, fair_cr: float) -> str:
    """How the asking price compares with the model's fair price: good deal (>=10% below), fair, or above market."""
    if fair_cr is None or not np.isfinite(fair_cr) or fair_cr <= 0:
        return ""
    ratio = asking_cr / fair_cr
    if ratio <= 0.90:
        return "Good deal"
    if ratio > 1.10:
        return "Above market"
    return "Fair price"


def _reason(row, bhk: int, sector: str | None) -> str:
    parts = []
    if pd.isna(row["bedrooms"]):
        parts.append("plot")
    elif row["bedrooms"] == bhk:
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
              sector: str | None = None, top_n: int = 5, tolerance: float = 0.10,
              fair_price: pd.Series | None = None) -> pd.DataFrame:
    """Return up to `top_n` listings with `reason`, `within_budget` and (given `fair_price`) a `deal_label`, best first.

    Listings up to budget*(1+tolerance) qualify and are ranked by fit (BHK, size, sector). If none do, every
    listing is ranked by fit plus how far above the budget it is, and flagged within_budget=False.
    """
    if listings.empty:
        return listings.assign(reason=pd.Series(dtype=str), within_budget=pd.Series(dtype=bool))
    df = listings.copy()
    if fair_price is not None:
        df["fair_price_cr"] = fair_price.reindex(df.index)
        df["deal_label"] = [deal_label(a, f) for a, f in zip(df["price_cr"], df["fair_price_cr"])]
    df["within_budget"] = df["price_cr"] <= budget_cr * (1 + tolerance)
    pool = df[df["within_budget"]]
    over_budget = pool.empty
    if over_budget:
        pool = df

    pool = pool.copy()
    target = _sector_number(sector) if sector else np.nan
    gap = (pool["sector"].map(_sector_number) - target).abs() if sector else pd.Series(np.nan, index=pool.index)
    pool["sector_gap"] = gap.fillna(99)
    beds = pool["bedrooms"].fillna(bhk)  # plots have no bedrooms: neutral on that criterion
    penalty = 2.0 * (beds - bhk).abs()
    if area_sqft:
        penalty += 2.0 * (pool["area_sqft"] - area_sqft).abs() / area_sqft
    if sector:
        penalty += np.where(pool["sector"] == sector, 0.0, 0.5 + np.minimum(pool["sector_gap"], 20) / 20)
    if over_budget:  # nothing affordable: prefer the closest to the budget among the best fits
        penalty += np.log(pool["price_cr"] / budget_cr)
    pool["score"] = penalty
    top = pool.nsmallest(top_n, "score").copy()
    top["reason"] = top.apply(_reason, axis=1, bhk=bhk, sector=sector)
    return top.drop(columns="sector_gap").reset_index(drop=True)


def new_launches(projects: pd.DataFrame, budget_cr: float, bhk: int, sector: str | None = None, top_n: int = 10,
                 tolerance: float = 0.10) -> pd.DataFrame:
    """New-launch projects offering this BHK whose entry price fits the budget, best match first.
    Project data holds price ranges, so this matches on budget and BHK only."""
    if projects.empty:
        return projects.assign(fit=pd.Series(dtype=str))
    df = projects[(projects["bhk"] == bhk) & (projects["price_min_cr"] <= budget_cr * (1 + tolerance))].copy()
    if df.empty:
        return df.assign(fit=pd.Series(dtype=str))
    df["fit"] = np.select([budget_cr >= df["price_max_cr"], budget_cr >= df["price_min_cr"]],
                          ["Comfortably within budget", "Budget falls in the price range"], "Slightly above budget")
    df["rank"] = np.select([df["fit"] == "Budget falls in the price range", df["fit"] == "Comfortably within budget"], [0, 1], 2)
    if sector:
        df["rank"] = df["rank"] + np.where(df["sector"] == sector, 0.0, 0.5)
    df["closeness"] = (df["price_max_cr"] - budget_cr).abs()
    return df.sort_values(["rank", "closeness"]).head(top_n).drop(columns=["rank", "closeness"]).reset_index(drop=True)


MAX_PLAUSIBLE_DISCOUNT = 0.35  # a listing more than 35% below fair price is far more likely a data error than a bargain


def featured_listings(listings: pd.DataFrame, fair_price: pd.Series, n: int = 6) -> pd.DataFrame:
    """Showcase picks for the home page: the biggest plausible discounts to fair price (not absurd ones, which are usually data errors), taking one of each
    property type first."""
    if listings.empty:
        return listings.assign(fair_price_cr=pd.Series(dtype=float), discount=pd.Series(dtype=float))
    df = listings.copy()
    df["fair_price_cr"] = fair_price.reindex(df.index)
    df = df[df["link"].notna() & (df["fair_price_cr"] > 0)]
    df["discount"] = (df["fair_price_cr"] - df["price_cr"]) / df["fair_price_cr"]
    df = df[df["discount"] <= MAX_PLAUSIBLE_DISCOUNT]
    ranked = {t: g.sort_values("discount", ascending=False) for t, g in df.groupby("property_type")}
    picks, depth = [], 0
    while len(picks) < n and any(depth < len(g) for g in ranked.values()):
        for kind in ("flat", "house", "plot"):
            if kind in ranked and depth < len(ranked[kind]) and len(picks) < n:
                picks.append(ranked[kind].iloc[depth])
        depth += 1
    return pd.DataFrame(picks).reset_index(drop=True) if picks else df.iloc[0:0]
