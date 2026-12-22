"""Pure helpers behind the Analytics page: filtering, summaries and ranked tables."""
import numpy as np
import pandas as pd

BUDGET_BANDS = {"Under 1 Cr": (0, 1), "1-2 Cr": (1, 2), "2-3 Cr": (2, 3), "3-5 Cr": (3, 5), "5 Cr+": (5, np.inf)}
BHK_OPTIONS = ["1", "2", "3", "4", "5", "6+"]


def filter_listings(df: pd.DataFrame, cities=None, property_type: str = "All", bhks=None, bands=None,
                    sectors=None) -> pd.DataFrame:
    """Empty/None selection means 'no restriction' for that filter. May return an empty frame."""
    out = df
    if cities:
        out = out[out["city"].isin(cities)]
    if property_type and property_type != "All":
        out = out[out["property_type"] == property_type.lower()]
    if bhks:
        wanted = [int(b.rstrip("+")) for b in bhks]
        big = "6+" in bhks
        out = out[out["bedrooms"].isin(wanted) | ((out["bedrooms"] >= 6) if big else False)]
    if bands:
        mask = pd.Series(False, index=out.index)
        for b in bands:
            lo, hi = BUDGET_BANDS[b]
            mask |= (out["price_cr"] >= lo) & (out["price_cr"] < hi)
        out = out[mask]
    if sectors:
        out = out[out["sector"].isin(sectors)]
    return out


def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"listings": 0, "median_price_cr": None, "median_price_per_sqft": None, "median_area_sqft": None}
    return {"listings": len(df), "median_price_cr": float(df["price_cr"].median()),
            "median_price_per_sqft": float(df["price_per_sqft"].median()), "median_area_sqft": float(df["area_sqft"].median())}


def sector_table(df: pd.DataFrame, sort: str = "Most expensive", top: int = 20, min_listings: int = 5) -> pd.DataFrame:
    """Per-sector median price/sqft, median price and listing count (sectors with few listings are skipped)."""
    g = df.groupby("sector").agg(median_price_per_sqft=("price_per_sqft", "median"), median_price_cr=("price_cr", "median"),
                                 listings=("price_cr", "size"))
    g = g[g["listings"] >= min_listings]
    if sort == "Cheapest":
        g = g.sort_values("median_price_per_sqft")
    elif sort == "Most listings":
        g = g.sort_values("listings", ascending=False)
    else:
        g = g.sort_values("median_price_per_sqft", ascending=False)
    return g.head(top).reset_index()
