"""Pure helpers behind the Analytics page: filtering, summaries and ranked tables."""
import numpy as np
import pandas as pd

from src.money import fmt_lac

BUDGET_BANDS = {"Under 100 Lac": (0, 1), "100-200 Lac": (1, 2), "200-300 Lac": (2, 3), "300-500 Lac": (3, 5), "500 Lac+": (5, np.inf)}  # bounds in Cr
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


def value_sectors(df: pd.DataFrame, top: int = 5, min_listings: int = 10) -> pd.DataFrame:
    """The cheapest areas per sq ft that still have enough listings to trust the number."""
    return sector_table(df, sort="Cheapest", top=top, min_listings=min_listings)


def _pct(a: float, b: float) -> int:
    return int(round((a / b - 1) * 100))


def sector_takeaway(table: pd.DataFrame, df: pd.DataFrame) -> str:
    if table.empty or df.empty:
        return ""
    top = table.iloc[0]
    typical = df["price_per_sqft"].median()
    gap = _pct(top["median_price_per_sqft"], typical)
    word = "more" if gap >= 0 else "less"
    return f"{top['sector']} costs about {abs(gap)}% {word} per sq ft than the typical area (₹{typical:,.0f})."


def bhk_takeaway(df: pd.DataFrame) -> str:
    med = df[(df["bedrooms"] >= 1) & (df["bedrooms"] <= 6)].groupby("bedrooms")["price_cr"].median().sort_index()
    if len(med) < 2:
        return ""
    step = med.diff().dropna().mean()
    return f"On average each extra BHK adds about {fmt_lac(step)} to the typical price ({int(med.index[0])} BHK ≈ {fmt_lac(med.iloc[0])}, {int(med.index[-1])} BHK ≈ {fmt_lac(med.iloc[-1])})."


def age_takeaway(df: pd.DataFrame) -> str:
    med = df.groupby("age")["price_per_sqft"].median()
    if "0-1 yrs" not in med or "10+ yrs" not in med:
        return ""
    gap = _pct(med["0-1 yrs"], med["10+ yrs"])
    word = "more" if gap >= 0 else "less"
    return f"Properties under 1 year old cost about {abs(gap)}% {word} per sq ft than ones over 10 years old."


def type_takeaway(df: pd.DataFrame) -> str:
    med = df.groupby("property_type")["price_per_sqft"].median()
    if "flat" not in med or "house" not in med:
        return ""
    gap = _pct(med["house"], med["flat"])
    word = "more" if gap >= 0 else "less"
    return f"Independent houses cost about {abs(gap)}% {word} per sq ft than flats (flats ₹{med['flat']:,.0f}, houses ₹{med['house']:,.0f})."
