"""New-launch projects: a price and size range per BHK. Used for the 'New launches' list, never for model training."""
import ast
import re

import numpy as np
import pandas as pd

from src.data.datacleaning import SQM_TO_SQFT, extract_sector

_UNIT_CR = {"cr": 1.0, "crore": 1.0, "l": 0.01, "lac": 0.01, "lakh": 0.01}


def parse_price_range_cr(text) -> tuple[float, float]:
    """'₹ 2 - 2.4 Cr' -> (2.0, 2.4); '₹ 85 L - 1.2 Cr' -> (0.85, 1.2); '₹ 90 L' -> (0.9, 0.9); junk -> (nan, nan)."""
    nan = (np.nan, np.nan)
    if not isinstance(text, str):
        return nan
    found = re.findall(r"([\d.,]+)\s*(cr|crore|lac|lakh|l)?\b", text.replace("₹", " "), re.IGNORECASE)
    found = [(n.replace(",", ""), (u or "").lower()) for n, u in found if re.search(r"\d", n)]
    if not found:
        return nan
    last_unit = found[-1][1]
    if last_unit not in _UNIT_CR:
        return nan
    values = [float(n) * _UNIT_CR[u or last_unit] for n, u in found[:2]]
    return (min(values), max(values)) if len(values) == 2 else (values[0], values[0])


def _parse_area_range(text) -> tuple[float, float]:
    nan = (np.nan, np.nan)
    if not isinstance(text, str):
        return nan
    nums = [float(x.replace(",", "")) for x in re.findall(r"[\d,]*\.?\d+", text)]
    if not nums:
        return nan
    factor = SQM_TO_SQFT if re.search(r"sq\.?\s*m", text, re.IGNORECASE) and not re.search(r"sq\.?\s*(ft|yd)", text, re.IGNORECASE) else 1.0
    if re.search(r"sq\.?\s*yd", text, re.IGNORECASE):
        factor = 9.0
    nums = [n * factor for n in nums[:2]]
    return (min(nums), max(nums))


def load_projects(path) -> pd.DataFrame:
    """One row per project and BHK. Entries without a BHK, without a parseable price, or with broken details are skipped."""
    raw = pd.read_csv(path)
    rows = []
    for _, r in raw.iterrows():
        try:
            details = ast.literal_eval(r["PriceDetails"])
        except (ValueError, SyntaxError, TypeError):
            continue
        if not isinstance(details, dict):
            continue
        for key, info in details.items():
            m = re.match(r"\s*(\d+)\s*BHK", str(key), re.IGNORECASE)
            if not m or not isinstance(info, dict):
                continue
            lo, hi = parse_price_range_cr(info.get("price-range"))
            if np.isnan(lo):
                continue
            a_lo, a_hi = _parse_area_range(info.get("area"))
            rows.append({"project": r["PropertyName"], "sector": extract_sector(r["PropertySubName"]), "bhk": int(m.group(1)),
                         "area_min_sqft": a_lo, "area_max_sqft": a_hi, "price_min_cr": lo, "price_max_cr": hi,
                         "link": r["Link"]})
    cols = ["project", "sector", "bhk", "area_min_sqft", "area_max_sqft", "price_min_cr", "price_max_cr", "link"]
    return pd.DataFrame(rows, columns=cols)
