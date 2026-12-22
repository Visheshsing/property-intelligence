"""Stage 2: parse the messy 99acres text fields into clean columns, then split train/test."""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config  # noqa: E402
from src.data.contract import validate_cleaned  # noqa: E402
from src.paths import CLEANED_DIR, EXTERNAL_DIR, INTERIM_DIR, RAW_DIR, make_logger  # noqa: E402

logger = make_logger("cleaning", "cleaning.log")

SQM_TO_SQFT = 10.7639
CR = 1e7  # rupees per crore

# Plausibility limits (applied once, before the split; fixed numbers, not data-derived).
LIMITS = {"price_cr": (0.05, 100), "area_sqft": (100, 20000), "bedrooms": (1, 10), "price_per_sqft": (1500, 150000)}

PLOT_LIMITS = {"price_cr": (0.05, 500), "area_sqft": (100, 200000), "price_per_sqft": (500, 400000)}

AGE_LABELS = ["0-1 yrs", "1-5 yrs", "5-10 yrs", "10+ yrs", "under construction", "unknown"]


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def parse_price_cr(value) -> float:
    """'45 Lac' -> 0.45, '5.25 Crore' -> 5.25, 'Price on Request'/NaN -> NaN."""
    if not isinstance(value, str):
        return np.nan
    m = re.match(r"\s*([\d.,]+)\s*(crore|cr|lac|lakh|l)\b", value, re.I)
    if not m:
        return np.nan
    number, unit = _num(m.group(1)), m.group(2).lower()
    return number if unit in ("crore", "cr") else number / 100


_AREA_LABELS = [("super", r"super\s*built\s*up\s*area"), ("built", r"built\s*up\s*area"),
                ("plot", r"plot\s*area"), ("carpet", r"carpet\s*area")]


def parse_area_sqft(value) -> tuple[float, str]:
    """Best available area in sq.ft. and which kind it is. Uses the '(x sq.m.)' figure so
    sq.ft. and sq.yards listings are converted consistently."""
    if not isinstance(value, str):
        return np.nan, "unknown"
    for kind, label in _AREA_LABELS:
        m = re.search(label + r"[^()]*?\(\s*([\d.,]+)\s*sq\.?\s*m", value, re.I)
        if m:
            return _num(m.group(1)) * SQM_TO_SQFT, kind
    return np.nan, "unknown"


def parse_plot_area_sqft(value) -> float:
    """'(209 sq.m.) Plot Area' -> 2249.7 sq.ft.; a range '(100-200 sq.m.)' uses its mean."""
    if not isinstance(value, str):
        return np.nan
    m = re.search(r"\(\s*([\d.,]+)(?:\s*-\s*([\d.,]+))?\s*sq\.?\s*m", value, re.I)
    if not m:
        return np.nan
    lo = _num(m.group(1))
    hi = _num(m.group(2)) if m.group(2) else lo
    return (lo + hi) / 2 * SQM_TO_SQFT


def parse_open_sides(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def parse_count(value) -> float:
    """'3 Bedrooms' -> 3, '3+ Balconies' -> 3, NaN -> NaN."""
    if not isinstance(value, str):
        return np.nan
    m = re.search(r"\d+", value)
    return float(m.group()) if m else np.nan


def parse_floor(value) -> tuple[float, float]:
    """'4th of 4 Floors' -> (4, 4); 'Ground of 1 Floors' -> (0, 1); '3 Floors' -> (nan, 3)."""
    if not isinstance(value, str):
        return np.nan, np.nan
    text = re.sub(r"\s+", " ", value.strip().lower())
    m = re.match(r"(ground|basement|lower ground|\d+)\w*\s+of\s+(\d+)", text)
    if m:
        word = m.group(1)
        floor = 0 if word == "ground" else -1 if word in ("basement", "lower ground") else int(word)
        return float(floor), float(m.group(2))
    m = re.match(r"(\d+)\s+floors?", text)
    return (np.nan, float(m.group(1))) if m else (np.nan, np.nan)


def parse_age(value) -> str:
    if not isinstance(value, str):
        return "unknown"
    v = value.strip().lower()
    table = [("0 to 1", "0-1 yrs"), ("1 to 5", "1-5 yrs"), ("5 to 10", "5-10 yrs"), ("10+", "10+ yrs")]
    for key, label in table:
        if v.startswith(key):
            return label
    if v in ("undefined", ""):
        return "unknown"
    return "under construction"  # 'Under Construction', 'Within 6 months', 'By 2024', 'Jun 2024'


def extract_city(address, default: str = "unknown") -> str:
    """City = the comma-part before the state: '..., Gurgaon, Haryana' -> 'gurgaon'."""
    if not isinstance(address, str):
        return default
    parts = [x.strip().lower() for x in address.split(",") if x.strip()]
    if len(parts) >= 3:
        return parts[-2]
    return parts[0] if len(parts) == 2 else default


def extract_sector(address) -> str:
    """Locality: 'T-8, Sector 68 Gurgaon, Gurgaon, Haryana' -> 'sector 68'."""
    if not isinstance(address, str):
        return "other"
    a = address.lower()
    m = re.search(r"sector[\s-]*(\d+\s?[a-z]?)\b", a)
    if m:
        return "sector " + m.group(1).replace(" ", "")
    m = re.search(r"dlf\s*(?:city\s*)?phase\s*-?\s*(\d)", a)
    if m:
        return f"dlf phase {m.group(1)}"
    city = extract_city(address, default="")
    for token in a.split(",")[:-2] or a.split(",")[:1]:  # drop the trailing city and state parts
        token = token.strip()
        if len(re.sub(r"[^a-z]", "", token)) >= 4 and token != city:
            return token
    return "other"


def _as_list(value) -> list:
    if not isinstance(value, str):
        return []
    try:
        out = ast.literal_eval(value)
        return out if isinstance(out, list) else []
    except (ValueError, SyntaxError):
        return []


def furnish_items(value) -> float:
    """Number of furnishing items present ('No AC' does not count). NaN if not listed."""
    if not isinstance(value, str):
        return np.nan
    return float(sum(not str(i).strip().lower().startswith("no ") for i in _as_list(value)))


def feature_count(value) -> float:
    return float(len(_as_list(value))) if isinstance(value, str) else np.nan


def _room_flag(series: pd.Series, word: str) -> pd.Series:
    return series.fillna("").str.contains(word, case=False).astype(int)


RAW_OPTIONAL = ["bedRoom", "bathroom", "balcony", "floorNum", "agePossession", "facing", "furnishDetails", "features",
                "additionalRoom", "noOfOpenSides", "society"]

OUTPUT_COLUMNS = ["property_id", "property_type", "city", "society", "sector", "price_cr", "area_sqft", "area_kind",
                  "price_per_sqft", "open_sides", "bedrooms", "bathrooms", "balconies", "floor", "total_floors", "age",
                  "facing", "furnish_items", "feature_count", "has_servant_room", "has_study_room",
                  "has_pooja_room", "has_store_room", "link"]


def clean(raw: pd.DataFrame, default_city: str = "unknown") -> pd.DataFrame:
    df = raw.copy()
    for col in RAW_OPTIONAL:  # plots and partial files lack many flat/house columns
        if col not in df:
            df[col] = np.nan
    df = df[df["price"].astype(str) != "price"]  # header row repeated inside the CSV
    df = df[df["link"].astype(str) != "link"]

    out = pd.DataFrame(index=df.index)
    out["property_id"] = df["property_id"]
    out["property_type"] = df["property_type"]
    out["society"] = df["society"].astype(str).str.replace(r"\d(\.\d)?\s*★", "", regex=True).str.strip().str.lower()
    out["city"] = df["address"].apply(extract_city, default=default_city.lower())
    out["sector"] = df["address"].apply(extract_sector)
    out["price_cr"] = df["price"].apply(parse_price_cr)
    area = df["areaWithType"].apply(parse_area_sqft)
    is_plot = out["property_type"] == "plot"
    out["area_sqft"] = np.where(is_plot, df["areaWithType"].apply(parse_plot_area_sqft), area.str[0])
    out["area_kind"] = np.where(is_plot, "plot", area.str[1])
    out["open_sides"] = df["noOfOpenSides"].apply(parse_open_sides) if "noOfOpenSides" in df else np.nan
    out["price_per_sqft"] = out["price_cr"] * CR / out["area_sqft"]
    out["bedrooms"] = df["bedRoom"].apply(parse_count) if "bedRoom" in df else np.nan
    out["bathrooms"] = df["bathroom"].apply(parse_count) if "bathroom" in df else np.nan
    out["balconies"] = df["balcony"].apply(parse_count) if "balcony" in df else np.nan
    floors = df["floorNum"].apply(parse_floor) if "floorNum" in df else pd.Series([(np.nan, np.nan)] * len(df), index=df.index)
    out["floor"] = floors.str[0]
    out["total_floors"] = floors.str[1]
    out["age"] = df["agePossession"].apply(parse_age) if "agePossession" in df else "unknown"
    facing = df["facing"] if "facing" in df else pd.Series(np.nan, index=df.index)
    out["facing"] = facing.where(facing.isin(
        ["North", "South", "East", "West", "North-East", "North-West", "South-East", "South-West"]), "unknown").str.lower()
    out["furnish_items"] = df["furnishDetails"].apply(furnish_items) if "furnishDetails" in df else np.nan
    out["feature_count"] = df["features"].apply(feature_count)
    rooms = df["additionalRoom"] if "additionalRoom" in df else pd.Series("", index=df.index)
    out["has_servant_room"] = _room_flag(rooms, "servant")
    out["has_study_room"] = _room_flag(rooms, "study")
    out["has_pooja_room"] = _room_flag(rooms, "pooja")
    out["has_store_room"] = _room_flag(rooms, "store")
    out["link"] = df["link"]

    is_plot = out["property_type"] == "plot"
    out = out.dropna(subset=["price_cr", "area_sqft"])
    out = out[out["bedrooms"].notna() | (out["property_type"] == "plot")]  # plots have no bedrooms
    is_plot = out["property_type"] == "plot"
    keep = pd.Series(True, index=out.index)
    for col, (lo, hi) in LIMITS.items():
        if col == "bedrooms":
            keep &= out[col].between(lo, hi) | is_plot
        else:
            plot_lo, plot_hi = PLOT_LIMITS[col]
            keep &= np.where(is_plot, out[col].between(plot_lo, plot_hi), out[col].between(lo, hi))
    out = out[keep]
    out = out.drop_duplicates(subset="property_id", keep="first") if out["property_id"].notna().all() else \
        pd.concat([out[out["property_id"].notna()].drop_duplicates("property_id"), out[out["property_id"].isna()]])
    out = out.drop_duplicates(subset="link")
    return drop_near_duplicates(out[OUTPUT_COLUMNS]).reset_index(drop=True)


def drop_near_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Same society, sector, BHK, area (to 10 sq.ft.) and price (to ₹1 lakh): the same flat listed twice.
    Removed before splitting so a listing cannot sit in both train and test and inflate the score."""
    key = pd.DataFrame({"society": df["society"].fillna(""), "sector": df["sector"], "bedrooms": df["bedrooms"],
                        "area": (df["area_sqft"] / 10).round(), "price": df["price_cr"].round(2)})
    return df[~key.duplicated(keep="first")]


def split_three_way(df: pd.DataFrame, test_size: float, calib_size: float, seed: int = 42):
    """(train, calibration, test). Test is touched once; calibration sizes the price range; train fits and tunes."""
    rest, test = train_test_split(df, test_size=test_size, random_state=seed)
    train, calib = train_test_split(rest, test_size=calib_size / (1 - test_size), random_state=seed)
    return train, calib, test


def main() -> None:
    cfg = load_config()
    raw = pd.read_csv(RAW_DIR / "listings_raw.csv")
    cleaned = validate_cleaned(clean(raw, cfg.data.default_city))
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEANED_DIR / "listings_cleaned.csv", index=False)
    parts = split_three_way(cleaned, cfg.split.test_size, cfg.split.calib_size, cfg.split.seed)
    for name, part in zip(("train", "calib", "test"), parts):
        part.to_csv(INTERIM_DIR / f"{name}.csv", index=False)
    from src.data.projects import load_projects  # local import: projects.py builds on this module

    if cfg.data.projects_file and (EXTERNAL_DIR / cfg.data.projects_file).exists():
        projects = load_projects(EXTERNAL_DIR / cfg.data.projects_file)
        projects.to_csv(CLEANED_DIR / "projects_cleaned.csv", index=False)
        logger.info("Wrote %s project/BHK price ranges", len(projects))
    logger.info("Cleaned %s -> %s rows (train %s / calib %s / test %s)", len(raw), len(cleaned), *map(len, parts))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Cleaning failed")
        sys.exit(1)
