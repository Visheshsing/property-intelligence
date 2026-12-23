"""Nearby landmarks (metro, railway, airport, malls, hospitals, schools...) taken from each listing's own
'nearbyLocations' field. Per area we keep the places mentioned most often, grouped by kind. No distances: the
listing data only names the places."""
import ast
import re
from collections import Counter

import pandas as pd

# order = order shown to the user
CATEGORIES = {
    "Metro": r"metro",
    "Railway": r"railway|rail station|\bhalt\b",
    "Airport": r"airport",
    "Mall": r"\bmall\b",
    "Hospital": r"hospital",
    "School": r"school",
    "College": r"college|university",
    "Leisure": r"golf|stadium|water ?park|sports complex",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in CATEGORIES.items()}


_ROAD = re.compile(r"\b(road|rd|ext|extension|marg|chowk)\b", re.IGNORECASE)  # "Golf Course Ext Rd" is a road, not a golf course
_VAGUE = {"sector metro station", "metro station", "railway station"}


def categorize(name: str) -> str | None:
    """The first matching kind for a place name, or None for banks, clinics, cafes, roads and anything else."""
    if name.lower() in _VAGUE or (_ROAD.search(name) and not _COMPILED["Metro"].search(name)):
        return None
    for kind, pattern in _COMPILED.items():
        if pattern.search(name):
            return kind
    return None


def parse_places(text) -> list[str]:
    if not isinstance(text, str):
        return []
    try:
        items = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, list):
        return []
    cleaned = (" ".join(str(i).split()).strip(" ,") for i in items)
    return list(dict.fromkeys(c.title() if c.islower() else c for c in cleaned if len(c) > 2))  # de-duplicate, keep order


def listing_landmarks(raw: pd.DataFrame, per_kind: int = 2) -> dict[str, dict[str, list[str]]]:
    """{property_id: {kind: [places]}}: the landmarks each listing names as nearby, in the order the seller listed them."""
    out: dict = {}
    for pid, text in zip(raw["property_id"], raw["nearbyLocations"]):
        found: dict = {}
        for place in parse_places(text):
            kind = categorize(place)
            if kind and len(found.setdefault(kind, [])) < per_kind:
                found[kind].append(place)
        found = {k: v for k, v in found.items() if v}
        if found:
            out[pid] = dict(sorted(found.items(), key=lambda kv: list(CATEGORIES).index(kv[0])))
    return out


def area_profile(raw: pd.DataFrame, cleaned: pd.DataFrame, shrink: float = 5.0) -> dict:
    """What listings in each area say is nearby, as numbers a model can use: the share of an area's listings naming a metro,
    railway, airport, mall, hospital, school, college or leisure place, plus the average number of places named.
    Areas with few listings are pulled toward the all-area average (`shrink` = how many listings' worth of pull).
    Built from listing text only, never prices. Returns {"global": {...}, "sectors": {sector: {...}}}."""
    sector_of = cleaned.drop_duplicates("property_id").set_index("property_id")["sector"]
    rows = []
    for pid, text in zip(raw["property_id"], raw["nearbyLocations"]):
        sector = sector_of.get(pid)
        if sector is None:
            continue
        places = parse_places(text)
        kinds = {categorize(p) for p in places}
        rows.append({"sector": sector, **{f"area_{k.lower()}": float(k in kinds) for k in CATEGORIES}, "area_total": float(len(places))})
    df = pd.DataFrame(rows)
    glob = df.drop(columns="sector").mean()
    sums, counts = df.groupby("sector").sum(), df.groupby("sector").size()
    smoothed = sums.add(glob * shrink, axis=1).div(counts + shrink, axis=0)
    return {"global": {k: float(v) for k, v in glob.items()},
            "sectors": {s: {k: float(v) for k, v in row.items()} for s, row in smoothed.iterrows()}}


def build_landmarks(raw: pd.DataFrame, cleaned: pd.DataFrame, per_kind: int = 3) -> dict[str, dict[str, list[str]]]:
    """{sector: {kind: [most-mentioned places]}} for every sector with at least one landmark."""
    sector_of = cleaned.drop_duplicates("property_id").set_index("property_id")["sector"]
    counts: dict[str, dict[str, Counter]] = {}
    for pid, text in zip(raw["property_id"], raw["nearbyLocations"]):
        sector = sector_of.get(pid)
        if sector is None:
            continue
        for place in parse_places(text):
            kind = categorize(place)
            if kind:
                counts.setdefault(sector, {}).setdefault(kind, Counter())[place] += 1
    return {s: {k: [p for p, _ in c.most_common(per_kind)] for k, c in sorted(kinds.items(), key=lambda kc: list(CATEGORIES).index(kc[0]))}
            for s, kinds in counts.items()}


_DISTANCE = re.compile(r"(\d+(?:\.\d+)?)\s*(km|kms|kilomet\w*|m|mtrs?|meters?|metres?|mins?|minutes?)\b", re.IGNORECASE)


def parse_distance(text) -> tuple[float, str] | None:
    """'2.5 KM' -> (2.5, '2.5 km'); '800 Meter' -> (0.8, '800 m'); '10 mins' -> (5.0, '10 min') (minutes ~ 0.5 km each,
    only used to order places); words like 'close proximity' -> None. Returns (km for sorting, text to show)."""
    m = _DISTANCE.search(str(text))
    if not m:
        return None
    value, unit = float(m.group(1)), m.group(2).lower()
    shown = f"{value:g}"
    if unit.startswith("k"):
        return value, f"{shown} km"
    if unit.startswith("min"):
        return value * 0.5, f"{shown} min"
    return value / 1000, f"{shown} m"


def project_distances(projects_raw: pd.DataFrame) -> dict[str, dict[str, dict[str, str]]]:
    """{project: {kind: {'place', 'distance'}}} with the nearest place of each kind, from the projects' own distance lists."""
    out: dict = {}
    for name, text in zip(projects_raw["PropertyName"], projects_raw["LocationAdvantages"]):
        try:
            places = ast.literal_eval(text)
        except (ValueError, SyntaxError, TypeError):
            continue
        if not isinstance(places, dict):
            continue
        best: dict = {}
        for place, dist in places.items():
            kind, parsed = categorize(str(place)), parse_distance(dist)
            if kind and parsed and (kind not in best or parsed[0] < best[kind][0]):
                best[kind] = (parsed[0], str(place), parsed[1])
        if best:
            out[name] = {k: {"place": p, "distance": d} for k, (_, p, d) in sorted(best.items(), key=lambda kv: list(CATEGORIES).index(kv[0]))}
    return out
