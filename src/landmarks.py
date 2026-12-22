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
