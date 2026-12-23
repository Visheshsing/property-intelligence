"""Pipeline stage: write reports/landmarks.json (nearby places per area)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config
from src.landmarks import area_profile, build_landmarks, listing_landmarks, project_distances
from src.paths import CLEANED_DIR, EXTERNAL_DIR, RAW_DIR, REPORTS_DIR


def main() -> None:
    raw = pd.read_csv(RAW_DIR / "listings_raw.csv", usecols=["property_id", "nearbyLocations"])
    cleaned = pd.read_csv(CLEANED_DIR / "listings_cleaned.csv", usecols=["property_id", "sector"])
    REPORTS_DIR.mkdir(exist_ok=True)
    out = build_landmarks(raw, cleaned)
    (REPORTS_DIR / "landmarks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (REPORTS_DIR / "area_profile.json").write_text(json.dumps(area_profile(raw, cleaned)), encoding="utf-8")
    (REPORTS_DIR / "listing_landmarks.json").write_text(json.dumps(listing_landmarks(raw)), encoding="utf-8")
    file = load_config().data.projects_file
    projects = pd.read_csv(EXTERNAL_DIR / file, usecols=["PropertyName", "LocationAdvantages"]) if file else pd.DataFrame(columns=["PropertyName", "LocationAdvantages"])
    (REPORTS_DIR / "project_distances.json").write_text(json.dumps(project_distances(projects), indent=1), encoding="utf-8")
    print(f"landmarks for {len(out)} areas")


if __name__ == "__main__":
    main()
