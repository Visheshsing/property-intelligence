"""Stage 1: merge the listing CSVs named in params.yaml (data.sources) into one raw table."""
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.paths import EXTERNAL_DIR, RAW_DIR, ROOT, make_logger  # noqa: E402

logger = make_logger("ingestion", "ingestion.log")

# 'noOfFloor' (houses) is the building height; flats have 'floorNum' (e.g. "4th of 4 Floors").
RENAMES = {"noOfFloor": "floorNum"}


def load_raw(external_dir: Path, sources: list[dict]) -> pd.DataFrame:
    """sources: [{'file': 'x.csv', 'property_type': 'flat'}, ...]. Add a city's files here to extend coverage."""
    frames = []
    for src in sources:
        path = Path(external_dir) / src["file"]
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset file: {path}")
        df = pd.read_csv(path).rename(columns=RENAMES)
        df["property_type"] = src["property_type"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True, sort=False)


def main() -> None:
    sources = yaml.safe_load((ROOT / "params.yaml").read_text())["data"]["sources"]
    raw = load_raw(Path(os.environ.get("HOUSE_DATA_DIR", EXTERNAL_DIR)), sources)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / "listings_raw.csv"
    raw.to_csv(out, index=False)
    logger.info("Wrote %s rows to %s", len(raw), out)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Ingestion failed")
        sys.exit(1)
