"""Stage: write reports/data_quality.json for the cleaned listings."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.paths import CLEANED_DIR, REPORTS_DIR, make_logger  # noqa: E402
from src.quality.report import build_report  # noqa: E402

logger = make_logger("quality", "quality.log")


def main() -> None:
    df = pd.read_csv(CLEANED_DIR / "listings_cleaned.csv")
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "data_quality.json").write_text(json.dumps(build_report(df), indent=2), encoding="utf-8")
    logger.info("Wrote data quality report for %s rows", len(df))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Quality stage failed")
        sys.exit(1)
