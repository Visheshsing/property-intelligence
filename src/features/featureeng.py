"""Stage 3: keep only model features + target (no leakage columns)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.schema import FEATURES, TARGET, add_engineered  # noqa: E402
from src.paths import INTERIM_DIR, PROCESSED_DIR, make_logger  # noqa: E402

logger = make_logger("featureeng", "featureeng.log")


def select_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    return add_engineered(df)[FEATURES + [TARGET]].copy()


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("train", "calib", "test"):
        df = select_model_columns(pd.read_csv(INTERIM_DIR / f"{name}.csv"))
        df.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        logger.info("Wrote %s processed rows: %s", name, len(df))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Feature stage failed")
        sys.exit(1)
