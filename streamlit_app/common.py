"""Cached loaders shared by all pages. Missing files show an instruction instead of a traceback."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLEANED = ROOT / "data" / "cleaned" / "listings_cleaned.csv"
MODEL = ROOT / "models" / "best_model.joblib"
METRICS = ROOT / "metrics.json"
HINT = "Run the pipeline first: `python src/data/dataingetion.py`, then `datacleaning.py`, `featureeng.py`, `models/train.py`, `models/evaluation.py` (or `dvc repro`)."


def _require(path: Path):
    if not path.exists():
        st.error(f"Missing `{path.relative_to(ROOT)}`. {HINT}")
        st.stop()


@st.cache_data
def load_listings() -> pd.DataFrame:
    _require(CLEANED)
    return pd.read_csv(CLEANED)


@st.cache_resource
def load_model():
    _require(MODEL)
    return joblib.load(MODEL)


@st.cache_data
def load_metrics() -> dict:
    _require(METRICS)
    return json.loads(METRICS.read_text())


def sector_options(df: pd.DataFrame, city: str | None = None, min_listings: int = 5) -> list[str]:
    df = df[df["city"] == city] if city else df
    counts = df["sector"].value_counts()
    return sorted(s for s in counts[counts >= min_listings].index if s != "other")
