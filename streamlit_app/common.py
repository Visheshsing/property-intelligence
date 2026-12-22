"""Cached loaders shared by all pages. Missing files show a plain instruction instead of a traceback.

PROPERTY_ROOT (optional) points at a folder laid out like the repo; the tests use it to supply tiny artifacts."""
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.predict import fair_prices
from streamlit_app.ui import friendly_error, inject_css

HINT = "Run the pipeline first: `make pipeline` (or `dvc repro`), then reload this page."


def root() -> Path:
    return Path(os.environ.get("PROPERTY_ROOT", REPO))


def _require(path: Path) -> Path:
    if not path.exists():
        friendly_error(f"We couldn't find `{path.name}`. {HINT}")
        st.stop()
    return path


def setup(title: str, icon: str) -> None:
    """Page title and styles. Under the top navigation (app.py) the entry script already did both."""
    if not st.session_state.get("_in_nav"):
        st.set_page_config(page_title=f"{title} · Property Intelligence", page_icon=icon, layout="wide")
        inject_css()


@st.cache_data
def load_listings() -> pd.DataFrame:
    return pd.read_csv(_require(root() / "data" / "cleaned" / "listings_cleaned.csv"))


@st.cache_data
def load_projects() -> pd.DataFrame:
    path = root() / "data" / "cleaned" / "projects_cleaned.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_resource
def load_model():
    return joblib.load(_require(root() / "models" / "best_model.joblib"))


@st.cache_data
def load_metrics() -> dict:
    return json.loads(_require(root() / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def load_json(name: str) -> dict:
    path = root() / "reports" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def listing_fair_prices(_model, listings: pd.DataFrame) -> pd.Series:
    return fair_prices(_model, listings)


def sector_options(df: pd.DataFrame, city: str | None = None, property_type: str | None = None,
                   min_listings: int = 3) -> list[str]:
    df = df[df["city"] == city] if city else df
    df = df[df["property_type"] == property_type] if property_type else df
    counts = df["sector"].value_counts()
    return sorted(s for s in counts[counts >= min_listings].index if s != "other")
