import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_listings, sector_options  # noqa: E402
from src.recommend import recommend  # noqa: E402

st.set_page_config(page_title="Recommendations", layout="wide")
st.title("💡 Browse listings that fit you")

df = load_listings()
st.sidebar.header("Your needs")
city = st.sidebar.selectbox("City", sorted(df["city"].unique()), format_func=str.title)
ptype = st.sidebar.selectbox("Property type", ["flat", "house"])
bhk = st.sidebar.selectbox("BHK", [1, 2, 3, 4, 5, 6], index=2)
budget = st.sidebar.number_input("Budget (₹ Cr)", 0.1, 100.0, 2.0, step=0.1)
use_sector = st.sidebar.checkbox("Prefer a sector")
sector = st.sidebar.selectbox("Sector", sector_options(df, city)) if use_sector else None
use_area = st.sidebar.checkbox("Target area")
area = st.sidebar.number_input("Area (sq ft)", 100, 20000, 1500, step=50) if use_area else None
top_n = st.sidebar.slider("How many", 3, 20, 8)

recs = recommend(df[(df["property_type"] == ptype) & (df["city"] == city)], budget, bhk, area, sector, top_n=top_n)
if recs.empty:
    st.warning("No listings found.")
else:
    if not recs["within_budget"].any():
        st.warning("Nothing fits this budget. Showing the cheapest listings instead.")
    st.dataframe(recs[["sector", "bedrooms", "bathrooms", "area_sqft", "price_cr", "age", "reason", "link"]].rename(
        columns={"sector": "Sector", "bedrooms": "BHK", "bathrooms": "Baths", "area_sqft": "Area (sqft)",
                 "price_cr": "Price (Cr)", "age": "Age", "reason": "Why", "link": "Listing"}),
        hide_index=True, use_container_width=True,
        column_config={"Listing": st.column_config.LinkColumn(display_text="open"),
                       "Area (sqft)": st.column_config.NumberColumn(format="%d")})
