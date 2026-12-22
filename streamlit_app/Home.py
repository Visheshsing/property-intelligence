import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_listings, load_metrics, setup  # noqa: E402
from streamlit_app.ui import hero, show_cards  # noqa: E402

setup("Home", "🏠")
hero("Property Intelligence", "Find out what a property should cost, why, and which real listings fit your budget.")

df, metrics = load_listings(), load_metrics()
best = metrics["models"][metrics["best_model"]]
show_cards([
    ("Listings analysed", f"{len(df):,}", "flats, houses and plots"),
    ("Areas covered", f"{df['sector'].nunique():,}", f"{df['city'].nunique()} city" if df["city"].nunique() == 1 else f"{df['city'].nunique()} cities"),
    ("Typical price error", f"± ₹{best['test_mae_cr']:.2f} Cr", f"a simple area-average guess is off by ₹{metrics['baseline_mae_cr']:.2f} Cr"),
    ("Range reliability", f"{metrics['coverage_on_test']:.0%}", "of unseen listings fell inside the shown range"),
])
st.write("")

a, b, c = st.columns(3)
with a:
    with st.container(border=True):
        st.subheader("🔮 Price estimate")
        st.write("Pick an area, size and budget. Get a price, a likely range, and the reasons behind it, plus listings that fit.")
        st.page_link("pages/1_Prediction.py", label="Estimate a price →")
with b:
    with st.container(border=True):
        st.subheader("💡 Find listings")
        st.write("Browse real listings that match your budget and needs, with a label showing which are good deals. See new launches too.")
        st.page_link("pages/2_Recommendation.py", label="Find listings →")
with c:
    with st.container(border=True):
        st.subheader("📊 Market insights")
        st.write("See which areas cost the most, what each extra bedroom adds, and where the best value is.")
        st.page_link("pages/3_Analytics.py", label="Explore the market →")
st.caption("Prices are asking prices from property listings, not final sale prices. See **How accurate is this?** for details.")
