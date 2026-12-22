import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_listings, load_metrics  # noqa: E402

st.set_page_config(page_title="Property Intelligence", layout="wide")
st.title("🏠 Property Intelligence")
st.markdown("Estimate what a property should cost, then see real listings that fit your budget.")

df, metrics = load_listings(), load_metrics()
best = metrics["models"][metrics["best_model"]]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Listings analysed", f"{len(df):,}")
c2.metric("Cities / localities", f"{df['city'].nunique()} / {df['sector'].nunique():,}")
c3.metric("Typical price error", f"± ₹{best['test_mae_cr']:.2f} Cr", help="Mean absolute error on listings the model never saw.")
c4.metric("Model fit (R²)", f"{best['test_r2']:.2f}")
st.caption(f"Best model: **{metrics['best_model']}**. A naive 'median ₹/sqft of the sector' guess is off by "
           f"₹{metrics['baseline_sector_median_mae_cr']:.2f} Cr on the same listings.")

a, b, c = st.columns(3)
a.info("🔮 **Prediction**\n\nEnter sector, BHK, area and budget to get an estimated price and options.")
b.success("💡 **Recommendation**\n\nBrowse real listings that fit your budget and size.")
c.warning("📊 **Analytics**\n\nPrice per sq ft by sector, by BHK and age, and best-value areas.")
st.caption("Data: 99acres listings (flats and independent houses) for: " + ", ".join(c.title() for c in sorted(df["city"].unique())) + ".")
