import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import listing_fair_prices, load_listings, load_metrics, load_model, setup  # noqa: E402

from src.money import fmt_lac
from src.recommend import deal_label, featured_listings  # noqa: E402
from streamlit_app.art import hero_art, property_art  # noqa: E402
from streamlit_app.ui import hero_banner, listing_card, show_cards  # noqa: E402

setup("Home", "🏠")
df_all = load_listings()
areas = df_all["sector"].value_counts()
areas = areas[(areas >= 3) & (areas.index != "other")]
chosen = st.selectbox("🔎 Search a location", sorted(areas.index), index=None, key="home_search",
                      placeholder="Search an area, e.g. sector 56",
                      format_func=lambda a: f"{a.title()}  ·  {areas[a]} listings")
if chosen:
    here = df_all[df_all["sector"] == chosen]
    c1, c2, c3 = st.columns(3)
    c1.metric("Typical price", fmt_lac(here["price_cr"].median()))
    c2.metric("Typical price per sq ft", f"₹ {here['price_per_sqft'].median():,.0f}")
    c3.metric("Listings", f"{len(here):,}", ", ".join(f"{n} {t}" for t, n in here["property_type"].value_counts().items()))
    if st.button(f"🔮 Estimate a price in {chosen.title()}", key="search_go", type="primary"):
        st.session_state["sector"] = chosen
        st.switch_page("pages/1_Prediction.py")
hero_banner("PropIQ: know what a property is really worth",
            "Get a price estimate with a likely range and the reasons behind it, compare nearby areas, "
            "and find real listings that fit your budget.", hero_art())
st.page_link("pages/1_Prediction.py", label="🔮 Estimate a price", icon=None)

df, metrics, model = load_listings(), load_metrics(), load_model()
best = metrics["models"][metrics["best_model"]]
show_cards([
    ("Listings analysed", f"{len(df):,}", "flats, houses and plots"),
    ("Areas covered", f"{df['sector'].nunique():,}", f"{df['city'].nunique()} city" if df["city"].nunique() == 1 else f"{df['city'].nunique()} cities"),
    ("Typical price error", f"~{best['test_mdape']:.0%}" if "test_mdape" in best else f"± {fmt_lac(best['test_mae_cr'])}",
     "of the asking price on listings the model never saw"),
    ("Range reliability", f"{metrics['coverage_on_test']:.0%}", "of unseen listings fell inside the shown range"),
])

st.subheader("Featured listings")
st.caption("Listings priced furthest below what the model thinks they should cost. Always check the details yourself.")
fair = listing_fair_prices(model, df)
picks = featured_listings(df, fair, n=6)
if picks.empty:
    st.info("No featured listings yet.")
else:
    labels = {"flat": "Flat", "house": "Independent house", "plot": "Plot"}
    for start in range(0, len(picks), 3):
        for col, (i, r) in zip(st.columns(3), picks.iloc[start:start + 3].iterrows()):
            beds = "" if str(r["property_type"]) == "plot" else f"{int(r['bedrooms'])} BHK · "
            card = listing_card(property_art(r["property_type"], seed=i),
                                f"{labels.get(r['property_type'], 'Property')} in {str(r['sector']).title()}",
                                fmt_lac(r["price_cr"]), f"{beds}{r['area_sqft']:,.0f} sq ft · fair price {fmt_lac(r['fair_price_cr'])}",
                                deal_label(r["price_cr"], r["fair_price_cr"]), r["link"])
            col.markdown(card, unsafe_allow_html=True)

st.subheader("What you can do")
a, b, c = st.columns(3)
with a, st.container(border=True):
    st.markdown("#### 🔮 Price estimate")
    st.write("Pick an area, size and budget, then click Predict. See the price, the range, why, and nearby areas.")
    st.page_link("pages/1_Prediction.py", label="Estimate a price →")
with b, st.container(border=True):
    st.markdown("#### 💡 Find listings")
    st.write("Browse real listings that match your budget, with good-deal labels. New launches too.")
    st.page_link("pages/2_Recommendation.py", label="Find listings →")
with c, st.container(border=True):
    st.markdown("#### 📊 Market insights")
    st.write("See which areas cost the most, what each extra bedroom adds, and where the best value is.")
    st.page_link("pages/3_Analytics.py", label="Explore the market →")
st.caption("Prices are asking prices from property listings, not final sale prices. See **How accurate is this?** for details.")
