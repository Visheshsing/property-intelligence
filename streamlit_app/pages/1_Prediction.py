import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import listing_fair_prices, load_listings, load_metrics, load_model, sector_options, setup

from src.money import cr_to_lac, fmt_lac, lac_to_cr
from src.nearby import nearby_estimates
from src.predict import AGES, FACINGS, FURNISH_LEVELS, budget_message, estimate
from src.recommend import recommend
from streamlit_app.ui import BAD, GOOD, deal_badge, empty_state, friendly_error, hero, takeaway

setup("Price estimate", "🔮")
hero("Price estimate", "Tell us about the property, then click Predict price.")

listings, model, metrics = load_listings(), load_model(), load_metrics()
fair = listing_fair_prices(model, listings)

with st.container(border=True):
    st.markdown("**1. What are you looking for?**")
    f1, f2, f3, f4, f5 = st.columns([1, 1, 1.3, 1, 1])
    city = f1.selectbox("City", sorted(listings["city"].unique()), format_func=str.title, key="city")
    ptype = f2.selectbox("Property type", ["flat", "house", "plot"], format_func=str.title, key="ptype")
    sectors = sector_options(listings, city, ptype)
    if not sectors:
        empty_state("We don't have enough listings of this type in this city yet.", "Try another property type.")
        st.stop()
    if st.session_state.get("sector") not in sectors:  # a search on the home page may have set it for another type
        st.session_state.pop("sector", None)
    busiest = listings[(listings["city"] == city) & (listings["property_type"] == ptype)]["sector"].value_counts()
    busiest = next((x for x in busiest.index if x in sectors), sectors[0])  # default to the area with the most listings
    sector = f3.selectbox("Area / sector", sectors, index=sectors.index(busiest), key="sector")
    area = f4.number_input("Area (sq ft)", 100, 200000, 1500 if ptype != "plot" else 2000, step=50, key="area")
    budget_lac = f5.number_input("Your budget (₹ Lac)", 10, 50000, 200, step=10, key="budget")
    budget = lac_to_cr(budget_lac)
    bhk = None
    if ptype != "plot":
        bhk = st.select_slider("Bedrooms (BHK)", options=[1, 2, 3, 4, 5, 6], value=3, key="bhk")
    with st.expander("More options (optional)"):
        e1, e2, e3, e4 = st.columns(4)
        extras = {}
        if ptype == "plot":
            extras["open_sides"] = e1.selectbox("Open sides", [1, 2, 3, 4])
        else:
            extras["floor"] = e1.number_input("Floor", 0, 60, 5) if ptype == "flat" else None
            extras["total_floors"] = e2.number_input("Total floors in building", 1, 60, 10 if ptype == "flat" else 3)
            extras["furnishing"] = e3.selectbox("Furnishing", list(FURNISH_LEVELS))
            extras["age"] = e4.selectbox("Age of property", AGES, index=1)
            extras["facing"] = e1.selectbox("Facing", FACINGS, format_func=str.title)
            extras["bathrooms"] = e2.number_input("Bathrooms", 1, 10, int(bhk))
            extras["balconies"] = e3.number_input("Balconies", 0, 5, 1)
            extras["servant_room"] = e4.checkbox("Servant room")

current = {"city": city, "sector": sector, "property_type": ptype, "area_sqft": float(area), "bhk": bhk, **extras}
if st.button("🔮 Predict price", key="predict", type="primary"):
    st.session_state["snapshot"] = {"inputs": current, "budget": budget}

snapshot = st.session_state.get("snapshot")
if snapshot is None:
    empty_state("Choose your filters above, then click **Predict price** to see the estimate, nearby areas and listings.")
    st.stop()
if snapshot["inputs"] != current or snapshot["budget"] != budget:
    st.info("Your filters changed. Click **Predict price** to update the results below.")
inputs, budget = snapshot["inputs"], snapshot["budget"]
city, sector, ptype, area, bhk = inputs["city"], inputs["sector"], inputs["property_type"], inputs["area_sqft"], inputs["bhk"]

try:
    est = estimate(model, metrics, **inputs)
except ValueError as exc:
    friendly_error(f"Please check your inputs: {exc}")
    st.stop()

st.markdown("**2. Your estimate**")
left, right = st.columns([1, 1.2])
with left:
    with st.container(border=True):
        st.markdown(f'<div class="price">{fmt_lac(est.price_cr)}</div>', unsafe_allow_html=True)
        st.markdown(f"Likely range: **₹ {cr_to_lac(est.low_cr):,.0f} – {cr_to_lac(est.high_cr):,.0f} Lac**")
        st.caption(f"About {metrics['conformal']['coverage']:.0%} of similar listings the model had not seen fell inside a range like this.")
        st.info(budget_message(budget, est.price_cr))
        for warning in est.warnings:
            st.warning(warning)
        n_area = int((listings["sector"] == sector).sum())
        if n_area < 10:
            st.warning(f"We only have {n_area} listings in this area, so treat the estimate as a rough guide.")
with right:
    st.markdown("**What drives this estimate**")
    if est.drivers:
        rows = est.drivers[::-1]
        fig = go.Figure(go.Bar(
            x=[cr_to_lac(d["effect_cr"]) for d in rows], y=[d["label"] for d in rows], orientation="h",
            marker_color=[GOOD if d["direction"] == "up" else BAD for d in rows],
            text=[f"{'+' if d['effect_cr'] > 0 else '−'}₹{cr_to_lac(abs(d['effect_cr'])):,.0f} Lac" for d in rows], textposition="outside",
            hovertemplate="%{y}: %{text}<extra></extra>"))
        fig.update_layout(height=260, margin=dict(l=0, r=40, t=5, b=0), xaxis_title="Effect on the price (₹ Lac)", yaxis_title="",
                          plot_bgcolor="white")
        fig.add_vline(x=0, line_color="#9CA3AF")
        st.plotly_chart(fig, width="stretch")
        top = est.drivers[0]
        takeaway(f"{top['label']} is the biggest factor here: it {'adds about' if top['direction'] == 'up' else 'takes off about'} "
                 f"{fmt_lac(abs(top['effect_cr']))} compared with a typical property.")

st.markdown("**3. Nearby areas** (same property, same size)")
nearby = nearby_estimates(model, listings, inputs, est.price_cr)
if nearby.empty:
    empty_state("No nearby areas to compare for this location.", "Nearby areas are found by sector number, so named localities have none.")
else:
    cheaper = nearby.loc[nearby["diff_pct"].idxmin()]
    if cheaper["diff_pct"] < -3:
        takeaway(f"{cheaper['sector'].title()} is about {abs(cheaper['diff_pct']):.0f}% cheaper for the same property.")
    st.dataframe(nearby.assign(price_cr=lambda d: cr_to_lac(d["price_cr"])).rename(columns={"sector": "Area", "price_cr": "Estimated price (Lac)", "diff_pct": "Compared with your area (%)",
                                        "listings": "Listings"}), hide_index=True, width="stretch",
                 column_config={"Estimated price (Lac)": st.column_config.NumberColumn(format="%.0f"),
                                "Compared with your area (%)": st.column_config.NumberColumn(format="%+.0f%%")})
    st.caption("Nearby means a close sector number. It is not exact distance.")

st.markdown("**4. Recommended for you** (same filters)")
pool = listings[(listings["property_type"] == ptype) & (listings["city"] == city)]
recs = recommend(pool, budget, bhk or 3, area, sector, top_n=6, fair_price=fair)
if recs.empty:
    empty_state("No listings found for these filters.")
else:
    if not recs["within_budget"].any():
        st.warning("Nothing fits this budget right now. These are the closest matches, shown above your budget.")
    recs["Deal"] = recs["deal_label"].map(deal_badge)
    view = recs.assign(price_cr=lambda d: cr_to_lac(d["price_cr"]))[["sector", "bedrooms", "area_sqft", "price_cr", "Deal", "reason", "link"]].rename(columns={
        "sector": "Area", "bedrooms": "BHK", "area_sqft": "Size (sq ft)", "price_cr": "Asking price (Lac)", "reason": "Why it matches",
        "link": "Listing"})
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "Listing": st.column_config.LinkColumn(display_text="open"), "Size (sq ft)": st.column_config.NumberColumn(format="%d"),
        "Asking price (Lac)": st.column_config.NumberColumn(format="%.0f"), "BHK": st.column_config.NumberColumn(format="%d")})
    st.caption("🟢 Good deal = asking price at least 10% below the model's fair price. 🔴 Above market = more than 10% above it.")
