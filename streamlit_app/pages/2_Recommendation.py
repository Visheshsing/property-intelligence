import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import listing_fair_prices, load_listings, load_model, load_projects, sector_options, setup

from src.money import cr_to_lac, fmt_lac, lac_to_cr
from src.nearby import nearby_sectors
from src.recommend import new_launches, recommend
from streamlit_app.ui import deal_badge, empty_state, hero, takeaway

setup("Find listings", "💡")
hero("Find listings that fit you", "Real listings ranked by how well they match your budget and needs, with a label for good deals.")

df, model = load_listings(), load_model()
fair = listing_fair_prices(model, df)

st.sidebar.header("Your needs")
city = st.sidebar.selectbox("City", sorted(df["city"].unique()), format_func=str.title)
ptype = st.sidebar.selectbox("Property type", ["flat", "house", "plot"], format_func=str.title)
budget = lac_to_cr(st.sidebar.number_input("Budget (₹ Lac)", 10, 50000, 200, step=10))
bhk = st.sidebar.select_slider("Bedrooms (BHK)", options=[1, 2, 3, 4, 5, 6], value=3) if ptype != "plot" else None
sectors = sector_options(df, city, ptype)
sector = st.sidebar.selectbox("Preferred area (optional)", [None] + sectors, format_func=lambda s: "Any area" if s is None else s)
near_only = st.sidebar.checkbox("Only this area and nearby areas", disabled=sector is None, help="Nearby = a close sector number")
area = st.sidebar.number_input("Target size in sq ft (0 = any)", 0, 200000, 0, step=50) or None
deals = st.sidebar.multiselect("Show only", ["Good deal", "Fair price", "Above market"], placeholder="All listings")
top_n = st.sidebar.slider("How many to show", 3, 30, 10)

tab_listings, tab_launches = st.tabs(["Listings", "New launches"])

with tab_listings:
    pool = df[(df["property_type"] == ptype) & (df["city"] == city)]
    if near_only and sector:
        pool = pool[pool["sector"].isin([sector, *nearby_sectors(pool["sector"].unique(), sector)])]
    recs = recommend(pool, budget, bhk or 3, area, sector, top_n=len(pool) or 1, fair_price=fair)
    if deals:
        recs = recs[recs["deal_label"].isin(deals)]
    recs = recs.head(top_n)
    if recs.empty:
        empty_state("No listings match these filters.", "Try a higher budget, another area, or remove the deal filter.")
    else:
        n_good = int((recs["deal_label"] == "Good deal").sum())
        if not recs["within_budget"].any():
            st.warning("Nothing fits this budget right now. These are the closest matches, shown above your budget.")
        takeaway(f"{len(recs)} listings shown, {n_good} of them priced as a good deal.")
        recs["Deal"] = recs["deal_label"].map(deal_badge)
        recs = recs.assign(price_cr=cr_to_lac(recs["price_cr"]), fair_price_cr=cr_to_lac(recs["fair_price_cr"]))
        view = recs[["sector", "bedrooms", "bathrooms", "area_sqft", "price_cr", "fair_price_cr", "Deal", "age", "reason", "link"]].rename(
            columns={"sector": "Area", "bedrooms": "BHK", "bathrooms": "Baths", "area_sqft": "Size (sq ft)", "price_cr": "Asking price (Lac)",
                     "fair_price_cr": "Fair price (Lac)", "age": "Age", "reason": "Why it matches", "link": "Listing"})
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "Listing": st.column_config.LinkColumn(display_text="open"), "Size (sq ft)": st.column_config.NumberColumn(format="%d"),
            "Asking price (Lac)": st.column_config.NumberColumn(format="%.0f"), "Fair price (Lac)": st.column_config.NumberColumn(format="%.0f")})
        st.caption("Fair price is what the model thinks a similar property should cost. A good deal is asking at least 10% below it.")

with tab_launches:
    projects = load_projects()
    if ptype == "plot":
        empty_state("New launches are listed for flats and houses.", "Switch the property type to see them.")
    elif projects.empty:
        empty_state("No new-launch data is available.")
    else:
        launches = new_launches(projects, budget, bhk, sector, top_n=top_n)
        if launches.empty:
            empty_state(f"No new launches with {bhk} BHK start at or below {fmt_lac(budget)}.", "Try a higher budget or a different BHK.")
        else:
            st.caption("New projects list a price range per BHK, so these are matched on budget and BHK only.")
            view = launches.assign(Price=lambda d: d.apply(lambda r: f"₹ {cr_to_lac(r.price_min_cr):,.0f} – {cr_to_lac(r.price_max_cr):,.0f} Lac", axis=1),
                                   Size=lambda d: d.apply(lambda r: f"{r.area_min_sqft:,.0f} – {r.area_max_sqft:,.0f} sq ft", axis=1))
            st.dataframe(view[["project", "sector", "bhk", "Size", "Price", "fit", "link"]].rename(
                columns={"project": "Project", "sector": "Area", "bhk": "BHK", "fit": "Fit with your budget", "link": "Details"}),
                hide_index=True, width="stretch", column_config={"Details": st.column_config.LinkColumn(display_text="open")})
