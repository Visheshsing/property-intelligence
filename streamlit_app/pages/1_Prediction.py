import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_listings, load_metrics, load_model, sector_options  # noqa: E402
from src.predict import AGES, FACINGS, FURNISH_LEVELS, budget_message, build_input_row, estimate_with_range  # noqa: E402
from src.recommend import recommend  # noqa: E402

st.set_page_config(page_title="Price estimate", layout="wide")
st.title("🔮 Price estimate and options")
st.write("Change any value and the estimate and options update straight away.")

listings, model, metrics = load_listings(), load_model(), load_metrics()

c0, c1, c2, c3, c4 = st.columns(5)
city = c0.selectbox("City", sorted(listings["city"].unique()), format_func=str.title)
sectors = sector_options(listings, city)
if not sectors:
    st.warning("Not enough listings in this city to estimate prices yet.")
    st.stop()
sector = c1.selectbox("Sector / locality", sectors)
ptype = c2.selectbox("Property type", ["flat", "house"])
bhk = c3.selectbox("BHK", [1, 2, 3, 4, 5, 6], index=2)
area = c4.number_input("Area (sq ft)", 100, 20000, 1500, step=50)
budget = st.number_input("Your budget (₹ Cr)", 0.1, 100.0, 2.0, step=0.1)

with st.expander("More options"):
    e1, e2, e3, e4 = st.columns(4)
    floor = e1.number_input("Floor (flats)", 0, 60, 5) if ptype == "flat" else None
    total_floors = e2.number_input("Total floors", 1, 60, 10 if ptype == "flat" else 3)
    furnishing = e3.selectbox("Furnishing", list(FURNISH_LEVELS))
    age = e4.selectbox("Age of property", AGES, index=1)
    facing = e1.selectbox("Facing", FACINGS)
    bathrooms = e2.number_input("Bathrooms", 1, 10, int(bhk))
    balconies = e3.number_input("Balconies", 0, 5, 1)
    servant = e4.checkbox("Servant room")

row = build_input_row(city=city, sector=sector, property_type=ptype, bhk=bhk, area_sqft=area, bathrooms=bathrooms,
                      balconies=balconies, floor=floor, total_floors=total_floors, furnishing=furnishing,
                      age=age, facing=facing, servant_room=servant)
est, low, high = estimate_with_range(model, row, metrics)
st.subheader(f"Estimated market price: ₹ {est:.2f} Cr")
st.write(f"Likely range ₹ {low:.2f} – {high:.2f} Cr (based on the model's error on unseen listings).")
st.info(budget_message(budget, est))
st.caption("What moves the estimate most: **area and sector**. BHK, age and furnishing have a smaller effect in this data, because size already reflects the number of rooms.")

pool = listings[(listings["property_type"] == ptype) & (listings["city"] == city)]
recs = recommend(pool, budget, bhk, area, sector, top_n=6)
st.subheader("Options for your budget (real listings)")
if recs.empty:
    st.warning("No listings found.")
else:
    if not recs["within_budget"].any():
        st.warning("Nothing fits this budget. These are the cheapest matching listings.")
    view = recs[["sector", "bedrooms", "area_sqft", "price_cr", "reason", "link"]].rename(columns={
        "sector": "Sector", "bedrooms": "BHK", "area_sqft": "Area (sqft)", "price_cr": "Price (Cr)", "reason": "Why", "link": "Listing"})
    st.dataframe(view, hide_index=True, use_container_width=True,
                 column_config={"Listing": st.column_config.LinkColumn(display_text="open"),
                                "Area (sqft)": st.column_config.NumberColumn(format="%d")})
