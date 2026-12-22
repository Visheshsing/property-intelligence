import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_listings, setup

from src.analytics import (
    BHK_OPTIONS,
    BUDGET_BANDS,
    age_takeaway,
    bhk_takeaway,
    filter_listings,
    sector_table,
    sector_takeaway,
    summarize,
    type_takeaway,
    value_sectors,
)
from src.money import fmt_lac
from streamlit_app.ui import hero, takeaway

setup("Market insights", "📊")
hero("Market insights", "See where properties are cheap or expensive and what moves the price. Click the filters to narrow things down.")

df = load_listings()
st.session_state.setdefault("reset_n", 0)
n = st.session_state["reset_n"]  # changing this number resets every filter below


def reset_filters():
    st.session_state["reset_n"] += 1


# ---------------- Filters (clickable) ----------------
with st.container(border=True):
    st.markdown("**Filters** &nbsp; (nothing selected = show all)")
    cities_all = sorted(df["city"].unique())
    f1, f2 = st.columns([1, 1])
    cities = f1.pills("City", cities_all, selection_mode="multi", format_func=str.title, key=f"city{n}") if len(cities_all) > 1 else cities_all
    ptype = f2.segmented_control("Property type", ["All", "Flat", "House", "Plot"], default="All", key=f"ptype{n}") or "All"
    f3, f4 = st.columns([1, 1])
    bhks = f3.pills("BHK (bedrooms)", BHK_OPTIONS, selection_mode="multi", key=f"bhk{n}")
    bands = f4.pills("Budget", list(BUDGET_BANDS), selection_mode="multi", key=f"bands{n}")
    st.button("↺ Reset all filters", on_click=reset_filters)

base = filter_listings(df, cities or None, ptype, bhks or None, bands or None)
if base.empty:
    st.warning("No listings match these filters. Try removing a filter, or press **Reset all filters**.")
    st.stop()

cards = st.container()  # filled in after the sector chart tells us which areas were clicked

# ---------------- 1. Where is it expensive? (click a bar) ----------------
st.header("1. Which areas cost the most?")
takeaway(sector_takeaway(sector_table(base, top=1), base))
sort = st.segmented_control("Show", ["Most expensive", "Cheapest", "Most listings"], default="Most expensive", key=f"sort{n}") or "Most expensive"
table = sector_table(base, sort=sort, top=20)
clicked: list[str] = []
if table.empty:
    st.info("Too few listings per area to compare with these filters (an area needs at least 5 listings).")
else:
    fig = px.bar(table.assign(median_price_lac=table["median_price_cr"] * 100).iloc[::-1], x="median_price_per_sqft", y="sector", orientation="h", custom_data=["median_price_lac", "listings"],
                 labels={"median_price_per_sqft": "Typical price per sq ft (₹)", "sector": ""})
    fig.update_traces(hovertemplate="<b>%{y}</b><br>₹%{x:,.0f} per sq ft<br>typical price ₹%{customdata[0]:,.0f} Lac<br>%{customdata[1]} listings<extra></extra>")
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), clickmode="event+select")
    event = st.plotly_chart(fig, on_select="rerun", selection_mode="points", width="stretch", key=f"sector_chart{n}")
    clicked = [p["y"] for p in event.selection.points] if event and event.selection else []
    st.caption("💡 Click one or more bars to filter every section below to those areas. Each area needs at least 5 listings to appear.")

f = filter_listings(base, sectors=clicked or None)
if clicked:
    st.success("Showing only: " + ", ".join(clicked) + " (click the chart background or press **Reset all filters** to clear)")

with cards:
    s = summarize(f)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings", f"{s['listings']:,}")
    c2.metric("Typical price", fmt_lac(s["median_price_cr"]), help="The middle price: half of the listings cost less, half cost more.")
    c3.metric("Typical price per sq ft", f"₹ {s['median_price_per_sqft']:,.0f}")
    c4.metric("Typical size", f"{s['median_area_sqft']:,.0f} sq ft")

# ---------------- 2. BHK ----------------
st.header("2. What does each BHK size cost?")
takeaway(bhk_takeaway(f))
by_bhk = f[f["bedrooms"] <= 6].groupby(["bedrooms", "property_type"])["price_cr"].median().mul(100).reset_index()
fig2 = px.bar(by_bhk, x="bedrooms", y="price_cr", color="property_type", barmode="group",
              labels={"bedrooms": "BHK (bedrooms)", "price_cr": "Typical price (₹ Lac)", "property_type": "Type"})
fig2.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig2, width="stretch")

# ---------------- 3. Age ----------------
st.header("3. Do newer properties cost more per sq ft?")
takeaway(age_takeaway(f))
order = ["0-1 yrs", "1-5 yrs", "5-10 yrs", "10+ yrs", "under construction", "unknown"]
by_age = f.groupby("age")["price_per_sqft"].agg(["median", "size"]).reindex(order).dropna().reset_index()
fig3 = px.bar(by_age, x="age", y="median", hover_data={"size": True}, labels={"age": "Age of property", "median": "Typical price per sq ft (₹)", "size": "listings"})
fig3.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig3, width="stretch")

# ---------------- 4. Flats vs houses ----------------
st.header("4. Where is the best value?")
best_value = value_sectors(f, top=8, min_listings=10)
if best_value.empty:
    st.info("Not enough listings per area to rank value with these filters (an area needs at least 10).")
else:
    takeaway(f"{best_value.iloc[0]['sector']} is the cheapest area per sq ft (₹{best_value.iloc[0]['median_price_per_sqft']:,.0f}) among areas with 10+ listings.")
    figv = px.bar(best_value.iloc[::-1], x="median_price_per_sqft", y="sector", orientation="h", color_discrete_sequence=["#16A34A"],
                  labels={"median_price_per_sqft": "Typical price per sq ft (₹)", "sector": ""})
    figv.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(figv, width="stretch")

st.header("5. Flats, houses and plots compared")
takeaway(type_takeaway(f))
cmp = f.groupby("property_type").agg(Listings=("price_cr", "size"), Typical_price_Lac=("price_cr", lambda s: s.median() * 100),
                                      Typical_price_per_sqft=("price_per_sqft", "median"), Typical_size_sqft=("area_sqft", "median")).round(1)
cmp.index = cmp.index.str.title()
st.dataframe(cmp.rename(columns=lambda c: c.replace("_", " ")), width="stretch")

# ---------------- 5. Listings ----------------
st.header("6. The listings behind these numbers")
st.caption("Click a column heading to sort. Click 'open' to see the listing on 99acres.")
cols = ["city", "sector", "property_type", "bedrooms", "area_sqft", "price_cr", "price_per_sqft", "age", "link"]
st.dataframe(f[cols].sort_values("price_cr").assign(price_cr=lambda d: d["price_cr"] * 100).rename(columns={"city": "City", "sector": "Area", "property_type": "Type", "bedrooms": "BHK",
             "area_sqft": "Size (sq ft)", "price_cr": "Price (Lac)", "price_per_sqft": "Price per sq ft", "age": "Age", "link": "Listing"}),
             hide_index=True, width="stretch", height=380,
             column_config={"Listing": st.column_config.LinkColumn(display_text="open"), "Size (sq ft)": st.column_config.NumberColumn(format="%d"),
                            "Price per sq ft": st.column_config.NumberColumn(format="%d"), "Price (Lac)": st.column_config.NumberColumn(format="%.0f")})
