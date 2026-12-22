import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_json, load_listings, load_metrics, load_model, setup

from src.explain import global_importance
from src.features.schema import FEATURES, add_engineered
from src.money import fmt_lac
from streamlit_app.ui import hero, show_cards, takeaway

setup("How accurate is this?", "🔍")
hero("How accurate is this?", "What the estimate is based on, how far off it can be, and where to be careful.")

metrics, model, listings = load_metrics(), load_model(), load_listings()
best = metrics["models"][metrics["best_model"]]
base, base_pct = metrics["baseline_mae_cr"], metrics.get("baseline_mdape")
pct = best.get("test_mdape")

cards = []
if pct is not None and base_pct is not None:
    cards += [("Typical error", f"~{pct:.0%}", "of the asking price, on listings the model never saw"),
              ("Simple area-average guess", f"~{base_pct:.0%}", "same measure, using only the area's average price per sq ft")]
cards += [("Average error", f"± {fmt_lac(best['test_mae_cr'])}", f"the simple guess averages ± {fmt_lac(base)}"),
          ("Range reliability", f"{metrics['coverage_on_test']:.0%}", f"aimed for {metrics['conformal']['coverage']:.0%}; measured on unseen listings")]
show_cards(cards)
better = (1 - best["test_mae_cr"] / base) * 100
if pct is not None and base_pct is not None and pct >= base_pct - 0.005:
    takeaway(f"For a typical listing the model and a simple area-average guess are about equally close (~{pct:.0%} off). "
             f"The model does better on unusual and expensive properties (average error {better:.0f}% lower), and adds a reliable price range and the reasons behind each estimate.")
else:
    takeaway(f"On listings the model never saw, its estimates were off by about {fmt_lac(best['test_mae_cr'])} on average, versus {fmt_lac(base)} for a simple area-average guess.")

st.header("What matters most for the price")
sample = add_engineered(listings.sample(min(300, len(listings)), random_state=0))[FEATURES]
imp = global_importance(model, sample).head(8)
fig = px.bar(imp.iloc[::-1], x="importance", y="label", orientation="h", color_discrete_sequence=["#4F46E5"],
             labels={"importance": "Average influence on the price", "label": ""})
fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig, width="stretch")

st.header("Where is it more or less accurate?")
seg = pd.DataFrame(metrics.get("segments", []))
if seg.empty:
    st.info("Detailed accuracy by property type and price band isn't available yet.")
else:
    seg = seg.rename(columns={"property_type": "Type", "price_band": "Price band", "mae_cr": "Typical error (Lac)", "mape": "Typical error (%)", "n": "Listings"})
    seg["Type"] = seg["Type"].str.title()
    seg["Typical error (Lac)"] = (seg["Typical error (Lac)"] * 100).round(0)
    seg["Typical error (%)"] = (seg["Typical error (%)"] * 100).round(0)
    st.dataframe(seg, hide_index=True, width="stretch")
    st.caption("Expensive properties and types with fewer listings are harder to estimate.")

st.header("About the data")
quality = load_json("data_quality.json")
card = load_json("model_card.json")
c1, c2 = st.columns(2)
c1.markdown(f"- **{len(listings):,}** cleaned listings\n- **{metrics['n_train']:,}** used to train, **{metrics['n_calibration']:,}** to calibrate the range, "
            f"**{metrics['n_test']:,}** kept aside to test")
if quality:
    worst = [m for m in quality["missing"] if m["pct"] > 10][:3]
    c2.markdown("Most-often-missing details: " + (", ".join(f"{m['column'].replace('_', ' ')} ({m['pct']:.0f}%)" for m in worst) or "none"))

st.header("Things to keep in mind")
for line in card.get("limitations", ["Prices are asking prices from listings, not final sale prices."]):
    st.markdown(f"- {line}")
