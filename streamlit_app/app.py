"""Entry point: `streamlit run streamlit_app/app.py`. Pages sit in a horizontal bar at the top."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from streamlit_app.ui import inject_css  # noqa: E402

st.set_page_config(page_title="PropIQ · Property intelligence", page_icon="🏠", layout="wide")
inject_css()
st.session_state["_in_nav"] = True

navigation = st.navigation([
    st.Page("Home.py", title="Home", icon="🏠", default=True),
    st.Page("pages/1_Prediction.py", title="Price estimate", icon="🔮", url_path="estimate"),
    st.Page("pages/2_Recommendation.py", title="Find listings", icon="💡", url_path="listings"),
    st.Page("pages/3_Analytics.py", title="Market insights", icon="📊", url_path="insights"),
    st.Page("pages/4_Model_Transparency.py", title="How accurate is this?", icon="🔍", url_path="accuracy"),
], position="top")
navigation.run()
