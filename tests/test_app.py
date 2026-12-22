from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.helpers import write_artifacts

REPO = Path(__file__).resolve().parent.parent

PAGES = ["streamlit_app/Home.py", "streamlit_app/pages/1_Prediction.py", "streamlit_app/pages/2_Recommendation.py",
         "streamlit_app/pages/3_Analytics.py", "streamlit_app/pages/4_Model_Transparency.py"]


@pytest.fixture(autouse=True)
def _clear_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    write_artifacts(tmp_path)
    monkeypatch.setenv("PROPERTY_ROOT", str(tmp_path))
    return tmp_path


def _all_text(at):
    parts = []
    for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.header, at.subheader, at.title):
        parts += [str(e.value) for e in group]
    return " ".join(parts)


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exception(artifacts, page):
    at = AppTest.from_file(str(REPO / page), default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_missing_artifacts_show_instruction_not_traceback(tmp_path, monkeypatch, page):
    monkeypatch.setenv("PROPERTY_ROOT", str(tmp_path))
    at = AppTest.from_file(str(REPO / page), default_timeout=90).run()
    assert not at.exception and at.error and "pipeline" in str(at.error[0].value)


def test_unusual_combination_shows_warning(artifacts):
    at = AppTest.from_file(str(REPO / "streamlit_app/pages/1_Prediction.py"), default_timeout=90).run()
    at.select_slider(key="bhk").set_value(6)
    at.number_input(key="area").set_value(300)
    at.button(key="predict").click().run()
    assert not at.exception and "double-check" in _all_text(at)


def test_plot_hides_bhk_and_recommends_plots(artifacts):
    at = AppTest.from_file(str(REPO / "streamlit_app/pages/1_Prediction.py"), default_timeout=90).run()
    at.selectbox(key="ptype").set_value("plot")
    at.run()
    assert len(at.select_slider) == 0
    at.button(key="predict").click().run()
    assert not at.exception
    table = at.dataframe[-1].value  # the listings table comes last
    assert table["Why it matches"].str.contains("plot").all()


def test_no_page_claims_a_single_city(artifacts):
    for page in PAGES:
        text = _all_text(AppTest.from_file(str(REPO / page), default_timeout=90).run()).lower()
        assert "gurgaon only" not in text and "only gurgaon" not in text


def test_recommendation_page_lists_new_launches(artifacts):
    at = AppTest.from_file(str(REPO / "streamlit_app/pages/2_Recommendation.py"), default_timeout=90).run()
    assert not at.exception and len(at.tabs) == 2


def test_prediction_waits_for_the_button(artifacts):
    at = AppTest.from_file(str(REPO / "streamlit_app/pages/1_Prediction.py"), default_timeout=90).run()
    assert not at.exception and "Predict price" in _all_text(at) and len(at.dataframe) == 0  # nothing estimated yet
    at.button(key="predict").click().run()
    assert not at.exception and len(at.dataframe) >= 1


def test_changing_a_filter_after_predicting_prompts_to_repredict(artifacts):
    at = AppTest.from_file(str(REPO / "streamlit_app/pages/1_Prediction.py"), default_timeout=90).run()
    at.button(key="predict").click().run()
    at.number_input(key="area").set_value(2500)
    at.run()
    assert not at.exception and "filters changed" in _all_text(at).lower()


def test_prediction_shows_nearby_areas(artifacts):
    at = AppTest.from_file(str(REPO / "streamlit_app/pages/1_Prediction.py"), default_timeout=90).run()
    at.button(key="predict").click().run()
    assert "Nearby areas" in _all_text(at) and not at.exception


def test_top_navigation_entry_runs(artifacts):
    at = AppTest.from_file(str(REPO / "streamlit_app/app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]


def test_home_search_shows_area_summary(artifacts):
    at = AppTest.from_file(str(REPO / "streamlit_app/Home.py"), default_timeout=90).run()
    before = len(at.metric)
    at.selectbox(key="home_search").set_value("sector 2")
    at.run()
    assert not at.exception and len(at.metric) == before + 3
    assert any("Typical price per sq ft" == m.label for m in at.metric)


def test_product_is_named_propiq(artifacts):
    assert "PropIQ" in _all_text(AppTest.from_file(str(REPO / "streamlit_app/Home.py"), default_timeout=90).run())
