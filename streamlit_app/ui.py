"""Shared look and feel: one stylesheet and a few small building blocks used by every page."""
import streamlit as st

PRIMARY = "#4F46E5"
GOOD, WARN, BAD = "#16A34A", "#D97706", "#DC2626"

_CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #4F46E5 0%, #7C3AED 100%); color: white; padding: 1.6rem 1.8rem;
       border-radius: 16px; margin-bottom: 1.2rem;}
.hero h1 {margin: 0 0 .3rem 0; font-size: 2rem; color: white;}
.hero p {margin: 0; opacity: .92; font-size: 1.05rem;}
.card {background: #F4F5FB; border-radius: 14px; padding: 1rem 1.2rem; height: 100%;}
.card .label {font-size: .85rem; color: #6B7280; margin-bottom: .15rem;}
.card .value {font-size: 1.7rem; font-weight: 700; color: #1F2430;}
.card .sub {font-size: .85rem; color: #6B7280; margin-top: .1rem;}
.price {font-size: 2.6rem; font-weight: 800; color: #4F46E5; line-height: 1.1;}
.takeaway {background: #EEF2FF; border-left: 4px solid #4F46E5; padding: .6rem .9rem; border-radius: 6px;
           margin: .2rem 0 .8rem 0; color: #312E81;}
.badge {display: inline-block; padding: .1rem .55rem; border-radius: 999px; font-size: .8rem; font-weight: 600;}
.badge.good {background: #DCFCE7; color: #166534;} .badge.fair {background: #E0E7FF; color: #3730A3;}
.badge.above {background: #FEE2E2; color: #991B1B;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str = "") -> str:
    """HTML for one stat card; place it with st.markdown(..., unsafe_allow_html=True)."""
    return (f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>'
            f'<div class="sub">{sub}</div></div>')


def show_cards(cards: list[tuple[str, str, str]]) -> None:
    for col, (label, value, sub) in zip(st.columns(len(cards)), cards):
        col.markdown(metric_card(label, value, sub), unsafe_allow_html=True)


def takeaway(text: str) -> None:
    if text:
        st.markdown(f'<div class="takeaway">💡 {text}</div>', unsafe_allow_html=True)


def empty_state(message: str, hint: str = "") -> None:
    st.info(f"{message}" + (f"\n\n{hint}" if hint else ""))


def friendly_error(message: str) -> None:
    st.error(message)


def deal_badge(label: str) -> str:
    return {"Good deal": "🟢 Good deal", "Fair price": "🔵 Fair price", "Above market": "🔴 Above market"}.get(label, "")
