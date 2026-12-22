import pytest

from src.analytics import BUDGET_BANDS
from src.money import cr_to_lac, fmt_lac, lac_to_cr


def test_conversions_round_trip():
    assert cr_to_lac(1.78) == pytest.approx(178.0) and lac_to_cr(250) == pytest.approx(2.5)
    assert lac_to_cr(cr_to_lac(3.3)) == pytest.approx(3.3)


@pytest.mark.parametrize("cr,text", [(1.78, "₹ 1.78 Cr"), (0.455, "₹ 46 Lac"), (12.5, "₹ 12.5 Cr"), (0.05, "₹ 5 Lac"), (1.0, "₹ 1 Cr"), (0.999, "₹ 1 Cr"), (2.0, "₹ 2 Cr")])
def test_fmt_switches_to_crore_at_100_lac(cr, text):
    assert fmt_lac(cr) == text


def test_fmt_lac_decimals_and_missing():
    assert fmt_lac(0.784, decimals=1) == "₹ 78.4 Lac"
    assert fmt_lac(float("nan")) == "–" and fmt_lac(None) == "–"


def test_budget_bands_are_labelled_in_lac():
    assert all("Lac" in name for name in BUDGET_BANDS) and "Cr" not in " ".join(BUDGET_BANDS)
