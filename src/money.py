"""Prices are stored in ₹ crore (1 Cr = 100 Lac) but shown to people in Lac."""
import math

LAC_PER_CR = 100


def cr_to_lac(cr: float) -> float:
    return cr * LAC_PER_CR


def lac_to_cr(lac: float) -> float:
    return lac / LAC_PER_CR


def fmt_lac(cr, decimals: int = 0) -> str:
    """'₹ 178 Lac' from a value in crore; '–' when missing."""
    if cr is None or (isinstance(cr, float) and math.isnan(cr)):
        return "–"
    return f"₹ {cr_to_lac(cr):,.{decimals}f} Lac"
