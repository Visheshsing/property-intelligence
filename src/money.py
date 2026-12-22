"""Prices are stored in ₹ crore (1 Cr = 100 Lac). People see Lac below 1 Cr and Cr from 1 Cr up."""
import math

LAC_PER_CR = 100


def cr_to_lac(cr: float) -> float:
    return cr * LAC_PER_CR


def lac_to_cr(lac: float) -> float:
    return lac / LAC_PER_CR


def fmt_lac(cr, decimals: int = 0) -> str:
    """'₹ 85 Lac' below one crore, '₹ 1.78 Cr' from one crore up (100 Lac reads as '₹ 1 Cr'); '–' when missing."""
    if cr is None or (isinstance(cr, float) and math.isnan(cr)):
        return "–"
    lac = round(cr_to_lac(cr), decimals)
    if lac >= LAC_PER_CR:
        return f"₹ {cr:,.2f}".rstrip("0").rstrip(".") + " Cr"
    return f"₹ {lac:,.{decimals}f} Lac"
