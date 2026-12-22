import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from src.data import datacleaning as dc
from src.data.contract import validate_cleaned


def test_plot_area_converts_sqm_to_sqft():
    assert dc.parse_plot_area_sqft("(209 sq.m.) Plot Area") == pytest.approx(2249.7, rel=0.01)
    assert dc.parse_plot_area_sqft("(100-200 sq.m.) Plot Area") == pytest.approx(150 * 10.7639, rel=0.01)  # range -> mean
    assert np.isnan(dc.parse_plot_area_sqft(np.nan))


def test_parse_open_sides():
    assert dc.parse_open_sides("2.0") == 2.0 and dc.parse_open_sides(3) == 3.0
    assert np.isnan(dc.parse_open_sides(np.nan))


def _raw_plot(**over):
    base = {"property_id": "L1", "property_type": "plot", "link": "http://x/L1", "society": "central park plots",
            "price": "3.75 Crore", "areaWithType": "(209 sq.m.) Plot Area", "address": "Sector-33 Sohna, Gurgaon, Haryana",
            "noOfOpenSides": "1.0"}
    base.update(over)
    return base


def _raw_flat():
    return {"property_id": "F1", "property_type": "flat", "link": "http://x/F1", "society": "s", "price": "1.5 Crore",
            "areaWithType": "Super Built up area 1300(120.77 sq.m.)", "address": "Sector 56, Gurgaon, Haryana",
            "bedRoom": "3 Bedrooms", "bathroom": "2 Bathrooms", "balcony": "1 Balcony", "floorNum": "3rd of 10 Floors",
            "agePossession": "1 to 5 Year Old", "facing": "East"}


def test_clean_keeps_plots_with_nan_bedrooms_and_open_sides():
    out = dc.clean(pd.DataFrame([_raw_flat(), _raw_plot()]), "gurgaon")
    plot = out[out["property_type"] == "plot"].iloc[0]
    assert plot["area_sqft"] == pytest.approx(2249.7, rel=0.01) and plot["area_kind"] == "plot"
    assert np.isnan(plot["bedrooms"]) and plot["open_sides"] == 1.0
    assert (out["property_type"] == "flat").sum() == 1  # flats unaffected


def test_clean_still_drops_flat_without_bedrooms():
    flat = _raw_flat() | {"bedRoom": None}
    assert dc.clean(pd.DataFrame([flat]), "gurgaon").empty


def test_contract_plot_rules():
    row = dc.clean(pd.DataFrame([_raw_flat(), _raw_plot()]), "gurgaon")
    assert len(validate_cleaned(row)) == 2
    bad = row.copy()
    bad.loc[bad["property_type"] == "flat", "bedrooms"] = np.nan
    with pytest.raises((SchemaError, SchemaErrors)):
        validate_cleaned(bad)
