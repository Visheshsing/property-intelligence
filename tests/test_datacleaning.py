import numpy as np
import pandas as pd
import pytest

from src.data import datacleaning as dc


@pytest.mark.parametrize("v,exp", [("45 Lac", 0.45), ("5.25 Crore", 5.25), ("94.25 Lac", 0.9425), ("Price on Request", None), (np.nan, None)])
def test_parse_price_cr(v, exp):
    r = dc.parse_price_cr(v)
    assert np.isnan(r) if exp is None else r == pytest.approx(exp)


def test_parse_area_prefers_super_built_up_and_converts_sqm():
    a, kind = dc.parse_area_sqft("Super Built up area 1300(120.77 sq.m.)Carpet area: 960 sq.ft. (89.19 sq.m.)")
    assert kind == "super" and a == pytest.approx(1300, rel=0.01)
    a, kind = dc.parse_area_sqft("Carpet area: 1760 (163.51 sq.m.)")
    assert kind == "carpet" and a == pytest.approx(1760, rel=0.01)
    a, kind = dc.parse_area_sqft("Plot area 500(418.06 sq.m.)")  # sq.yards listing
    assert kind == "plot" and a == pytest.approx(4500, rel=0.01)
    assert np.isnan(dc.parse_area_sqft(np.nan)[0])


def test_parse_count():
    assert dc.parse_count("2 Bedrooms") == 2 and dc.parse_count("3+ Balconies") == 3
    assert np.isnan(dc.parse_count(np.nan))


def test_parse_floor():
    assert dc.parse_floor("4th\xa0\xa0 of 4 Floors") == (4, 4)
    assert dc.parse_floor("12nd\xa0\xa0 of 16 Floors") == (12, 16)
    assert dc.parse_floor("Ground of 1 Floors") == (0, 1)
    f, t = dc.parse_floor("3 Floors")
    assert np.isnan(f) and t == 3


@pytest.mark.parametrize("v,exp", [("0 to 1 Year Old", "0-1 yrs"), ("10+ Year Old", "10+ yrs"), ("undefined", "unknown"),
                                   ("Within 6 months", "under construction"), ("By 2024", "under construction"), (np.nan, "unknown")])
def test_parse_age(v, exp):
    assert dc.parse_age(v) == exp


def test_extract_sector():
    assert dc.extract_sector("T-8, Sector 68 Gurgaon, Gurgaon, Haryana") == "sector 68"
    assert dc.extract_sector("123, Sector 70A Gurgaon, Gurgaon, Haryana") == "sector 70a"
    assert dc.extract_sector("Dlf City Phase 2, DLF Phase 2, Gurgaon, Haryana") == "dlf phase 2"
    assert dc.extract_sector("Sohna Road, Gurgaon, Haryana") == "sohna road"
    assert dc.extract_sector(np.nan) == "other"


def test_extract_city():
    assert dc.extract_city("T-8, Sector 68 Gurgaon, Gurgaon, Haryana") == "gurgaon"
    assert dc.extract_city("Whitefield, Bengaluru, Karnataka") == "bengaluru"
    assert dc.extract_city("Pune, Maharashtra") == "pune"
    assert dc.extract_city(np.nan) == "unknown"


def test_extract_sector_other_city():
    assert dc.extract_sector("Whitefield, Bengaluru, Karnataka") == "whitefield"


def test_furnish_items_ignores_no_items():
    assert dc.furnish_items("['5 Fan', 'No AC', '2 Geyser']") == 2
    assert np.isnan(dc.furnish_items(np.nan))


def _row(**kw):
    base = dict(property_id="A1", property_type="flat", society="x", price="1 Crore", areaWithType="Carpet area: 1000 (92.9 sq.m.)",
                bedRoom="2 Bedrooms", bathroom="2 Bathrooms", balcony="1 Balcony", address="Sector 56 Gurgaon, Gurgaon, Haryana",
                floorNum="2nd of 4 Floors", facing="East", agePossession="1 to 5 Year Old", furnishDetails=np.nan,
                features=np.nan, additionalRoom="Study Room", link="http://a")
    base.update(kw)
    return base


def test_clean_drops_header_rows_requests_duplicates_and_outliers():
    rows = [_row(),
            _row(property_id="header", price="price", link="link"),
            _row(property_id="B", price="Price on Request", link="http://b"),
            _row(property_id="A1", link="http://a2"),  # duplicate property_id
            _row(property_id="C", price="9 Lac", link="http://c")]  # 900/sqft-ish -> implausible rate
    out = dc.clean(pd.DataFrame(rows))
    assert list(out["property_id"]) == ["A1"]
    assert out.loc[0, "city"] == "gurgaon" and out.loc[0, "sector"] == "sector 56" and out.loc[0, "has_study_room"] == 1
    assert out.loc[0, "price_per_sqft"] == pytest.approx(10000, rel=0.01)


def test_default_city_used_when_address_has_none():
    out = dc.clean(pd.DataFrame([_row(address="Sohna Road")]), default_city="Gurgaon")
    assert out.loc[0, "city"] == "gurgaon"
