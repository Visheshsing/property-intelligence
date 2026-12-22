import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from src.data.contract import validate_cleaned
from src.data.datacleaning import OUTPUT_COLUMNS


def _row(**over):
    base = {"property_id": "A1", "property_type": "flat", "city": "gurgaon", "society": "x", "sector": "sector 1",
            "price_cr": 1.5, "area_sqft": 1200.0, "area_kind": "super", "price_per_sqft": 12500.0, "open_sides": float("nan"), "bedrooms": 3.0,
            "bathrooms": 2.0, "balconies": 1.0, "floor": 3.0, "total_floors": 10.0, "age": "1-5 yrs",
            "facing": "east", "furnish_items": 2.0, "feature_count": 5.0, "has_servant_room": 0,
            "has_study_room": 0, "has_pooja_room": 0, "has_store_room": 0, "link": "http://x/1"}
    base.update(over)
    return base


def _frame(*rows):
    return pd.DataFrame(list(rows))[OUTPUT_COLUMNS]


def test_valid_frame_passes():
    out = validate_cleaned(_frame(_row(), _row(property_id="A2", property_type="house", link="http://x/2")))
    assert len(out) == 2


@pytest.mark.parametrize("bad", [{"price_cr": 0.0}, {"price_cr": -1.0}, {"bedrooms": 11.0}, {"bedrooms": 0.0},
                                 {"property_type": "villa"}])
def test_invalid_values_rejected(bad):
    with pytest.raises((SchemaError, SchemaErrors)):
        validate_cleaned(_frame(_row(**bad)))


def test_duplicate_property_id_rejected():
    with pytest.raises((SchemaError, SchemaErrors)):
        validate_cleaned(_frame(_row(), _row(link="http://x/2")))
