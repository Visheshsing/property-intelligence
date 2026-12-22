import pandas as pd
import pytest

from src.data.dataingetion import load_raw

SRC = [{'file': 'f.csv', 'property_type': 'flat'}, {'file': 'h.csv', 'property_type': 'house'}]


def test_load_raw_merges_both_types(tmp_path):
    pd.DataFrame({"price": ["1 Crore"], "floorNum": ["2nd of 4 Floors"]}).to_csv(tmp_path / "f.csv", index=False)
    pd.DataFrame({"price": ["2 Crore"], "noOfFloor": ["3 Floors"]}).to_csv(tmp_path / "h.csv", index=False)
    df = load_raw(tmp_path, SRC)
    assert set(df["property_type"]) == {"flat", "house"}
    assert "floorNum" in df.columns and "noOfFloor" not in df.columns


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path, SRC)
