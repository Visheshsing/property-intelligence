"""Data contract for the cleaned listings table: bad data stops the pipeline instead of reaching the model."""
import pandera.pandas as pa

SCHEMA = pa.DataFrameSchema(
    {
        "property_id": pa.Column(str, unique=True),
        "property_type": pa.Column(str, pa.Check.isin(["flat", "house", "plot"])),
        "price_cr": pa.Column(float, pa.Check.gt(0)),
        "area_sqft": pa.Column(float, pa.Check.gt(0)),
        "bedrooms": pa.Column(float, pa.Check.in_range(1, 10), nullable=True),  # plots have none
    },
    checks=pa.Check(lambda df: df["bedrooms"].notna() | (df["property_type"] == "plot"),
                    error="only plots may lack bedrooms"),
    strict=False,
    coerce=True,
)


def validate_cleaned(df):
    """Return df if it satisfies the contract; raise a pandera error describing every violation otherwise."""
    return SCHEMA.validate(df, lazy=True)
