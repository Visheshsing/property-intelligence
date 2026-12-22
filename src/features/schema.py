"""Single source of truth for which columns the model may see."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "price_cr"
NUMERIC = ["area_sqft", "bedrooms", "bathrooms", "balconies", "floor", "total_floors", "furnish_items",
           "feature_count", "has_servant_room", "has_study_room", "has_pooja_room", "has_store_room"]
CATEGORICAL = ["city", "property_type", "sector", "area_kind", "age", "facing"]
FEATURES = NUMERIC + CATEGORICAL
# Never model inputs: they are the answer (or derived from it).
LEAKY = ["price_cr", "price_per_sqft"]


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False)
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def make_X_and_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURES].copy(), df[TARGET]
