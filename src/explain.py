"""Plain-language explanations of an estimate, from SHAP values.

The models predict log(1 + price). SHAP splits that log value into per-feature contributions, so removing a
feature's effect multiplies (price + 1) by exp(-phi). `effect_cr` is that change in ₹ crore."""
import numpy as np
import pandas as pd
import shap
from catboost import Pool

from src.features.schema import AREA_FEATURES, CATEGORICAL, FEATURES

FRIENDLY_LABELS = {
    "area_sqft": "Size of the property", "log_area": "Size of the property", "room_density": "Size of the property",
    "bedrooms": "Number of rooms", "bathrooms": "Number of rooms", "bath_per_bed": "Number of rooms",
    "balconies": "Balconies", "floor": "Floor", "total_floors": "Floor", "floor_ratio": "Floor",
    "furnish_items": "Furnishing", "feature_count": "Amenities", "open_sides": "Open sides of the plot",
    "has_servant_room": "Extra rooms", "has_study_room": "Extra rooms", "has_pooja_room": "Extra rooms",
    "has_store_room": "Extra rooms", "city": "City", "property_type": "Type of property", "sector": "Location",
    "society": "Society / project", "area_kind": "How the area is measured", "age": "Age of the property",
    "facing": "Facing direction",
    **{f: "Nearby landmarks" for f in AREA_FEATURES},
}


def _linear_phi(model, X: pd.DataFrame) -> pd.DataFrame:
    prep, reg = model.named_steps["prep"], model.named_steps["model"].regressor_
    Xt = prep.transform(X)
    names = prep.get_feature_names_out()
    contrib = Xt * reg.coef_  # numerics are centred by the scaler; one-hot baselines are ignored (approximation)
    owner = []
    for n in names:
        raw = n.split("__", 1)[1]
        raw = raw.replace("missingindicator_", "")
        match = next((c for c in CATEGORICAL if raw.startswith(c + "_")), raw)
        owner.append(match)
    frame = pd.DataFrame(contrib, columns=owner, index=X.index)
    return frame.T.groupby(level=0).sum().T.reindex(columns=FEATURES, fill_value=0.0)


def _phi(model, X: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contribution to log(1 + price), one row per input row, columns = FEATURES."""
    prep, reg = model.named_steps["prep"], model.named_steps["model"].regressor_
    name = type(reg).__name__
    if name == "Ridge":
        return _linear_phi(model, X)
    Xt = prep.transform(X)
    if "CatBoost" in name:
        pool = Pool(Xt, cat_features=CATEGORICAL)
        values = reg.get_feature_importance(pool, type="ShapValues")[:, :-1]
    else:
        values = shap.TreeExplainer(reg).shap_values(Xt)
    return pd.DataFrame(np.asarray(values), columns=FEATURES, index=X.index)


def _by_label(phi_row: pd.Series) -> pd.Series:
    return phi_row.groupby(lambda f: FRIENDLY_LABELS[f]).sum()


def top_drivers(model, row: pd.DataFrame, n: int = 4) -> list[dict]:
    """The `n` strongest reasons behind the estimate for one property, grouped under friendly names."""
    price = float(model.predict(row)[0])
    grouped = _by_label(_phi(model, row).iloc[0])
    out = []
    for label, phi in grouped.reindex(grouped.abs().sort_values(ascending=False).index).head(n).items():
        effect = (price + 1.0) * (1.0 - float(np.exp(-phi)))
        out.append({"feature": next(f for f in FEATURES if FRIENDLY_LABELS[f] == label), "label": label,
                    "effect_cr": float(effect), "direction": "up" if effect > 0 else "down"})
    return out


def global_importance(model, X_sample: pd.DataFrame) -> pd.DataFrame:
    """Which factors matter most overall: mean |SHAP| per friendly factor."""
    phi = _phi(model, X_sample).abs().mean()
    grouped = phi.groupby(lambda f: FRIENDLY_LABELS[f]).sum().sort_values(ascending=False)
    return pd.DataFrame({"feature": [next(f for f in FEATURES if FRIENDLY_LABELS[f] == lab) for lab in grouped.index],
                         "label": grouped.index, "importance": grouped.to_numpy()})
