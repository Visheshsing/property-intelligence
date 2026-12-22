"""Data-quality checks (missing values, outliers, group differences). They describe the data; they never drop rows."""
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    n = max(len(df), 1)
    out = pd.DataFrame({"column": df.columns, "missing": df.isna().sum().to_numpy()})
    out["pct"] = (out["missing"] / n * 100).round(2)
    return out.sort_values("pct", ascending=False).reset_index(drop=True)


def iqr_outliers(s: pd.Series, k: float = 1.5) -> pd.Series:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)


def zscore_outliers(s: pd.Series, threshold: float = 3.0) -> pd.Series:
    sd = s.std()
    if not sd or pd.isna(sd):
        return pd.Series(False, index=s.index)
    return ((s - s.mean()) / sd).abs() > threshold


def isolation_outliers(df: pd.DataFrame, columns: list[str], contamination: float = 0.02, seed: int = 42) -> pd.Series:
    data = df[columns].apply(pd.to_numeric, errors="coerce")
    data = data.fillna(data.median())
    flags = IsolationForest(contamination=contamination, random_state=seed).fit_predict(data) == -1
    return pd.Series(flags, index=df.index)


def group_difference(df: pd.DataFrame, value: str, group: str) -> dict | None:
    """Do the groups differ in `value`? Mann-Whitney for two groups, Kruskal-Wallis for more; None if < 2 groups."""
    samples = [g[value].dropna().to_numpy() for _, g in df.groupby(group) if g[value].notna().sum() > 0]
    if len(samples) < 2:
        return None
    if len(samples) == 2:
        res, name = stats.mannwhitneyu(*samples), "mannwhitneyu"
    else:
        res, name = stats.kruskal(*samples), "kruskal"
    return {"test": name, "statistic": float(res.statistic), "p_value": float(res.pvalue)}


def build_report(df: pd.DataFrame) -> dict:
    price = df["price_cr"]
    numeric = [c for c in ("price_cr", "area_sqft", "bedrooms") if c in df]
    return {
        "rows": int(len(df)),
        "missing": missing_report(df).to_dict("records"),
        "outliers_price_cr": {"iqr": int(iqr_outliers(price).sum()), "zscore": int(zscore_outliers(price).sum()),
                              "isolation": int(isolation_outliers(df, numeric).sum())},
        "flat_vs_house": group_difference(df[df["property_type"].isin(["flat", "house"])], "price_per_sqft",
                                          "property_type"),
    }
