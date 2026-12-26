"""Analysis behind the Explore tab, kept free of Streamlit so it can be tested."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import linregress, zscore

from .facts import trend_stats


def regression(rows: pd.DataFrame, x: str, y: str) -> dict | None:
    """Least-squares line of y on x with Pearson r and its p-value."""
    data = rows[[x, y]].dropna()
    if len(data) < 3 or data[x].nunique() < 2 or data[y].nunique() < 2:
        return None
    fit = linregress(data[x].astype(float), data[y].astype(float))
    return {
        "slope": float(fit.slope),
        "intercept": float(fit.intercept),
        "r": float(fit.rvalue),
        "p": float(fit.pvalue),
        "n": int(len(data)),
    }


def slope_table(means: pd.DataFrame, metric: str, countries: list[str]) -> pd.DataFrame:
    """Per-country linear trend of yearly means (notebook cell 'Slope, R²')."""
    out = []
    for country in countries:
        st = trend_stats(means[means["Country"] == country], metric)
        if st is None:
            continue
        out.append({
            "Country": country,
            "Slope per year": round(st["slope"], 3),
            "R²": round(st["r2"], 3),
            "p-value": round(st["p"], 4),
            "Years": st["years"],
            "From": st["first_year"],
            "To": st["last_year"],
        })
    return pd.DataFrame(out, columns=["Country", "Slope per year", "R²", "p-value", "Years", "From", "To"])


def outliers(rows: pd.DataFrame, metric: str, threshold: float = 2.0) -> pd.DataFrame:
    """Rows whose value is more than `threshold` standard deviations from the
    mean of their year (notebook: groupby('Year').transform(zscore))."""
    if rows.empty:
        return pd.DataFrame(columns=["Country", "Year", "Region", metric, "Z"])
    z = rows.groupby("Year", observed=True)[metric].transform(
        lambda s: pd.Series(zscore(s.astype(float)), index=s.index) if len(s) > 1 else np.nan
    )
    out = rows.assign(Z=z.round(2))
    out = out[out["Z"].abs() > threshold]
    cols = ["Country", "Year", "Region", metric, "Z"]
    return out[cols].sort_values("Z", key=lambda s: -s.abs()).reset_index(drop=True)
