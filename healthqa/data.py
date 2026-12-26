"""Loading and cleaning the Global Health Statistics dataset.

The app reads a parquet file made by scripts/prepare_data.py from the CSV
used in the notebook. Columns are the ones the notebook prints with
``df.columns``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PARQUET = REPO_ROOT / "data" / "global_health.parquet"
DEFAULT_CSV = REPO_ROOT / "data" / "Global_Health_Statistics.csv"

TEXT_COLUMNS = ["Country", "Region"]
NUMERIC_COLUMNS = [
    "Life_Expectancy",
    "Infant_Mortality",
    "Health_Expenditure_Per_Capita",
    "Disease_Rate",
    "Vaccination_Coverage",
    "Population_Millions",
    "GDP_Per_Capita",
]
COLUMNS = ["Country", "Year", *NUMERIC_COLUMNS, "Region"]

# Other spellings seen for the same columns (the notebook's prompt text has
# the typo "Populaion_Millions").
COLUMN_ALIASES = {
    "populaion_millions": "Population_Millions",
    "population": "Population_Millions",
    "health_expenditure": "Health_Expenditure_Per_Capita",
    "gdp": "GDP_Per_Capita",
}

DEFAULT_COUNTRIES = ["India", "Nigeria", "United Kingdom", "Japan", "Brazil"]


@dataclass(frozen=True)
class Metric:
    column: str
    label: str
    unit: str
    aliases: tuple[str, ...]

    def fmt(self, value: float) -> str:
        if self.unit == "%":
            return f"{value:.1f}%"
        if self.unit == "$":
            return f"${value:,.2f}"
        if self.unit:
            return f"{value:,.1f} {self.unit}"
        return f"{value:,.1f}"


METRICS: dict[str, Metric] = {
    "Life_Expectancy": Metric(
        "Life_Expectancy", "life expectancy", "years",
        ("life expectancy", "lifespan", "life span", "longevity", "live longest", "life"),
    ),
    "Infant_Mortality": Metric(
        "Infant_Mortality", "infant mortality", "per 1,000 births",
        ("infant mortality", "child mortality", "baby deaths", "infant deaths", "mortality"),
    ),
    "Health_Expenditure_Per_Capita": Metric(
        "Health_Expenditure_Per_Capita", "health expenditure per capita", "$",
        ("health expenditure", "health spending", "healthcare spending", "spending on health",
         "health budget", "expenditure", "spending", "spend"),
    ),
    "Disease_Rate": Metric(
        "Disease_Rate", "disease rate", "",
        ("disease rate", "disease", "illness", "sickness", "disease incidence"),
    ),
    "Vaccination_Coverage": Metric(
        "Vaccination_Coverage", "vaccination coverage", "%",
        ("vaccination coverage", "vaccination rate", "vaccination", "vaccine", "vaccinated",
         "immunization", "immunisation", "coverage"),
    ),
    "Population_Millions": Metric(
        "Population_Millions", "population", "million",
        ("population", "people", "inhabitants", "populous"),
    ),
    "GDP_Per_Capita": Metric(
        "GDP_Per_Capita", "GDP per capita", "$",
        ("gdp per capita", "gdp", "income", "wealth", "richest", "poorest", "economy"),
    ),
}


class DatasetMissing(FileNotFoundError):
    """The parquet file has not been added to the repo yet."""


class DatasetInvalid(ValueError):
    """The data does not have the columns the app needs."""


def data_path() -> Path:
    """Where the app looks for the parquet (HEALTH_DATA_PATH overrides)."""
    override = os.environ.get("HEALTH_DATA_PATH", "").strip()
    return Path(override) if override else DEFAULT_PARQUET


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map header spelling variations (case, spaces, known typos) to COLUMNS."""
    wanted = {c.lower(): c for c in COLUMNS}
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        if key in wanted:
            rename[col] = wanted[key]
        elif key in COLUMN_ALIASES:
            rename[col] = COLUMN_ALIASES[key]
    return df.rename(columns=rename)


def missing_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in COLUMNS if c not in df.columns]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the way the notebook does (dropna), plus explicit compact dtypes."""
    df = normalise_columns(df)
    missing = missing_columns(df)
    if missing:
        raise DatasetInvalid(
            "The dataset is missing these columns: " + ", ".join(missing)
            + ". Found: " + ", ".join(map(str, df.columns))
        )
    df = df[COLUMNS].copy()
    for col in TEXT_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
        df.loc[df[col] == "", col] = pd.NA
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    df["Year"] = df["Year"].round().astype("int16")
    for col in NUMERIC_COLUMNS:
        df[col] = df[col].astype("float32")
    for col in TEXT_COLUMNS:
        df[col] = df[col].astype("category")
    return df


def load_data(path: Path | str | None = None) -> pd.DataFrame:
    """Read only the needed columns from the parquet."""
    path = Path(path) if path is not None else data_path()
    if not path.exists():
        raise DatasetMissing(str(path))
    df = pd.read_parquet(path, columns=COLUMNS)
    # The parquet is written by clean(); re-applying it is cheap and keeps
    # dtypes right if the file was made some other way.
    return clean(df)


def country_year_means(df: pd.DataFrame) -> pd.DataFrame:
    """Average every metric per country and year, as the notebook does.

    The dataset can hold several records for one country and year.
    """
    grouped = df.groupby(["Country", "Year"], observed=True)
    means = grouped[NUMERIC_COLUMNS].mean()
    means["Records"] = grouped.size()
    means = means.reset_index()
    means["Country"] = means["Country"].astype(str)
    return means


def filter_rows(
    df: pd.DataFrame,
    countries: list[str] | None = None,
    years: tuple[int, int] | None = None,
    regions: list[str] | None = None,
) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    if countries:
        mask &= df["Country"].isin(countries)
    if years:
        mask &= df["Year"].between(years[0], years[1])
    if regions:
        mask &= df["Region"].isin(regions)
    return df[mask]
