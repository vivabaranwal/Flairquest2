"""Shared fixtures.

FAKE TEST DATA: every number below is synthetic, made up for the tests from
simple formulas. It is not the real Global Health Statistics dataset, it is
never written to data/, and the app never reads it outside the tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from healthqa.data import clean  # noqa: E402

# Synthetic per-country settings: (region, life base, life slope, vaccination base)
FAKE_COUNTRIES = {
    "India": ("Asia", 60.0, 0.5, 70.0),
    "Japan": ("Asia", 82.0, 0.1, 90.0),
    "Nigeria": ("Africa", 52.0, 0.3, 50.0),
    "United Kingdom": ("Europe", 79.0, 0.2, 85.0),
    "Brazil": ("South America", 70.0, 0.25, 75.0),
    "United States": ("North America", 77.0, 0.05, 80.0),
    "South Africa": ("Africa", 58.0, 0.4, 65.0),
}
YEARS = range(2010, 2025)


def make_fake_frame() -> pd.DataFrame:
    """Two records per country and year, at +0.5 and -0.5 around a formula,
    so yearly means equal the formula exactly."""
    rows = []
    for i, (country, (region, life0, slope, vacc0)) in enumerate(FAKE_COUNTRIES.items()):
        for year in YEARS:
            t = year - 2010
            for d in (0.5, -0.5):
                rows.append({
                    "Country": country,
                    "Year": year,
                    "Life_Expectancy": life0 + slope * t + d,
                    "Infant_Mortality": 40.0 - 2 * i - 0.5 * t + d,
                    "Health_Expenditure_Per_Capita": 1000.0 * (i + 1) + 10 * t + d,
                    "Disease_Rate": 120.0 - vacc0 + d,
                    "Vaccination_Coverage": vacc0 + d,
                    "Population_Millions": 50.0 * (i + 1) + d,
                    "GDP_Per_Capita": 5000.0 * (i + 1) + d,
                    "Region": region,
                })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def fake_df() -> pd.DataFrame:
    return clean(make_fake_frame())


@pytest.fixture(scope="session")
def countries(fake_df):
    return sorted(map(str, fake_df["Country"].unique()))


@pytest.fixture(scope="session")
def regions(fake_df):
    return sorted(map(str, fake_df["Region"].unique()))


@pytest.fixture
def fake_parquet(tmp_path, fake_df) -> Path:
    path = tmp_path / "FAKE_test_health.parquet"
    fake_df.to_parquet(path, index=False)
    return path
