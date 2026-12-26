import subprocess
import sys
from pathlib import Path

import pandas as pd

from conftest import make_fake_frame
from healthqa.data import COLUMNS, load_data

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "prepare_data.py"


def test_prepare_converts_and_cleans(tmp_path):
    raw = make_fake_frame()
    raw = raw.rename(columns={"Population_Millions": "Populaion_Millions", "Region": "region"})
    raw.loc[0, "Life_Expectancy"] = None
    raw["Extra"] = 1
    csv = tmp_path / "FAKE.csv"
    out = tmp_path / "FAKE.parquet"
    raw.to_csv(csv, index=False)
    res = subprocess.run([sys.executable, str(SCRIPT), "--csv", str(csv), "--out", str(out)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "1 dropped" in res.stdout and "parquet" in res.stdout
    df = load_data(out)
    assert list(df.columns) == COLUMNS
    assert len(df) == len(raw) - 1
    assert str(df["Year"].dtype) == "int16"
    assert str(df["Life_Expectancy"].dtype) == "float32"


def test_prepare_reports_missing_columns(tmp_path):
    csv = tmp_path / "bad.csv"
    pd.DataFrame({"Country": ["India"], "Year": [2020]}).to_csv(csv, index=False)
    res = subprocess.run([sys.executable, str(SCRIPT), "--csv", str(csv), "--out", str(tmp_path / "x.parquet")],
                         capture_output=True, text=True)
    assert res.returncode == 1
    assert "Missing columns" in res.stderr and "Life_Expectancy" in res.stderr


def test_prepare_aggregate(tmp_path):
    csv = tmp_path / "FAKE.csv"
    out = tmp_path / "FAKE.parquet"
    make_fake_frame().to_csv(csv, index=False)
    res = subprocess.run([sys.executable, str(SCRIPT), "--csv", str(csv), "--out", str(out), "--aggregate"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    df = load_data(out)
    assert len(df) == len(make_fake_frame()) // 2  # two fake records per country-year
    assert "Aggregated to" in res.stdout
