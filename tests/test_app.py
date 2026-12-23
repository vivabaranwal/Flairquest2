"""Run the Streamlit script headless with AppTest (QA model turned off)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def plain(s):
    """Drop the Markdown escapes the app adds."""
    return s.replace("\\", "")


APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    monkeypatch.setenv("QA_DISABLE", "1")


def run_app(monkeypatch, path):
    monkeypatch.setenv("HEALTH_DATA_PATH", str(path))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def test_missing_dataset_message(monkeypatch, tmp_path):
    at = run_app(monkeypatch, tmp_path / "nothing.parquet")
    assert not at.exception
    assert any("Dataset not added yet" in plain(w.value) for w in at.warning)


def test_explore_and_ask(monkeypatch, fake_parquet):
    at = run_app(monkeypatch, fake_parquet)
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    ms = at.multiselect[0]
    assert ms.value == ["India", "Nigeria", "United Kingdom", "Japan", "Brazil"]
    ms.set_value(["India", "Japan"]).run()
    assert not at.exception and not at.error
    assert len(at.get("plotly_chart")) == 4

    at.text_input(key="question").set_value("What was India's life expectancy in 2015?").run()
    assert not at.exception and not at.error
    assert any("62.5 years" in plain(s.value) for s in at.success)
    assert any("pandas only" in plain(i.value) for i in at.info)


def test_example_button_answers_from_data(monkeypatch, fake_parquet):
    at = run_app(monkeypatch, fake_parquet)
    at.button(key="example_0").click().run()
    assert not at.exception
    assert any("Japan" in plain(s.value) for s in at.success)
    assert len(at.dataframe) >= 2  # ranking and rows used
