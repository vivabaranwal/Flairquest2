import pytest

from healthqa.facts import build_facts
from healthqa.parse import parse_question


def facts_for(q, df, countries, regions):
    return build_facts(df, parse_question(q, countries, regions))


def test_value(fake_df, countries, regions):
    f = facts_for("What was India's life expectancy in 2015?", fake_df, countries, regions)
    assert f.ok and f.intent == "value"
    # 60 + 0.5 * 5 = 62.5, two records at +-0.5
    assert "62.5 years" in f.passage
    assert "India: 62.5 years in 2015" == f.answer
    assert len(f.rows) == 2
    assert set(f.rows["Country"].astype(str)) == {"India"}
    assert set(f.rows["Year"]) == {2015}


def test_value_missing_year(fake_df, countries, regions):
    f = facts_for("What was India's life expectancy in 1999?", fake_df, countries, regions)
    assert not f.ok
    assert "2010 to 2024" in f.message


def test_highest(fake_df, countries, regions):
    f = facts_for("Which country had the highest vaccination coverage in 2020?", fake_df, countries, regions)
    assert f.ok and f.intent == "highest"
    assert f.answer.startswith("Japan (90.0%)")
    assert f.ranking.iloc[0]["Country"] == "Japan"
    assert f.ranking.iloc[1]["Country"] == "United Kingdom"
    assert list(f.ranking["Rank"]) == list(range(1, 8))
    assert len(f.rows) == 14  # 7 countries x 2 records


def test_lowest_latest_year(fake_df, countries, regions):
    f = facts_for("Which country had the lowest life expectancy in the latest year?", fake_df, countries, regions)
    assert f.ok and f.intent == "lowest"
    assert f.period == "in 2024"
    assert f.ranking.iloc[0]["Country"] == "Nigeria"  # 52 + 0.3 * 14 = 56.2
    assert "56.2 years" in f.passage


def test_highest_in_region(fake_df, countries, regions):
    f = facts_for("Which country in Africa had the highest life expectancy in 2010?", fake_df, countries, regions)
    assert f.ok
    assert set(f.ranking["Country"]) == {"Nigeria", "South Africa"}
    assert f.ranking.iloc[0]["Country"] == "South Africa"


def test_compare(fake_df, countries, regions):
    f = facts_for("Compare life expectancy in India and Japan in 2010", fake_df, countries, regions)
    assert f.ok and f.intent == "compare"
    assert "India's life expectancy was 60.0 years" in f.passage
    assert "Japan's life expectancy was 82.0 years" in f.passage
    assert "Japan is higher by 22.0 years" in f.answer


def test_trend(fake_df, countries, regions):
    f = facts_for("How did India's life expectancy change between 2010 and 2020?", fake_df, countries, regions)
    assert f.ok and f.intent == "trend"
    row = f.ranking.iloc[0]
    assert row["Slope per year"] == pytest.approx(0.5, abs=1e-3)
    assert row["R²"] == pytest.approx(1.0, abs=1e-3)
    assert "rose by about 0.50 per year" in f.passage
    assert f.rows["Year"].min() == 2010 and f.rows["Year"].max() == 2020


def test_no_metric(fake_df, countries, regions):
    f = facts_for("Tell me about India in 2015", fake_df, countries, regions)
    assert not f.ok
    assert "which measure" in f.message
