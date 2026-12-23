import pytest

from healthqa.parse import parse_question

CASES = [
    ("Which country had the highest vaccination coverage in 2020?",
     dict(countries=[], metric="Vaccination_Coverage", intent="highest", year_from=2020, year_to=2020)),
    ("What was India's life expectancy in 2015?",
     dict(countries=["India"], metric="Life_Expectancy", intent="value", year_from=2015, year_to=2015)),
    ("Compare infant mortality in Nigeria and Japan in 2018",
     dict(countries=["Nigeria", "Japan"], metric="Infant_Mortality", intent="compare", year_from=2018)),
    ("How did Brazil's disease rate change between 2010 and 2020?",
     dict(countries=["Brazil"], metric="Disease_Rate", intent="trend", year_from=2010, year_to=2020)),
    ("Which country had the lowest life expectancy in the latest year?",
     dict(countries=[], metric="Life_Expectancy", intent="lowest", latest=True, year_from=None)),
    ("what was the vacination rate in japn in 2019",
     dict(countries=["Japan"], metric="Vaccination_Coverage", intent="value", year_from=2019)),
    ("UK vs USA GDP per capita",
     dict(countries=["United Kingdom", "United States"], metric="GDP_Per_Capita", intent="compare")),
    ("Which country in Africa spends the most on health?",
     dict(countries=[], regions=["Africa"], metric="Health_Expenditure_Per_Capita", intent="highest")),
    ("Which country had the best infant mortality in 2016?",
     dict(metric="Infant_Mortality", intent="lowest", year_from=2016)),
    ("Life expectancy trend for South Africa since 2015",
     dict(countries=["South Africa"], regions=[], metric="Life_Expectancy", intent="trend",
          year_from=2015, year_to=None)),
]


@pytest.mark.parametrize("question,expected", CASES, ids=[c[0][:40] for c in CASES])
def test_parse_examples(question, expected, countries, regions):
    parsed = parse_question(question, countries, regions)
    for key, value in expected.items():
        assert getattr(parsed, key) == value, (key, parsed)


def test_unknown_question_has_no_intent(countries, regions):
    parsed = parse_question("What is the meaning of life?", countries, regions)
    assert parsed.intent is None
    assert "countries: none" in parsed.describe()


def test_lowercase_us_in_sentence_is_not_a_country(countries, regions):
    parsed = parse_question("tell us the highest life expectancy in 2020", countries, regions)
    assert parsed.countries == []
