"""Compute answers with pandas and write them as short sentences.

The sentences form the passage that DistilBERT reads. Every number in the
passage comes from the dataset rows returned in Facts.rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from scipy.stats import linregress

from .data import METRICS
from .parse import ParsedQuestion

EXAMPLE_QUESTIONS = [
    "Which country had the highest vaccination coverage in 2020?",
    "What was India's life expectancy in 2015?",
    "Compare infant mortality in Nigeria and Japan in 2018",
    "How did Brazil's disease rate change between 2010 and 2020?",
    "Which country had the lowest life expectancy in the latest year?",
]


@dataclass
class Facts:
    ok: bool
    intent: str | None = None
    metric: str | None = None
    sentences: list[str] = field(default_factory=list)
    answer: str = ""
    rows: pd.DataFrame | None = None
    ranking: pd.DataFrame | None = None
    message: str = ""
    period: str = ""

    @property
    def passage(self) -> str:
        return " ".join(self.sentences)


def _possessive(name: str) -> str:
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def _records(n: int) -> str:
    return "1 record" if n == 1 else f"{n} records"


def _not_understood(parsed: ParsedQuestion, reason: str) -> Facts:
    return Facts(
        ok=False,
        intent=parsed.intent,
        metric=parsed.metric,
        message=(
            f"{reason} What I understood: {parsed.describe()}. "
            "I only answer from the dataset, so try one of the example questions."
        ),
    )


def _year_window(parsed: ParsedQuestion, available: pd.Series) -> tuple[int, int, str]:
    """Pick the years to use: the asked year or range, else the latest year."""
    lo_avail, hi_avail = int(available.min()), int(available.max())
    if parsed.year_from is not None or parsed.year_to is not None:
        lo = parsed.year_from if parsed.year_from is not None else lo_avail
        hi = parsed.year_to if parsed.year_to is not None else hi_avail
        if lo > hi:
            lo, hi = hi, lo
    else:
        lo = hi = hi_avail
    label = f"in {lo}" if lo == hi else f"from {lo} to {hi}"
    return lo, hi, label


def _raw_rows(df: pd.DataFrame, metric: str, countries, regions, lo: int, hi: int) -> pd.DataFrame:
    mask = df["Year"].between(lo, hi)
    if countries:
        mask &= df["Country"].isin(countries)
    if regions:
        mask &= df["Region"].isin(regions)
    cols = ["Country", "Year", "Region", metric]
    return df.loc[mask, cols].sort_values(["Country", "Year"]).reset_index(drop=True)


def _per_country(rows: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean per country over the rows (one year, or the mean over a range)."""
    g = rows.groupby("Country", observed=True)[metric]
    out = pd.DataFrame({"value": g.mean(), "records": g.size()}).reset_index()
    out["Country"] = out["Country"].astype(str)
    return out


def build_facts(df: pd.DataFrame, parsed: ParsedQuestion) -> Facts:
    if parsed.metric is None:
        labels = ", ".join(m.label for m in METRICS.values())
        return _not_understood(parsed, f"I could not tell which measure you mean ({labels}).")
    if parsed.intent is None:
        return _not_understood(
            parsed,
            "I could not tell what to compute. Name a country, or ask for the highest, "
            "lowest, a comparison or a trend.",
        )
    builders = {
        "value": _value,
        "highest": _ranking,
        "lowest": _ranking,
        "compare": _compare,
        "trend": _trend,
    }
    return builders[parsed.intent](df, parsed)


def _value(df: pd.DataFrame, parsed: ParsedQuestion) -> Facts:
    metric = METRICS[parsed.metric]
    sentences, answers, frames = [], [], []
    for country in parsed.countries:
        country_rows = df[df["Country"] == country]
        if country_rows.empty:
            return _not_understood(parsed, f"There are no records for {country}.")
        lo, hi, label = _year_window(parsed, country_rows["Year"])
        rows = _raw_rows(df, metric.column, [country], parsed.regions, lo, hi)
        if rows.empty:
            years = country_rows["Year"]
            return _not_understood(
                parsed,
                f"There are no records for {country} {label}; the data covers "
                f"{int(years.min())} to {int(years.max())}.",
            )
        value = float(rows[metric.column].mean())
        what = "was" if lo == hi else "averaged"
        sentences.append(
            f"{label.capitalize()}, {_possessive(country)} {metric.label} {what} "
            f"{metric.fmt(value)} (average of {_records(len(rows))})."
        )
        answers.append(f"{country}: {metric.fmt(value)} {label}")
        frames.append(rows)
    return Facts(
        ok=True, intent="value", metric=metric.column, sentences=sentences,
        answer="; ".join(answers), rows=pd.concat(frames, ignore_index=True),
        period=label,
    )


def _ranking(df: pd.DataFrame, parsed: ParsedQuestion) -> Facts:
    metric = METRICS[parsed.metric]
    pool = df
    if parsed.countries:
        pool = pool[pool["Country"].isin(parsed.countries)]
    if parsed.regions:
        pool = pool[pool["Region"].isin(parsed.regions)]
    if pool.empty:
        return _not_understood(parsed, "No rows match those countries or regions.")
    lo, hi, label = _year_window(parsed, pool["Year"])
    rows = _raw_rows(df, metric.column, parsed.countries, parsed.regions, lo, hi)
    if rows.empty:
        return _not_understood(
            parsed,
            f"There are no records {label}; the data covers "
            f"{int(pool['Year'].min())} to {int(pool['Year'].max())}.",
        )
    highest = parsed.intent == "highest"
    table = _per_country(rows, metric.column).sort_values(
        ["value", "Country"], ascending=[not highest, True]
    ).reset_index(drop=True)
    table.insert(0, "Rank", range(1, len(table) + 1))

    word = "highest" if highest else "lowest"
    scope = ""
    if parsed.regions:
        scope = " in " + " and ".join(parsed.regions)
    leader = table.iloc[0]
    sentences = [
        f"{label.capitalize()}, {leader['Country']} had the {word} average {metric.label}"
        f"{scope}, at {metric.fmt(leader['value'])}."
    ]
    if len(table) > 1:
        runners = [f"{r['Country']} ({metric.fmt(r['value'])})" for _, r in table.iloc[1:3].iterrows()]
        sentences.append("It was followed by " + " and ".join(runners) + ".")
        if table.iloc[1]["value"] == leader["value"]:
            sentences.append(f"{leader['Country']} and {table.iloc[1]['Country']} are tied.")
    sentences.append(f"{len(table)} countries had records {label}.")
    answer = f"{leader['Country']} ({metric.fmt(leader['value'])}) had the {word} {metric.label} {label}"
    ranking = table.rename(columns={"value": f"{metric.column} (mean)", "records": "Records"})
    return Facts(
        ok=True, intent=parsed.intent, metric=metric.column, sentences=sentences,
        answer=answer, rows=rows, ranking=ranking, period=label,
    )


def _compare(df: pd.DataFrame, parsed: ParsedQuestion) -> Facts:
    metric = METRICS[parsed.metric]
    countries = parsed.countries
    pool = df[df["Country"].isin(countries)]
    present = set(pool["Country"].astype(str))
    absent = [c for c in countries if c not in present]
    if absent:
        return _not_understood(parsed, "There are no records for " + ", ".join(absent) + ".")
    if parsed.year_from is None and parsed.year_to is None:
        # Latest year that every country has.
        common = None
        for c in countries:
            years = set(pool.loc[pool["Country"] == c, "Year"].tolist())
            common = years if common is None else common & years
        if not common:
            return _not_understood(parsed, "Those countries have no year in common.")
        lo = hi = max(common)
        label = f"in {lo}"
    else:
        lo, hi, label = _year_window(parsed, pool["Year"])
    rows = _raw_rows(df, metric.column, countries, parsed.regions, lo, hi)
    table = _per_country(rows, metric.column)
    missing = [c for c in countries if c not in set(table["Country"])]
    if missing:
        return _not_understood(parsed, f"There are no records {label} for " + ", ".join(missing) + ".")
    table = table.set_index("Country").loc[countries].reset_index()
    sentences = [
        f"{label.capitalize()}, {_possessive(r['Country'])} {metric.label} was "
        f"{metric.fmt(r['value'])}."
        for _, r in table.iterrows()
    ]
    ordered = table.sort_values("value", ascending=False).reset_index(drop=True)
    top, bottom = ordered.iloc[0], ordered.iloc[-1]
    diff = float(top["value"] - bottom["value"])
    if diff == 0:
        sentences.append(f"They had the same {metric.label}.")
        answer = f"Same {metric.label} {label}: {metric.fmt(top['value'])}"
    else:
        sentences.append(
            f"{top['Country']} had the highest {metric.label}, "
            f"{metric.fmt(diff)} more than {bottom['Country']}."
        )
        answer = (
            ", ".join(f"{r['Country']} {metric.fmt(r['value'])}" for _, r in table.iterrows())
            + f" {label}; {top['Country']} is higher by {metric.fmt(diff)}"
        )
    ranking = ordered.rename(columns={"value": f"{metric.column} (mean)", "records": "Records"})
    ranking.insert(0, "Rank", range(1, len(ranking) + 1))
    return Facts(
        ok=True, intent="compare", metric=metric.column, sentences=sentences,
        answer=answer, rows=rows, ranking=ranking, period=label,
    )


def trend_stats(means: pd.DataFrame, metric: str) -> dict | None:
    """Linear trend of yearly means (the notebook's linregress)."""
    means = means.sort_values("Year")
    if means["Year"].nunique() < 2:
        return None
    fit = linregress(means["Year"].astype(float), means[metric].astype(float))
    return {
        "slope": float(fit.slope),
        "r2": float(fit.rvalue ** 2),
        "p": float(fit.pvalue),
        "first_year": int(means["Year"].iloc[0]),
        "last_year": int(means["Year"].iloc[-1]),
        "first": float(means[metric].iloc[0]),
        "last": float(means[metric].iloc[-1]),
        "years": int(means["Year"].nunique()),
    }


def _trend(df: pd.DataFrame, parsed: ParsedQuestion) -> Facts:
    metric = METRICS[parsed.metric]
    pool = df[df["Country"].isin(parsed.countries)]
    if pool.empty:
        return _not_understood(parsed, "There are no records for those countries.")
    lo = parsed.year_from if parsed.year_from is not None else int(pool["Year"].min())
    hi = parsed.year_to if parsed.year_to is not None else int(pool["Year"].max())
    if parsed.year_from is not None and parsed.year_from == parsed.year_to:
        lo, hi = int(pool["Year"].min()), int(pool["Year"].max())
    rows = _raw_rows(df, metric.column, parsed.countries, parsed.regions, lo, hi)
    means = (
        rows.groupby(["Country", "Year"], observed=True)[metric.column].mean().reset_index()
    )
    means["Country"] = means["Country"].astype(str)
    sentences, answers, stats_rows = [], [], []
    for country in parsed.countries:
        st = trend_stats(means[means["Country"] == country], metric.column)
        if st is None:
            return _not_understood(
                parsed, f"{country} needs records in at least two years from {lo} to {hi}."
            )
        slope = st["slope"]
        if abs(slope) < 1e-9:
            verb = "stayed about the same"
        else:
            verb = ("rose" if slope > 0 else "fell") + f" by about {abs(slope):.2f} per year"
        sentences.append(
            f"From {st['first_year']} to {st['last_year']}, {_possessive(country)} {metric.label} "
            f"{verb}, from {metric.fmt(st['first'])} in {st['first_year']} to "
            f"{metric.fmt(st['last'])} in {st['last_year']} (R squared {st['r2']:.2f})."
        )
        answers.append(f"{country}: {slope:+.2f} per year ({st['first_year']}-{st['last_year']})")
        stats_rows.append({
            "Country": country, "Slope per year": round(slope, 4), "R²": round(st["r2"], 3),
            "p-value": round(st["p"], 4), "Years": st["years"],
            "First": round(st["first"], 2), "Last": round(st["last"], 2),
        })
    return Facts(
        ok=True, intent="trend", metric=metric.column, sentences=sentences,
        answer="; ".join(answers), rows=rows, ranking=pd.DataFrame(stats_rows),
        period=f"from {lo} to {hi}",
    )
