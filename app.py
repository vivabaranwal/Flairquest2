"""Global Health Q&A: a Streamlit app over the Global Health Statistics data.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import logging
import re
import uuid

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from healthqa.ask import ask
from healthqa.data import (
    DEFAULT_COUNTRIES,
    METRICS,
    DatasetInvalid,
    DatasetMissing,
    country_year_means,
    data_path,
    filter_rows,
    load_data,
)
from healthqa.explore import outliers, regression, slope_table
from healthqa.facts import EXAMPLE_QUESTIONS
from healthqa.limits import MAX_QUESTION_CHARS, RateLimiter, rate_limit_per_minute
from healthqa.qa import load_qa, model_name

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")

st.set_page_config(page_title="Global Health Q&A", layout="wide")

MAX_ROWS_SHOWN = 2000

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")


def esc(text: str) -> str:
    """Escape Markdown/HTML so user text and model output render as plain text."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


@st.cache_resource(show_spinner="Loading the dataset...")
def get_data(path: str) -> pd.DataFrame:
    return load_data(path)


@st.cache_resource(show_spinner=False)
def get_means(path: str) -> pd.DataFrame:
    return country_year_means(get_data(path))


@st.cache_resource(show_spinner="Loading the DistilBERT model (only on the first question)...")
def get_qa():
    return load_qa()


@st.cache_resource
def get_limiters() -> tuple[RateLimiter, RateLimiter]:
    per_minute = rate_limit_per_minute()
    # Per browser session, and a looser one per client IP (several sessions
    # can share one IP, for example a school network).
    return RateLimiter(per_minute), RateLimiter(per_minute * 5)


def client_ip() -> str | None:
    try:
        forwarded = st.context.headers.get("X-Forwarded-For", "")
        if forwarded:
            return forwarded.split(",")[0].strip()[:64] or None
        return st.context.ip_address
    except Exception:
        return None


def check_rate_limit() -> tuple[bool, int]:
    session_limiter, ip_limiter = get_limiters()
    sid = st.session_state.setdefault("_sid", uuid.uuid4().hex)
    ok, wait = session_limiter.hit("session:" + sid)
    if not ok:
        return False, wait
    ip = client_ip()
    if ip:
        return ip_limiter.hit("ip:" + ip)
    return True, 0


def show_missing_dataset(path) -> None:
    st.title("Global Health Q&A")
    st.warning("Dataset not added yet.")
    st.markdown(
        f"""
The app reads `{esc(path.name)}` from the `data/` folder, and that file is not there yet.

To add it:
1. Put the Global Health Statistics CSV at `data/Global_Health_Statistics.csv`.
2. Run `python scripts/prepare_data.py`. It checks the columns and writes `data/global_health.parquet`.
3. Commit `data/global_health.parquet` and push. The app reloads with the data.
"""
    )


def sidebar(df: pd.DataFrame) -> None:
    with st.sidebar:
        st.header("Dataset")
        st.write(
            f"{len(df):,} rows, {df['Country'].nunique()} countries, "
            f"{int(df['Year'].min())} to {int(df['Year'].max())}."
        )
        st.header("QA model")
        if "qa_status" in st.session_state:
            st.write(esc(st.session_state["qa_status"]))
        else:
            st.write(f"{esc(model_name())} loads when the first question is asked.")
        st.caption("Health check: /_stcore/health")


def line_chart(means: pd.DataFrame, metric: str, title: str):
    fig = px.line(
        means.sort_values("Year"), x="Year", y=metric, color="Country", markers=True,
        title=title, labels={metric: METRICS[metric].label.capitalize()},
    )
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    return fig


def explore_tab(df: pd.DataFrame, path: str) -> None:
    all_countries = sorted(map(str, df["Country"].unique()))
    all_regions = sorted(map(str, df["Region"].unique()))
    defaults = [c for c in DEFAULT_COUNTRIES if c in all_countries] or all_countries[:5]
    y_min, y_max = int(df["Year"].min()), int(df["Year"].max())

    c1, c2, c3 = st.columns([3, 2, 2])
    countries = c1.multiselect("Countries", all_countries, default=defaults)
    if y_min < y_max:
        years = c2.slider("Years", y_min, y_max, (y_min, y_max))
    else:
        years = (y_min, y_max)
        c2.write(f"Year: {y_min}")
    regions = c3.multiselect("Regions (empty = all)", all_regions)

    if not countries:
        st.info("Pick at least one country.")
        return
    rows = filter_rows(df, countries, years, regions)
    if rows.empty:
        st.info("No rows match these filters.")
        return
    means = get_means(path)
    means = means[
        means["Country"].isin(countries) & means["Year"].between(*years)
        & means["Country"].isin(set(map(str, rows["Country"].unique())))
    ]

    a, b = st.columns(2)
    a.plotly_chart(line_chart(means, "Life_Expectancy", "Life expectancy (yearly average)"))
    b.plotly_chart(line_chart(means, "Vaccination_Coverage", "Vaccination coverage (yearly average)"))
    a, b = st.columns(2)
    a.plotly_chart(line_chart(means, "Disease_Rate", "Disease rate (yearly average)"))

    fit = regression(rows, "Vaccination_Coverage", "Disease_Rate")
    plot_rows = rows if len(rows) <= 5000 else rows.sample(5000, random_state=0)
    fig = px.scatter(
        plot_rows, x="Vaccination_Coverage", y="Disease_Rate", color="Country",
        title="Vaccination coverage vs disease rate (each record)",
        labels={"Vaccination_Coverage": "Vaccination coverage (%)", "Disease_Rate": "Disease rate"},
    )
    if fit:
        xs = [float(rows["Vaccination_Coverage"].min()), float(rows["Vaccination_Coverage"].max())]
        fig.add_trace(go.Scatter(
            x=xs, y=[fit["intercept"] + fit["slope"] * x for x in xs],
            mode="lines", name="Regression line", line=dict(color="black", dash="dash"),
        ))
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    b.plotly_chart(fig)
    if fit:
        b.caption(
            f"Pearson r = {fit['r']:.3f}, p = {fit['p']:.3g}, n = {fit['n']} records. "
            f"Slope: {fit['slope']:.3f} disease-rate points per 1 point of coverage."
        )
    else:
        b.caption("Not enough varied records for a regression line.")

    st.subheader("Trends and outliers")
    labels = {m.label.capitalize(): col for col, m in METRICS.items()}
    choice = st.selectbox("Measure", list(labels), index=0)
    metric = labels[choice]
    a, b = st.columns(2)
    a.markdown("**Trend slope per country** (linear fit of yearly averages)")
    a.dataframe(slope_table(means, metric, countries), hide_index=True)
    b.markdown("**Outliers** (|z| > 2 within a year, across all countries in the year and region filter)")
    pool = filter_rows(df, None, years, regions)
    out = outliers(pool, metric)
    if out.empty:
        b.write("No outliers.")
    else:
        b.dataframe(out, hide_index=True)


def _set_question(q: str) -> None:
    st.session_state["question"] = q
    st.session_state["submitted"] = True


def _submit() -> None:
    st.session_state["submitted"] = True


def ask_tab(df: pd.DataFrame) -> None:
    st.markdown(
        "Questions are answered from the dataset only. The app parses your question with "
        "rules and fuzzy matching, computes the numbers with pandas, writes them as a short "
        "passage, and DistilBERT picks the answer out of that passage."
    )
    st.text_input(
        "Your question", key="question", max_chars=MAX_QUESTION_CHARS,
        placeholder=EXAMPLE_QUESTIONS[0], on_change=_submit,
    )
    st.button("Ask", type="primary", on_click=_submit)
    st.caption("Examples:")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for i, (col, q) in enumerate(zip(cols, EXAMPLE_QUESTIONS)):
        col.button(q, key=f"example_{i}", on_click=_set_question, args=(q,))

    if not st.session_state.pop("submitted", False):
        return
    question = st.session_state.get("question", "")
    allowed, wait = check_rate_limit()
    if not allowed:
        st.warning(f"Too many questions in a short time. Please wait {wait} seconds and try again.")
        return
    qa, status = get_qa()
    st.session_state["qa_status"] = status
    result = ask(question, df, qa=qa, qa_status="" if qa else status)

    if not result.ok:
        st.warning(esc(result.message))
        st.markdown("Questions I can answer:")
        for q in result.examples:
            st.markdown("- " + esc(q))
        return

    st.subheader("Answer")
    st.success("Computed from the data: " + esc(result.computed_answer))
    if result.model_answer is not None:
        m1, m2 = st.columns(2)
        m1.metric("DistilBERT answer", result.model_answer or "(empty)")
        m2.metric("Model confidence", f"{result.model_score:.0%}")
    for note in result.notes:
        st.info(esc(note))
    st.caption("Understood as: " + esc(result.parsed.describe()))
    with st.expander("Passage the model read", expanded=True):
        st.text(result.facts.passage)
    if result.facts.ranking is not None and not result.facts.ranking.empty:
        st.markdown("**Computed ranking**" if result.facts.intent in ("highest", "lowest", "compare")
                    else "**Computed trend**")
        st.dataframe(result.facts.ranking, hide_index=True)
    rows = result.facts.rows
    st.markdown(f"**Rows used** ({len(rows):,} records)")
    if len(rows) > MAX_ROWS_SHOWN:
        st.caption(f"Showing the first {MAX_ROWS_SHOWN:,}; all {len(rows):,} were used in the computation.")
    st.dataframe(rows.head(MAX_ROWS_SHOWN), hide_index=True)


def about_tab() -> None:
    st.markdown(
        """
**What this app does**

- *Explore*: filter by country, year and region; see life expectancy, vaccination
  coverage and disease rate over time, a vaccination vs disease rate regression
  (r and p from scipy), per-country trend slopes and z-score outliers.
- *Ask the data*: questions about one measure, for a country, a year or a year range.
  It can give a value, the highest or lowest country, a comparison, or a trend.

**What it does not do**

- It does not use general knowledge or the internet. If the data cannot answer,
  it says what it understood and suggests questions it can answer.
- DistilBERT does not compute anything. It only picks a span from the passage that
  pandas wrote, so the computed answer is the one to trust.
- Values are averages of the records for each country and year in the dataset.
"""
    )


def main() -> None:
    path = data_path()
    try:
        df = get_data(str(path))
    except DatasetMissing:
        show_missing_dataset(path)
        return
    except DatasetInvalid as exc:
        st.title("Global Health Q&A")
        st.error("The dataset file does not have the expected columns. " + esc(str(exc)))
        return
    except Exception:
        log.exception("Could not read the dataset")
        st.title("Global Health Q&A")
        st.error("The dataset could not be read.")
        return

    st.title("Global Health Q&A")
    sidebar(df)
    explore, asking, about = st.tabs(["Explore", "Ask the data", "About"])
    for tab, render in ((explore, lambda: explore_tab(df, str(path))),
                        (asking, lambda: ask_tab(df)), (about, about_tab)):
        with tab:
            try:
                render()
            except Exception:
                log.exception("Tab failed")
                st.error("Something went wrong on this tab. Please change the filters or try again.")


main()
