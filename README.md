**Live demo:** LIVE_URL

# Global Health Statistics: analysis and Q&A

A comparative analysis of global health statistics, focused on the relationship between
vaccination coverage and disease rates, now also a Streamlit app where anyone can explore the
data and ask questions that are answered from the data itself.

## Features

- **Explore tab**: filter by countries (default India, Nigeria, United Kingdom, Japan, Brazil),
  year range and region. Charts of life expectancy, vaccination coverage and disease rate over
  time (yearly averages), and a vaccination vs disease rate scatter with a regression line,
  Pearson r and p-value (scipy).
- **Trend and outlier tables**: per-country linear trend slope with R² and p-value, and records
  more than 2 standard deviations from their year's mean (z-score), as in the notebook.
- **Ask the data tab**: questions such as "Which country had the highest vaccination coverage
  in 2020?" or "What was India's life expectancy in 2015?".
  - The question is parsed with rules plus fuzzy matching (rapidfuzz) into countries, year or
    range, measure and intent (value, highest, lowest, compare, trend).
  - pandas computes the answer from the matching rows and writes it as a short passage.
  - DistilBERT (`distilbert-base-cased-distilled-squad`, CPU) extracts the answer span from that
    passage. The app shows the computed answer, the model's answer and confidence, the passage,
    any ranking, and the exact rows used.
  - It never answers from general knowledge: if the data can't answer, it says what it
    understood and suggests questions it can answer. If the model can't load, it shows the
    pandas answer with a note.
- **Notebook**: the original analysis, cleaned, in [notebooks/analysis.ipynb](notebooks/analysis.ipynb).

Technologies: Python, pandas, scipy, Plotly, Streamlit, rapidfuzz, Hugging Face Transformers
(DistilBERT), PyTorch (CPU).

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_data.py      # data/Global_Health_Statistics.csv -> data/global_health.parquet
streamlit run app.py
```

On macOS, see the note in [DEPLOY.md](DEPLOY.md) about the torch line. Tests:
`pip install -r requirements-dev.txt && pytest -q` (synthetic test data, model mocked).

## Deploy

See [DEPLOY.md](DEPLOY.md) (Streamlit Community Cloud, free).

## Dataset

Global Health Statistics, from DATASET_SOURCE. Values in the app are averages of the
dataset's records per country and year.
