# Deploying Global Health Q&A

Target: Streamlit Community Cloud (free, no card). No API keys or secrets are needed.

## 1. Architecture

1. One Streamlit app (`app.py`) on Streamlit Community Cloud, built straight from this GitHub repo.
2. Data: `data/global_health.parquet`, made from the CSV by `scripts/prepare_data.py` and committed; loaded once per process and cached.
3. Explore tab: pandas filters, Plotly charts, scipy regression, trend slopes and z-score outliers (`healthqa/explore.py`).
4. Ask tab: rules + rapidfuzz parse the question (`parse.py`), pandas computes the facts (`facts.py`), DistilBERT extracts the answer span from those facts only (`qa.py`).
5. The model (`distilbert-base-cased-distilled-squad`, ~260 MB) downloads from Hugging Face on the first question and is cached in memory; if it can't load, answers come from pandas alone.

## 2. Accounts to create

- **Streamlit Community Cloud**: sign in at https://share.streamlit.io with the GitHub account that owns the repo (free). Nothing else.

## 3. Env vars

None are required. All of these are optional and not secret. To set one on Streamlit Cloud, open the app, then **Settings > Secrets**, and add a root-level TOML line such as `QA_DISABLE = "1"` (root-level secrets are exposed as environment variables).

| Variable | Default | What it does |
|---|---|---|
| `HEALTH_DATA_PATH` | `data/global_health.parquet` | Path of the parquet the app reads |
| `QA_MODEL_NAME` | `distilbert-base-cased-distilled-squad` | Hugging Face model used for span extraction |
| `QA_DISABLE` | unset | `1` skips the model (saves an estimated 500 MB of memory); answers come from pandas only |
| `QA_THREADS` | `1` | CPU threads for the model |
| `RATE_LIMIT_PER_MINUTE` | `20` | Questions per browser session per minute (per IP: 5x) |

`GROQ_API_KEY` in `.env.example` is only for the optional Groq section of the notebook; the app never reads it.

## 4. Deploy steps

**A. Get this branch onto GitHub** (it was prepared offline as a git bundle):

```bash
cd Flairquest2                      # your clone of Viva03/Flairquest2
git fetch /path/to/GlobalHealth-deploy-ready.bundle deploy-ready:deploy-ready
git checkout deploy-ready
git push -u origin deploy-ready
```

Then open a pull request from `deploy-ready` into `main` on GitHub (you can also deploy from the `deploy-ready` branch first to try it).

**B. Add the dataset** (it is not in the repo yet):

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas==3.1.2 pyarrow==26.0.1      # enough for the prep script
# put your CSV at data/Global_Health_Statistics.csv
python scripts/prepare_data.py
git add data/global_health.parquet
git commit -m "Add the dataset as parquet"
git push
```

The script checks the columns (Country, Year, Life_Expectancy, Infant_Mortality, Health_Expenditure_Per_Capita, Disease_Rate, Vaccination_Coverage, Population_Millions, GDP_Per_Capita, Region), drops rows with missing values like the notebook, and prints the sizes. The raw CSV is git-ignored; only the parquet is committed.

- If it says columns are missing, your CSV has a different layout; the error lists the columns it found.
- If the parquet is over 100 MB (GitHub's limit), run `python scripts/prepare_data.py --aggregate` to keep one averaged row per country, year and region, or track it with Git LFS (`git lfs track "data/*.parquet"`). The app already loads only the 10 columns it needs.

**C. Create the app on Streamlit Community Cloud**:

1. Go to https://share.streamlit.io and click **Continue with GitHub**; allow access to the repo.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Repository: `Viva03/Flairquest2`. Branch: `main` (or `deploy-ready`). Main file path: `app.py`.
4. Pick an App URL (subdomain), for example `global-health-qa`.
5. Click **Advanced settings**, choose **Python 3.12**, leave Secrets empty, and save.
6. Click **Deploy**. The first build installs CPU PyTorch and takes a few minutes.
7. Copy the app URL into the `LIVE_URL` line at the top of README.md, and fill `DATASET_SOURCE` with the dataset's link.

If the build log shows that `torch==2.16.0+cpu` can't be found, change that line in requirements.txt to the newest version listed at https://download.pytorch.org/whl/cpu/torch/ for your Python version. As a last resort, delete the `--find-links` and `torch` lines: the app still runs and answers from pandas, with a note that the model is not loaded.

**Running locally on macOS**: PyTorch has no `+cpu` wheels for macOS. Install with `grep -v -e find-links -e '^torch' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt torch==2.16.0`.

## 5. How to check it works

- App: `https://<your-subdomain>.streamlit.app`
- Health check: locally `http://localhost:8501/_stcore/health` answers `ok`. On Community Cloud the app runs behind Streamlit's proxy; `https://<your-subdomain>.streamlit.app/~/+/_stcore/health` should answer `ok`.

Smoke test:

1. **Explore**: set Countries to India and Japan; the four charts and the two tables update.
2. **Ask the data**: click "Which country had the highest vaccination coverage in 2020?". You get the computed answer, the ranking and the rows used. The first question takes up to a minute while the model downloads.
3. Ask "What was India's life expectancy in 2015?". The computed answer and the DistilBERT answer match, and the rows table shows India's 2015 records.

## 6. Decisions

- **Streamlit Community Cloud instead of Hugging Face Spaces + Gradio**: free CPU Gradio hosting isn't available on this account (ZeroGPU only). The logic is the same; there is no Spaces front matter or `sync-to-hf` workflow, since Streamlit Cloud deploys from GitHub on every push.
- **Own span extraction instead of `pipeline("question-answering")`**: transformers 5 removed that pipeline. `healthqa/qa.py` runs `AutoModelForQuestionAnswering` and picks the best start/end pair inside the passage, as the old pipeline did. The confidence is that span's probability.
- **The model loads on the first question, not at startup**, so the Explore tab is usable at once and memory stays low for visitors who only explore.
- **Values are yearly averages** of the records per country, as in the notebook (`groupby(['Country','Year']).mean()`), because the data has several records per country and year.
- **No year in the question** means the latest year in the data (for compare: the latest year all named countries have). A trend with no years uses all years.
- **"Best"/"worst"** flip for infant mortality and disease rate (best = lowest).
- **Outlier table** computes z-scores across all countries in the year and region filters, not only the selected countries (z-scores over 2 countries mean little).
- **Parquet name** is `data/global_health.parquet`; the raw CSV is git-ignored.
- **Notebook** moved to `notebooks/analysis.ipynb`, reading from `data/`. The `pip install` and Colab upload cells are gone, and the Groq key is read from `GROQ_API_KEY`.
- **Tests** use synthetic data made in `tests/conftest.py` (clearly labelled fake, never written to `data/`) and a mocked model, because the real CSV wasn't available and Hugging Face downloads were blocked where this was built.

## 7. Free-tier limits

- Community Cloud gives each app about 1 GB of memory. This app uses about 200 MB before the first question (measured here, with test data) and an estimated 700-900 MB once PyTorch and DistilBERT are loaded (not measured here: the model could not be downloaded). If the app restarts for lack of memory, set `QA_DISABLE = "1"`.
- Apps go to sleep after a stretch without visitors (about 12 hours at the time of writing). The next visitor clicks "Yes, get this app back up" and waits around a minute; the first question after that downloads the model again.
- CPU is shared and small: each question takes about 0.5 to 2 seconds on the model.
- Public apps are visible to anyone with the link. There is no usage quota beyond those resource limits.

## Security

What is protected, and how:

- **No secrets**: the app needs no keys. Nothing secret is in the code or the browser.
- **Input validation**: questions are limited to 300 characters (in the widget and again in `healthqa/limits.py`); control characters are stripped; empty input gets a clear message.
- **Abuse limits**: 20 questions per minute per browser session and 100 per minute per client IP, with a friendly "please wait N seconds" message (Streamlit has no HTTP 429; this is its equivalent). Websocket messages are capped at 10 MB and uploads at 1 MB (`.streamlit/config.toml`). The app accepts no files.
- **Model output**: DistilBERT can only return a span of the passage pandas wrote; it gets no tools, and nothing runs SQL or code based on its output. User text and model output are shown with Markdown/HTML escaped.
- **Errors**: `showErrorDetails = "none"`, so visitors see a generic message, never a traceback or path; details go to the server log. Every tab and `ask()` also catch errors and show a plain message. Switch on with `STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=full` for local debugging.
- **Web basics**: Streamlit's CORS and XSRF protection are on (set explicitly); developer options are hidden from viewers (`toolbarMode = "viewer"`); HTTPS is provided by Streamlit Cloud; no cookies are set by the app; no SQL.
- **Tests**: `tests/test_security.py` and `tests/test_server.py` check the oversized question, the rate limit, no stack traces, the config, escaping, and that a foreign origin gets no CORS allow header.

Knowingly not covered:

- **Security headers** (CSP, X-Frame-Options, nosniff, Referrer-Policy) are set by Streamlit Cloud's front end, not by the app; Streamlit gives apps no way to set response headers.
- The rate limiter is in memory: it resets when the app restarts, and the per-IP part trusts `X-Forwarded-For`, so a determined client can get around it by opening new sessions. It's meant to stop casual abuse, not a real attack.
- `pip-audit` reports one issue with no fixed version yet: pillow 13.0.0 (CVE-2026-137940, a crash in `ImageMath` divide on crafted TIFFs). Pillow comes in through Streamlit; this app never opens user images or calls `ImageMath`.

**Rotate this key**: the original notebook (`FlairQuest.ipynb`, commit `0147588` on `main`) contains a real Groq API key in plain text. It is removed from the notebook on this branch, but it stays in the public git history of `main`. Revoke it at https://console.groq.com/keys and create a new one if you still need Groq. Removing it from history would need a force-push that rewrites `main`; once the key is revoked, the old value is useless.
