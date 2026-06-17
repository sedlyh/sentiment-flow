# DEVLOG — SentimentFlow

Dated decision log. Every non-obvious choice gets an entry explaining what was decided and why.

---

## 2026-06-15 — Project initialized

**What:** Set up repo structure, `.gitignore`, `requirements.txt`, initial README.

**Stack decisions for v1:**
- `yfinance` for price data — free, no auth, 3+ years OHLCV, well-maintained
- `vaderSentiment` as primary sentiment scorer — built for short social text, returns compound score [-1, 1] with no training required, fast
- `TextBlob` as secondary — simpler polarity/subjectivity scores, useful for comparison
- `scikit-learn` for models — industry standard, clean API, good for understanding before moving to PyTorch in v2
- `newspaper3k` for scraping — fallback if NewsAPI free tier limits are hit

**What's NOT in v1 yet:** PyTorch, HuggingFace, MLflow, FastAPI, Docker, AWS — all deferred to v2/v3 per the roadmap.

**Dependency note:** `newspaper3k` was dropped from requirements — it is unmaintained on Python 3.13 and its build dependencies reference a yanked numpy release candidate. Removed it since NewsAPI is the primary headline source anyway.

---

## 2026-06-15 — Built src/ingest.py

**What:** Data ingestion layer. Fetches OHLCV price history (yfinance) and financial news headlines (NewsAPI) for a ticker, saves both as CSVs to `data/raw/`.

**Key decisions:**

- **`--days 30` not `--years 3`:** NewsAPI free tier only goes back 30 calendar days. The CLAUDE.md roadmap says "3 years of historical data" — that applies to price data (yfinance has no cap) but NOT to headlines. For v1 training data, run ingestion across multiple tickers (AAPL, MSFT, TSLA, GOOGL, etc.) to widen the headline dataset within the 30-day window. A future option: supplement with the [Kaggle Financial News and Sentiment dataset](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) (~4,800 labeled sentences, no date requirement).

- **Company name over ticker for NewsAPI queries:** Searching `"AAPL"` returns near-zero results. Searching `"Apple"` (stripped of legal suffixes via `yfinance .info["longName"]`) returns relevant financial coverage. The `_get_company_name()` helper does this stripping automatically.

- **Separation of concerns:** `ingest.py` saves raw text only — no sentiment scores. Sentiment scoring is `features.py`'s responsibility. This keeps the raw data reusable if we swap sentiment models later.

- **Date normalization:** yfinance returns timezone-aware timestamps (`2026-05-04 00:00:00-04:00`). We strip the timezone and normalize to midnight before saving so the price CSV dates (`YYYY-MM-DD`) match the headlines CSV dates cleanly when `features.py` joins them.

- **Public API:** `fetch_prices()` and `fetch_headlines()` are importable from other modules. The `if __name__ == "__main__"` guard prevents side effects on import.

**Next:** `src/features.py` — load the raw CSVs, compute VADER sentiment scores per headline, aggregate by (ticker, date), compute technical indicators (moving averages, RSI), merge with price labels (did close[t+1] > close[t]?), output a labeled feature matrix.

---

## 2026-06-15 — Built src/features.py

**What:** Feature engineering pipeline. Loads raw CSVs from `data/raw/`, computes VADER sentiment per headline, aggregates to one score per trading day, computes technical indicators from OHLCV, attaches binary labels, saves to `data/processed/features.csv`.

**Features built:**

*Sentiment (from headlines, per date):*
- `sentiment_mean` — average VADER compound score across all headlines that day
- `sentiment_pos_ratio` — fraction of headlines with compound ≥ 0.05 (VADER's positive threshold)
- `sentiment_neg_ratio` — fraction of headlines with compound ≤ -0.05
- `headline_count` — number of headlines (proxy for signal strength)

*Technical (from OHLCV prices):*
- `price_change` — daily return (close pct change)
- `ma5`, `ma10`, `ma20` — rolling mean of close over 5/10/20 days
- `price_above_ma5` — binary: close > MA5 (momentum signal)
- `rsi14` — Wilder's RSI over 14 days (EWM method)
- `volume_change` — daily % change in volume

**Label:** `label = 1` if `close[t+1] > close[t]` else `0`. Last row of each ticker is always dropped (no next-day price available).

**Key decisions:**

- **Date join strategy:** Left join price dates ← sentiment. Trading days with no headlines get sentiment filled with 0 (neutral). Non-trading-day headlines (weekends) are lost — acceptable for v1.
- **Warmup rows:** MA20 and RSI14 need 20 days of data before producing valid values. First ~19 rows per ticker are dropped via `dropna()`. With only 30 days of price history, this leaves ~10 labeled rows per ticker — which is why ingesting multiple tickers matters.
- **Label bug fix:** `NaN > float` evaluates to `False` in pandas (not NaN), so the last row's label would silently become 0 instead of being dropped. Fixed by casting to float then using `.where(next_close.notna())` before converting to nullable Int64.
- **`close` kept in features.csv:** Useful for debugging. `train.py` will drop it before fitting the model (you don't want to leak the current close into features when predicting future direction — the technical indicators already encode it indirectly).

**Next:** `src/train.py` — load `data/processed/features.csv`, select feature columns, train Logistic Regression + Random Forest, evaluate with accuracy/precision/recall/F1, save best model to `models/`.

---

## 2026-06-17 — Replaced NewsAPI with GDELT via Google BigQuery in ingest.py

**Why:** NewsAPI free tier caps headlines at 30 days back. With ~10 labeled rows per ticker after warmup, there is not enough data to train a statistically meaningful classifier. GDELT (Global Database of Events, Language, and Tone) monitors global news from 2015 onwards with no date cap and no per-query cost beyond GCP BigQuery data scanning fees.

**What changed in ingest.py:**
- Removed `_query_newsapi()` and all `requests` usage
- Added `_build_gdelt_query()` — generates a BigQuery SQL query against `gdelt-bq.gdeltv2.gkg`
- Rewrote `fetch_headlines(ticker, start_date, end_date)` — now queries GDELT via `google.cloud.bigquery.Client()`
- CLI: `--days` replaced by `--start` and `--end` (YYYY-MM-DD strings, defaults to 3 years back → today)
- Auth: `GOOGLE_APPLICATION_CREDENTIALS` env var → GCP service account JSON (no API key needed)
- `fetch_prices()` untouched

**GDELT query design:**
- Table: `gdelt-bq.gdeltv2.gkg`
- Entity filter: `V2Organizations` or `V2Persons` LIKE company name or ticker (e.g. "Apple", "AAPL")
- Theme filter: `V2Themes` must contain at least one of `ECON_STOCKMARKET`, `ECON_EARNINGSREPORT`, `BUS_MERGERS`, `ECON_BANKRUPTCY`, `ECON_INFLATION` — keeps results finance-relevant
- Date filter: `DATE >= YYYYMMDD000000 AND DATE <= YYYYMMDD235959` (GDELT DATE is a STRING in YYYYMMDDHHMMSS format)
- Limit: 100,000 rows per query

**Schema change in headlines CSV:**
- Added `tone` column — GDELT V2Tone first value (overall tone, float). Positive = positive news. This replaces the need for VADER scoring in features.py for GDELT-sourced data.
- `headline` column now contains the article URL (`DocumentIdentifier`) — GDELT GKG does not store article text or titles. The tone score carries the sentiment signal; `headline` serves as the article identifier.
- Removed `NEWSAPI_KEY` from `.env.example`; replaced with `GOOGLE_APPLICATION_CREDENTIALS`

**Note for features.py:** The current `_compute_sentiment_features()` function runs VADER on the `headline` column, which now contains URLs. VADER on URLs produces noise. Before running `features.py` with GDELT data, `_compute_sentiment_features()` must be updated to use the `tone` column directly instead of VADER-scoring the headline text.

---

## 2026-06-17 — Updated features.py to use GDELT tone scores, removed VADER

**What:** `_compute_sentiment_features()` now reads the pre-computed `tone` column from the GDELT headlines CSV instead of running VADER on the URL strings. Threshold for positive/negative changed from VADER's ±0.05 to GDELT's natural zero point (tone > 0 = positive, tone < 0 = negative). VADER import removed.

**Result:** 1,244 labeled rows for AAPL (Jul 2021 → Jun 2026) vs 10 rows with NewsAPI. Avg 31.5 GDELT articles per trading day.

---

## 2026-06-17 — Built src/train.py

**What:** Training pipeline. Loads `data/processed/features.csv`, splits by time (80% train / 20% test), scales features with StandardScaler, trains Logistic Regression and Random Forest, evaluates both, saves models + scaler to `models/`, saves confusion matrix and feature importance plots to `data/processed/`.

**Feature columns used:**
`price_change`, `ma5`, `ma10`, `ma20`, `price_above_ma5`, `rsi14`, `volume_change`, `sentiment_mean`, `sentiment_pos_ratio`, `sentiment_neg_ratio`, `headline_count`

`close` is deliberately excluded — it would leak the raw price level into the model.

**Why time-based split and not random:** Shuffling financial time series leaks future data into training (e.g. a row from 2026 ends up in the training set alongside a row from 2023 that it was used to predict). The model sees the future and evaluation results become falsely optimistic. Always split chronologically.

**v1 Results — AAPL only, 995 train / 249 test rows:**

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| Baseline (always UP) | 0.538 | — | — | — |
| Logistic Regression | 0.502 | 0.569 | 0.306 | 0.398 |
| Random Forest | 0.470 | 0.518 | 0.216 | 0.305 |

**Why below baseline:** This is expected and honest. Predicting next-day stock direction is hard — academic literature consistently finds marginal edges at best. With a single ticker, the model has limited signal diversity. Key issues: (1) GDELT tone aggregated per day loses intra-day timing, (2) MA features encode the absolute price level rather than relative momentum (ratio features would generalize better across tickers), (3) 1,244 rows is a small dataset for learning a noisy signal. Adding more tickers in `features.py` is the immediate next step.

**Next:** `src/predict.py` — load saved model, ingest fresh data for a ticker, run the feature pipeline, output prediction + confidence. This completes the v1 definition of done.
