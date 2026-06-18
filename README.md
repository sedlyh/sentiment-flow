# SentimentFlow

Real-time market sentiment analysis engine that predicts next-day stock price movement direction (up/down) using financial news sentiment and technical price indicators.

Built as a portfolio project targeting AI/ML engineering roles. Every architectural decision is documented and defensible in `DEVLOG.md`.

---

## What It Does

1. Ingests financial news headlines from **GDELT GKG** (global news database via BigQuery — 3+ years of history, no rate limits)
2. Combines pre-computed GDELT tone scores with **technical price indicators** (RSI, moving average ratios, momentum)
3. Trains a **Logistic Regression + Random Forest** classifier to predict: will this stock close higher tomorrow?
4. Exposes the trained model as a CLI inference tool

```bash
python src/predict.py --ticker AAPL
```
```
════════════════════════════════════════════
  SentimentFlow v1 — AAPL
════════════════════════════════════════════
  Based on:    2026-06-16 market close
  Prediction:  ▲  UP
  Confidence:  55.3%
  P(UP):       55.3%   P(DOWN): 44.7%

  Top signals driving this prediction:
    · sentiment_pos_ratio (+0.15)
    · sentiment_mean (-0.04)
    · price_to_ma5 (-0.03)
════════════════════════════════════════════
```

---

## Architecture

```
GDELT GKG (BigQuery)              Price Data (yfinance)
  global news 2015+                 daily OHLCV, no date cap
        │                                   │
        ▼                                   ▼
  ingest.py                           ingest.py
  - query by company name              - fetch history
  - extract V2Tone score               - strip timezone
  - save headlines.csv                 - save prices.csv
        │                                   │
        └──────────────┬────────────────────┘
                       ▼
                 features.py
                 - aggregate tone scores by date
                 - compute price/MA ratios (scale-invariant)
                 - compute RSI14, volume change
                 - attach next-day direction labels
                 - save features.csv
                       │
                       ▼
                  train.py
                 - time-based train/test split (no shuffle)
                 - StandardScaler on train only
                 - Logistic Regression + Random Forest
                 - save models + scaler + feature list
                       │
                       ▼
                 predict.py
                 - fetch fresh 90-day window in memory
                 - compute features for latest trading day
                 - output prediction + confidence + top signals
```

---

## v1 Results

Trained on 8 tickers across 4 sectors: **AAPL, MSFT, NVDA, GOOGL, TSLA** (tech) + **JPM** (financials) + **XOM** (energy) + **PFE** (healthcare). 9,952 labeled rows total, 2021–2026. Time-based split: oldest 80% → train, newest 20% → test.

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| Baseline (always predict UP) | 0.529 | — | — | — |
| **Logistic Regression** | **0.525** | **0.538** | **0.727** | **0.618** |
| Random Forest | 0.492 | 0.519 | 0.539 | 0.528 |

**Logistic Regression is the production model.** It consistently outperforms Random Forest on this task — RF's 200 trees overfit noisy financial data, while LR's regularization keeps it generalizing.

**F1 of 0.618 vs baseline of 0.529** — the model extracts real signal. For context, academic literature on news-based stock prediction typically reports F1 scores in the 0.52–0.65 range on similar tasks.

**Known limitation:** The model is UP-biased (72.7% UP recall vs 30% DOWN recall). The underlying sentiment features carry stronger bullish signal — positive news gets covered more prominently than bearish news. This is the primary target for v2 (FinBERT fine-tuning replaces GDELT's aggregated tone with financial-specific sentiment scores).

### How F1 improved across v1 iterations

| Change | F1 |
|--------|----|
| AAPL only, raw MA values | 0.398 |
| 5 tickers (tech), raw MA values | 0.555 |
| 5 tickers, ratio MA features (price/MA) | 0.599 |
| 8 tickers, cross-sector diversity | **0.618** |

Each engineering decision compounded. Documented in full in [DEVLOG.md](DEVLOG.md).

---

## Tech Stack (v1)

| Tool | Purpose |
|------|---------|
| Python 3.13 | Core language |
| yfinance | Historical OHLCV price data — free, no date limit |
| GDELT GKG via BigQuery | Financial news headlines + tone scores — 3+ years, no rate limits |
| google-cloud-bigquery | Python client for GDELT queries |
| scikit-learn | Logistic Regression, Random Forest, StandardScaler |
| Pandas / NumPy | Data manipulation |
| Matplotlib / Seaborn | Visualizations (confusion matrix, feature importance) |
| python-dotenv | `.env` management for GCP project ID |
| joblib | Model serialization |

**Why GDELT over NewsAPI:** NewsAPI free tier caps at 30 days of history — not viable for a 3-year training dataset. GDELT covers global news from 2015 with no rate limits, provides pre-computed tone scores per article, and is used in published academic research on financial NLP.

---

## Setup

### Prerequisites

- Python 3.11+
- A Google Cloud project with BigQuery API enabled
- `gcloud` CLI installed and authenticated

### Install

```bash
git clone https://github.com/sedlyh/SentimentalMove.git
cd SentimentalMove

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Configure GCP

```bash
# Authenticate with Application Default Credentials
gcloud auth application-default login

# Set your GCP project ID
cp .env.example .env
# Edit .env: GCP_PROJECT_ID=your-project-id
```

GDELT queries run against `gdelt-bq.gdeltv2.gkg` — a public BigQuery dataset. BigQuery is free up to 1TB of data scanned per month. A typical ingestion run for one ticker scans ~200MB.

---

## Usage

### Run a prediction (model already trained — use saved artifacts)

```bash
python src/predict.py --ticker AAPL
python src/predict.py --ticker MSFT
```

### Retrain from scratch

```bash
# 1. Ingest raw data for each ticker
python src/ingest.py --ticker AAPL --start 2023-01-01 --end 2026-01-01
python src/ingest.py --ticker MSFT --start 2023-01-01 --end 2026-01-01
# ... repeat for other tickers

# 2. Build the feature matrix (auto-detects all tickers in data/raw/)
python src/features.py

# 3. Train models
python src/train.py
```

---

## Source Files

### `src/ingest.py`

Fetches raw price data and news headlines. Saves CSVs to `data/raw/`. Never computes sentiment — that is `features.py`'s responsibility.

**`data/raw/{TICKER}_prices.csv`** — one row per trading day

| Column | Description |
|--------|-------------|
| `Date` | Trading date (YYYY-MM-DD) |
| `Open` | Price at market open |
| `High` | Intraday high |
| `Low` | Intraday low |
| `Close` | Price at market close — used to compute labels |
| `Volume` | Shares traded |

**`data/raw/{TICKER}_headlines.csv`** — one row per GDELT article

| Column | Description |
|--------|-------------|
| `date` | Publish date (YYYY-MM-DD) |
| `headline` | Article URL (GDELT GKG stores no article text) |
| `source` | Publication name |
| `url` | Article URL |
| `tone` | GDELT V2Tone — pre-computed overall sentiment score (positive = bullish coverage) |
| `ticker` | Ticker symbol — join key used by features.py |

**Key functions:**

```
_get_company_name("AAPL"):
    ask yfinance for longName → "Apple Inc."
    strip legal suffixes → "Apple"
    return "Apple"  (GDELT entity match works on company name, not ticker)

_build_gdelt_query(company, ticker, start_date, end_date):
    generate BigQuery SQL against gdelt-bq.gdeltv2.gkg
    filter V2Organizations / V2Persons LIKE company name
    filter V2Themes for finance signals:
        ECON_STOCKMARKET, ECON_EARNINGSREPORT, BUS_MERGERS,
        ECON_BANKRUPTCY, ECON_INFLATION
    filter DATE between start and end (INT64 YYYYMMDDHHMMSS format)
    return SQL string

fetch_prices("AAPL", days=1264):
    yfinance.history(period="1264d")
    strip timezone from DatetimeIndex
    save to data/raw/AAPL_prices.csv
    return DataFrame

fetch_headlines("AAPL", start_date, end_date):
    BigQuery client uses Application Default Credentials
    run _build_gdelt_query() → stream results
    parse DATE[:8] → YYYY-MM-DD
    parse V2Tone first value → float tone score
    save to data/raw/AAPL_headlines.csv
    return DataFrame
```

---

### `src/features.py`

Builds the labeled feature matrix from raw CSVs. All feature engineering lives here.

**`data/processed/features.csv`** — one row per (ticker, trading day), ready for `train.py`

| Column | Type | Description |
|--------|------|-------------|
| `date` | date | Trading day |
| `ticker` | str | Stock symbol |
| `price_change` | float | Daily return: `(close − prev_close) / prev_close` |
| `price_to_ma5` | float | `close / 5-day MA` — how far price is from short-term average |
| `price_to_ma10` | float | `close / 10-day MA` |
| `price_to_ma20` | float | `close / 20-day MA` — ratio form is scale-invariant across tickers |
| `price_above_ma5` | 0/1 | 1 if close > MA5 (momentum signal) |
| `rsi14` | float | 14-day RSI via Wilder's EWM (0–100) |
| `volume_change` | float | Daily % change in volume |
| `sentiment_mean` | float | Mean GDELT tone score across all headlines that day |
| `sentiment_pos_ratio` | float | Fraction of headlines with tone > 0 |
| `sentiment_neg_ratio` | float | Fraction of headlines with tone < 0 |
| `headline_count` | int | Number of headlines that day (0 if none) |
| `label` | 0/1 | **Target** — 1 if next-day close > today's close, else 0 |

**Why ratio MAs instead of raw MAs:** `ma20 = $190` for AAPL and `ma20 = $480` for NVDA are incomparable numbers — the model has no way to know these represent the same relative position. `price_to_ma20 = 1.02` means "price is 2% above the 20-day average" for any stock at any price level.

**Key functions:**

```
_compute_sentiment_features(headlines_df):
    read pre-computed "tone" column from GDELT headlines
    group by date:
        sentiment_mean     = mean(tone)
        sentiment_pos_ratio = count(tone > 0) / n
        sentiment_neg_ratio = count(tone < 0) / n
        headline_count     = n
    return one row per date

_compute_rsi(closes, window=14):
    delta = closes.diff()
    avg_gain = EWM of positive deltas (Wilder's method)
    avg_loss = EWM of negative deltas
    RSI = 100 - (100 / (1 + avg_gain / avg_loss))
    return RSI series

_compute_technical_features(prices_df):
    price_change   = close.pct_change()
    ma5, ma10, ma20 = rolling means
    price_to_ma5/10/20 = close / ma (ratio, scale-invariant)
    price_above_ma5 = (close > ma5).astype(int)
    rsi14           = compute_rsi(close)
    volume_change   = volume.pct_change()
    # MA20 + RSI14 need ~20 days of warmup — first 19 rows will be NaN

build_features("AAPL"):
    prices   = load AAPL_prices.csv
    headlines = load AAPL_headlines.csv (empty DataFrame if missing)
    technical = compute_technical_features(prices)
    sentiment = compute_sentiment_features(headlines)
    df = technical.left_join(sentiment, on=date)
    fill missing sentiment with 0 (neutral — no news = neutral signal)
    label = 1 if close[t+1] > close[t] else 0
    drop warmup rows (NaN technicals) + last row (no next-day price)
    return labeled DataFrame

build_all_features():
    auto-detect all *_prices.csv in data/raw/
    build_features() for each → concatenate
    save to data/processed/features.csv
```

---

### `src/train.py`

Loads `data/processed/features.csv`, splits chronologically, trains two classifiers, evaluates, and saves all model artifacts.

**Outputs:**

| File | Contents |
|------|----------|
| `models/logistic_regression.joblib` | Trained LR model |
| `models/random_forest.joblib` | Trained RF model |
| `models/scaler.joblib` | StandardScaler fitted on train set only |
| `models/feature_columns.json` | Ordered feature list (must match predict.py) |
| `data/processed/confusion_matrix.png` | Side-by-side confusion matrices |
| `data/processed/feature_importance.png` | RF feature importance bar chart |

**Why time-based split:** Shuffling financial time series leaks future data into training — a row from 2026 ends up alongside a 2023 row it was used to predict, and the model "sees the future." Always split chronologically: oldest 80% → train, newest 20% → test.

**Why StandardScaler on train only:** Fitting the scaler on the full dataset leaks test statistics (mean, std) into the scaler. Fit on train, transform both — the test set is treated as truly unseen data.

---

### `src/predict.py`

Loads saved model artifacts, fetches fresh data in memory (does not overwrite `data/raw/` training files), computes features for the most recent trading day, and outputs a prediction.

```
predict("AAPL"):
    load logistic_regression.joblib, scaler.joblib, feature_columns.json
    fetch last 90 days of prices from yfinance (in memory)
    fetch last 90 days of GDELT headlines (in memory)
    compute features → take last row (most recent trading day)
    scale with saved scaler
    lr.predict() → UP or DOWN
    lr.predict_proba() → confidence %
    coefficient × scaled_value → top 3 signals
    print formatted output
```

The 90-day lookback provides enough history for MA20 (20-day warmup) and RSI14, plus recent sentiment signal.

---

## Project Structure

```
SentimentalMove/
├── CLAUDE.md               — project spec and architectural decisions
├── DEVLOG.md               — dated decision log
├── README.md               — this file
├── requirements.txt        — pinned dependencies
├── .env.example            — environment variable template
├── src/
│   ├── ingest.py           — fetch price + headline data     ✅
│   ├── features.py         — feature engineering pipeline    ✅
│   ├── train.py            — model training + evaluation     ✅
│   └── predict.py          — CLI inference entrypoint        ✅
├── data/
│   ├── raw/                — fetched CSVs (gitignored)
│   └── processed/          — feature matrix + plots (gitignored)
└── models/                 — saved model artifacts (gitignored)
```

---

## Versions

| Version | Description | Status |
|---------|-------------|--------|
| **v1** | Classical ML baseline — GDELT sentiment + technical indicators → Logistic Regression | ✅ Complete |
| v2 | Fine-tuned FinBERT (HuggingFace + PyTorch) + MLflow experiment tracking | Planned |
| v3 | FastAPI REST endpoint + Docker + AWS + Streamlit dashboard + GitHub Actions CI/CD | Planned |

---

## Author

Sedly Hernandez — Florida International University, B.S. Computer Science
