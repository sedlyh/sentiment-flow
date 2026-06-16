# SentimentFlow

Real-time market sentiment analysis engine that predicts next-day stock price movement direction (up/down) using financial news headlines and social media sentiment.

Built as a portfolio project targeting AI/ML engineering roles. Every architectural decision is documented and defensible.

---

## What It Does

1. Fetches financial news headlines for a given stock ticker
2. Scores each headline for sentiment (positive / negative / neutral)
3. Combines sentiment signals with technical price indicators
4. Runs a trained classifier to predict: will this stock close **higher or lower tomorrow?**
5. Returns a prediction with a confidence score

```bash
python src/predict.py --ticker AAPL
# → Prediction: UP | Confidence: 0.67 | Based on 14 headlines (2026-06-15)
```

---

## Architecture

```
Financial News (NewsAPI)          Price Data (yfinance)
        │                                 │
        ▼                                 ▼
  ingest.py                         ingest.py
  - fetch headlines                 - fetch OHLCV
  - save headlines.csv              - save prices.csv
        │                                 │
        └──────────────┬──────────────────┘
                       ▼
                 features.py
                 - VADER sentiment scoring
                 - aggregate by date
                 - compute RSI, moving averages
                 - attach next-day labels
                 - save features.csv
                       │
                       ▼
                  train.py  (coming soon)
                 - Logistic Regression
                 - Random Forest
                 - evaluate + save model
                       │
                       ▼
                 predict.py  (coming soon)
                 - load model
                 - return prediction + confidence
```

---

## Versions

| Version | Description | Status |
|---------|-------------|--------|
| **v1** | Classical ML baseline — VADER sentiment + technical indicators → Logistic Regression + Random Forest | 🔧 In progress |
| v2 | Fine-tuned FinBERT transformer (HuggingFace + PyTorch) | Not started |
| v3 | FastAPI REST endpoint + Docker + AWS + Streamlit dashboard | Not started |

---

## v1 Results

*To be filled in after training.*

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| Logistic Regression | — | — | — | — |
| Random Forest | — | — | — | — |
| Baseline (always predict UP) | — | — | — | — |

---

## Tech Stack (v1)

- **Python 3.13** (3.11+ compatible)
- **yfinance** — historical OHLCV price data
- **NewsAPI** — financial news headlines (free tier, 30-day window)
- **VADER** — rule-based sentiment scoring
- **scikit-learn** — Logistic Regression, Random Forest, evaluation metrics
- **Pandas / NumPy** — data manipulation
- **Matplotlib / Seaborn** — visualizations

---

## Setup

```bash
git clone https://github.com/sedlyh/SentimentalMove.git
cd SentimentalMove

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Add your NEWSAPI_KEY to .env (get a free key at newsapi.org)
```

---

## Usage (v1)

```bash
# 1. Fetch raw data for one or more tickers
python src/ingest.py --ticker AAPL --days 30
python src/ingest.py --ticker MSFT --days 30
python src/ingest.py --ticker TSLA --days 30

# 2. Build the feature matrix (combines all tickers automatically)
python src/features.py

# 3. Train models (coming soon)
python src/train.py

# 4. Run a prediction (coming soon)
python src/predict.py --ticker AAPL
```

> **Tip:** The more tickers you ingest before running `features.py`, the larger your training dataset. Each ticker adds ~10 labeled rows (30 days of prices minus warmup rows for technical indicators).

---

## src/ingest.py

The data ingestion layer. Pulls raw data from two sources and saves CSVs to `data/raw/`.

### Output files

**`data/raw/{TICKER}_prices.csv`** — one row per trading day

| Column | Description |
|--------|-------------|
| `Date` | Trading date (YYYY-MM-DD) |
| `Open` | Price at market open |
| `High` | Intraday high |
| `Low` | Intraday low |
| `Close` | Price at market close — used to compute the prediction label |
| `Volume` | Number of shares traded |

**`data/raw/{TICKER}_headlines.csv`** — one row per article

| Column | Description |
|--------|-------------|
| `date` | Publish date (YYYY-MM-DD) |
| `headline` | Article title |
| `source` | Publication name (e.g. Reuters, CNBC) |
| `url` | Article URL |
| `ticker` | Ticker symbol — join key used by features.py |

> **NewsAPI free tier:** Headlines are limited to the past 30 days. `--days` is capped at 30 with a warning. Price data has no such limit.

### Functions

---

#### `_get_company_name(ticker)` — private

Looks up the full company name so the NewsAPI search finds relevant articles. Searching `"Apple"` returns far more financial coverage than `"AAPL"`.

```
get_company_name("AAPL"):
    ask yfinance for the company's longName → "Apple Inc."
    strip legal suffixes ("Inc.", "Corp.", "Ltd.", etc.)
    return "Apple"
```

---

#### `_query_newsapi(query, from_date, to_date, api_key, page)` — private

Makes one HTTP request to NewsAPI and returns a list of raw article dicts. Called in a loop by `fetch_headlines` to paginate through results.

```
query_newsapi("Apple", "2026-05-16", "2026-06-15", key, page=1):
    send GET request to newsapi.org/v2/everything
        with: query="Apple", language="en", sortBy="publishedAt",
              pageSize=100, page=1
    if 401 → print "invalid key" and exit
    if 429 → print "rate limit hit" and return []
    if 5xx → print "server error" and return []
    return list of up to 100 article dicts
```

---

#### `fetch_prices(ticker, days)` — **public**

Fetches OHLCV history from yfinance and saves it as a CSV.

```
fetch_prices("AAPL", days=30):
    ask yfinance for 30 days of daily price history for AAPL
    if result is empty → print error and exit (bad ticker)
    keep only [Open, High, Low, Close, Volume]
    strip timezone from dates → plain YYYY-MM-DD
    save to data/raw/AAPL_prices.csv
    return the DataFrame
```

---

#### `fetch_headlines(ticker, days, api_key)` — **public**

Fetches news headlines from NewsAPI, paginates up to 3 pages (300 articles max), and saves a clean CSV.

```
fetch_headlines("AAPL", days=30, api_key="..."):
    if days > 30 → warn and cap at 30 (free tier limit)
    company = get_company_name("AAPL")  → "Apple"
    from_date = today - 30 days
    to_date   = today

    articles = []
    for page in [1, 2, 3]:
        batch = query_newsapi("Apple", from_date, to_date, key, page)
        articles += batch
        if len(batch) < 100 → stop (no more pages)

    for each article:
        skip if title is null or "[Removed]"
        extract: date, headline, source, url, ticker

    save to data/raw/AAPL_headlines.csv
    return the DataFrame
```

---

## src/features.py

The feature engineering pipeline. Loads `data/raw/` CSVs, scores sentiment, computes technical indicators, attaches labels, and saves `data/processed/features.csv`.

### Output file

**`data/processed/features.csv`** — one row per (ticker, trading day), ready for `train.py`

| Column | Type | Description |
|--------|------|-------------|
| `date` | date | Trading day |
| `ticker` | str | Stock symbol |
| `price_change` | float | Daily return: `(close - prev_close) / prev_close` |
| `ma5` | float | 5-day moving average of close |
| `ma10` | float | 10-day moving average of close |
| `ma20` | float | 20-day moving average of close |
| `price_above_ma5` | 0/1 | 1 if close > MA5, else 0 |
| `rsi14` | float | 14-day RSI (0–100) |
| `volume_change` | float | Daily % change in trading volume |
| `close` | float | Raw close price (used for debugging; dropped before training) |
| `sentiment_mean` | float | Avg VADER compound score across headlines that day (0 if no headlines) |
| `sentiment_pos_ratio` | float | Fraction of headlines that were positive (compound ≥ 0.05) |
| `sentiment_neg_ratio` | float | Fraction of headlines that were negative (compound ≤ −0.05) |
| `headline_count` | int | Number of headlines that day (0 if none) |
| `label` | 0/1 | **Target variable** — 1 if next-day close > today's close, else 0 |

### Functions

---

#### `_load_prices(ticker)` / `_load_headlines(ticker)` — private

Simple loaders. `_load_prices` exits with an error if the file doesn't exist (you must run `ingest.py` first). `_load_headlines` silently returns an empty DataFrame if no headlines exist — a ticker with no news just gets neutral sentiment.

```
load_prices("AAPL"):
    read data/raw/AAPL_prices.csv
    if file missing → print error and exit
    normalize the date index to midnight (strip time/timezone)
    return DataFrame

load_headlines("AAPL"):
    read data/raw/AAPL_headlines.csv
    if file missing → return empty DataFrame (no crash)
    return DataFrame
```

---

#### `_compute_sentiment_features(headlines_df)` — private

Scores every headline with VADER and compresses all headlines for a given day into four summary numbers.

**What is VADER?** A rule-based sentiment tool built for short text (news titles, tweets). It returns a `compound` score from −1.0 (most negative) to +1.0 (most positive) based on a dictionary of ~7,500 words with sentiment weights.

```
compute_sentiment_features(headlines_df):
    for each headline:
        compound = VADER.polarity_scores(headline)["compound"]
        # e.g. "Apple surges to record high" → +0.72
        # e.g. "Apple faces antitrust probe" → -0.54

    group headlines by date:
        sentiment_mean     = average compound score
        sentiment_pos_ratio = % of headlines with compound >= 0.05
        sentiment_neg_ratio = % of headlines with compound <= -0.05
        headline_count     = total headlines that day

    return one row per date
```

---

#### `_compute_rsi(closes, window=14)` — private

Computes the Relative Strength Index — a momentum indicator that measures whether a stock has been overbought or oversold. RSI above 70 suggests the stock may be due for a pullback; below 30 suggests a potential bounce.

```
compute_rsi(closes, window=14):
    delta = daily change in close price

    gains = delta where positive, else 0
    losses = |delta| where negative, else 0

    avg_gain = exponential moving average of gains over 14 days
    avg_loss = exponential moving average of losses over 14 days

    RS  = avg_gain / avg_loss
    RSI = 100 - (100 / (1 + RS))

    # RS = 3.0 → RSI = 75 (overbought territory)
    # RS = 0.5 → RSI = 33 (oversold territory)
    return RSI series
```

---

#### `_compute_technical_features(prices_df)` — private

Computes all price-based features for every trading day. These encode the short- and medium-term trend of the stock in a form the model can learn from.

```
compute_technical_features(prices_df):
    price_change   = (close - prev_close) / prev_close   # daily return
    ma5            = rolling mean of close over 5 days
    ma10           = rolling mean of close over 10 days
    ma20           = rolling mean of close over 20 days
    price_above_ma5 = 1 if close > ma5, else 0           # is trend up?
    rsi14          = compute_rsi(close, window=14)
    volume_change  = (volume - prev_volume) / prev_volume

    # Note: MA20 and RSI14 need 20 days to warm up.
    # The first ~19 rows will be NaN and get dropped in build_features().
    return DataFrame with all features, indexed by date
```

---

#### `build_features(ticker)` — **public**

Orchestrates the full pipeline for one ticker: loads data, computes features, joins on date, attaches labels, drops incomplete rows.

```
build_features("AAPL"):
    prices   = load_prices("AAPL")
    headlines = load_headlines("AAPL")

    technical = compute_technical_features(prices)
    sentiment = compute_sentiment_features(headlines)

    # Left join on date: every trading day is kept.
    # Days with no headlines get sentiment filled with 0 (neutral).
    df = technical.join(sentiment, on=date, how="left")
    df.fill_na(sentiment columns, value=0)

    # Label: did the stock close higher the NEXT trading day?
    next_close = prices["Close"] shifted forward by 1 row
    label = 1 if next_close > close, else 0
    # Last row has no next_close → label = NaN → gets dropped

    # Drop warmup rows (NaN technicals) and last row (NaN label)
    df = df.dropna()

    return df  # ~10 rows per ticker with 30 days of price history
```

---

#### `build_all_features(tickers=None)` — **public**

Runs `build_features()` for every ticker found in `data/raw/` and concatenates the results into one combined CSV.

```
build_all_features():
    tickers = find all *_prices.csv files in data/raw/
              extract ticker names → ["AAPL", "MSFT", "TSLA"]

    for each ticker:
        df = build_features(ticker)

    combined = stack all DataFrames vertically
    save to data/processed/features.csv
    print label distribution (how many 0s vs 1s)
    return combined
```

---

## Project Structure

```
sentimentflow/
├── src/
│   ├── ingest.py       — fetch headlines + price data       ✅ done
│   ├── features.py     — build feature matrix               ✅ done
│   ├── train.py        — train and save models
│   ├── evaluate.py     — metrics + visualizations
│   └── predict.py      — inference entrypoint
├── data/
│   ├── raw/            — fetched data (gitignored)
│   └── processed/      — feature matrices (gitignored)
├── notebooks/
│   └── exploration.ipynb
├── models/             — saved model artifacts (gitignored)
├── DEVLOG.md           — decision log
└── requirements.txt
```

---

## DEVLOG

See [DEVLOG.md](DEVLOG.md) for dated decision entries.

---

## Author

Sedly Hernandez — Florida International University, B.S. Computer Science
