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

**Honest metric comparison:** The 0.618 F1 and 0.529 baseline in the table above measure different things — F1 for the model, accuracy for the baseline. An apples-to-apples comparison: the always-UP baseline has UP-class F1 ≈ 0.69 (precision ≈ 0.53, recall = 1.0), which is higher than LR's 0.618. On accuracy (0.525 vs 0.529), the baseline also edges LR. However, on **weighted F1** — which accounts for both UP and DOWN classes — LR (≈0.50) substantially outperforms the baseline (≈0.37), because the baseline gets zero credit for DOWN prediction while LR catches ~30% of DOWN days.

The cleaner summary: v1 proves the pipeline works and demonstrates the model extracts some directional signal (particularly DOWN signal the baseline has none of). It does not decisively beat the trivial baseline on any single metric. That gap motivates v2.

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

## The Machine Learning, Explained

This section teaches every concept applied in v1 — not as a summary of what was built, but as a ground-up explanation of why each decision was made and how each piece works. If you are reading this as someone learning ML through building, start here.

---

### The Problem Type: Binary Classification

Machine learning problems fall into a few broad categories. This project solves **binary classification** — given a set of input signals about a stock on a given day, predict one of two outcomes: UP (the stock closes higher tomorrow) or DOWN (it closes lower or flat).

The alternative is regression: predict the exact closing price tomorrow. That sounds more ambitious, but it's actually less useful for a directional bet. A regression model that predicts $189.23 when the actual price is $190.01 has made a very small error in absolute terms — but on the question "should I buy this?", being 78 cents off gives you no useful information. A classifier that says "72% chance this goes up" is directly actionable.

In scikit-learn, binary classifiers expose two methods:

```python
model.predict(X)         # → 0 or 1 (DOWN or UP)
model.predict_proba(X)   # → [[P(DOWN), P(UP)]] for each row
```

`predict_proba` is where the confidence percentage in `predict.py` comes from. `max(proba)` is the probability the model assigns to whichever direction it chose.

---

### Supervised Learning and the Label

This is **supervised learning**: you provide the model with labeled training examples — pairs of (input features, correct answer) — and the model learns a mapping from inputs to answers. The "correct answer" is called the **label** (also: target, ground truth).

In `features.py`, the label is constructed as:

```python
next_close = prices_df["Close"].shift(-1)
df["label"] = (
    (next_close > prices_df["Close"])
    .astype(float)
    .where(next_close.notna())
    .astype("Int64")
)
```

`shift(-1)` moves the Close series one row forward, so row `t`'s `next_close` is row `t+1`'s actual closing price. If tomorrow closes higher than today, label = 1 (UP). Otherwise 0 (DOWN).

The `.where(next_close.notna())` handles the last row: after shifting, the final row has no `next_close` because there is no row `t+1`. Rather than letting a comparison against NaN silently produce False (which would mislabel the last day as DOWN), `.where()` preserves the comparison result only where `next_close` exists — making the last row NaN instead. `df.dropna()` then removes it. This is a subtle but important correctness detail.

---

### Feature Engineering: Turning Raw Data Into Signals

Raw data is useless to most ML models in its original form. A closing price of $195 tells the model nothing in isolation — is that cheap or expensive? Is it trending up or down? **Feature engineering** transforms raw data into signals that carry actual predictive meaning.

#### Daily Return (`price_change`)

```python
df["price_change"] = close.pct_change()
```

`pct_change()` computes `(today − yesterday) / yesterday`. This gives you the daily return as a decimal — 0.023 means the stock moved up 2.3% today. This is more informative than the raw price level because it is comparable across tickers: a $2 move on a $10 stock and a $2 move on a $500 stock are completely different events. Returns are comparable.

#### Moving Averages — and Why We Use Ratios, Not Raw Values

A **moving average** smooths out short-term noise to reveal the underlying price trend. The 5-day moving average at day `t` is the mean closing price over the last 5 trading days:

```
MA5[t] = (close[t] + close[t-1] + close[t-2] + close[t-3] + close[t-4]) / 5
```

The key design decision here is that we do **not** use raw MA values as features. We use ratios:

```python
df["price_to_ma5"]  = close / ma5
df["price_to_ma10"] = close / ma10
df["price_to_ma20"] = close / ma20
```

Why ratios? Raw MA values are scale-dependent. AAPL's 20-day MA might be $180 while NVDA's is $900. If you train on both tickers, the model sees completely different number ranges for the same underlying concept ("price near its moving average"). The model has no way to know that AAPL at $182 and NVDA at $918 represent the same relative condition — both 1% above their MA.

The ratio fixes this. `price_to_ma20 = 1.02` means "the stock is 2% above its 20-day moving average" — the same signal regardless of whether the stock costs $10 or $1000. This is called **scale invariance**, and it is why these features generalize across tickers.

Three windows give the model a view of momentum at multiple time horizons: MA5 (short-term, noise-sensitive), MA10 (medium-term), MA20 (longer-term trend). A stock that is above all three MAs is in a different state than one above MA5 but below MA20.

`price_above_ma5` is the binary version of `price_to_ma5 > 1` — a simpler momentum signal: is the stock above or below its 5-day average right now?

**Warmup period**: MA20 needs 20 consecutive days of price history before it can compute a valid value. The first 19 rows in any ticker's history will have NaN for the MA20 features. `build_features()` drops these rows with `df.dropna()`.

#### RSI: Relative Strength Index

RSI is a **momentum oscillator** — it measures not the direction of price movement but the speed and consistency of recent gains versus losses. Invented by J. Welles Wilder in 1978, it is one of the most widely-used signals in technical analysis.

The formula:

```
RSI = 100 − (100 / (1 + RS))
RS  = Average Gain over last 14 days / Average Loss over last 14 days
```

This produces a value between 0 and 100. The traditional interpretation:
- RSI > 70: the stock has been rising strongly — potentially **overbought**, a reversal candidate
- RSI < 30: the stock has been falling — potentially **oversold**, a bounce candidate
- RSI ≈ 50: neutral momentum

The implementation uses **Wilder's exponential weighted moving average** rather than a simple average:

```python
def _compute_rsi(closes: pd.Series, window: int = 14) -> pd.Series:
    delta    = closes.diff()
    gain     = delta.clip(lower=0)    # positive price moves only; negatives → 0
    loss     = -delta.clip(upper=0)   # negative price moves, made positive
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    rs       = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))
```

`clip(lower=0)` zeroes out negative price moves so `gain` contains only up-days. `clip(upper=0)` zeroes out positive moves, and the negation makes `loss` the magnitude of down-days.

`ewm(com=window-1)` is the EWM (exponentially weighted mean) with a center-of-mass of 13, which matches Wilder's original smoothing constant. EWM gives more weight to recent observations — a move yesterday matters more than a move 13 days ago. This makes RSI responsive to recent momentum shifts rather than treating all 14 days equally.

RSI14 needs 14 days of history, but since MA20 already enforces a 20-day warmup, that covers it.

#### Volume Change

```python
df["volume_change"] = volume.pct_change()
```

The same daily-return pattern applied to shares traded. Volume spikes can precede large price moves — unusual volume suggests institutional activity (a big fund buying or selling). This is a weak signal in isolation but adds context alongside price features. A 3% price drop on 5× normal volume tells a different story than the same drop on average volume.

#### Sentiment Features

The sentiment data comes from GDELT's pre-computed `V2Tone` field — a continuous score where positive means positive news coverage and negative means negative coverage. These scores are pre-computed by GDELT's own pipeline over the full article text. We just aggregate them into four daily signals:

```python
"sentiment_mean":      group["tone"].mean()
"sentiment_pos_ratio": (group["tone"] > 0).sum() / n
"sentiment_neg_ratio": (group["tone"] < 0).sum() / n
"headline_count":      n
```

`sentiment_mean` captures the average tone. But averages can be misleading — three mildly positive articles and two strongly negative ones might average near zero while representing genuinely mixed news. That is why `pos_ratio` and `neg_ratio` also exist: they capture the distribution of direction, not just the center.

`headline_count` is a signal in itself. A day with 40 articles is newsier than a day with 2. High article counts during negative tone periods may correlate with market panic, which can precede selling pressure.

**Missing data**: trading days with no GDELT coverage get all sentiment features filled with 0 — the neutral assumption. This is reasonable as a default: no news coverage implies no additional signal, so sentiment stays at neutral. It introduces some noise, but it is far better than dropping those trading days entirely.

---

### The Train/Test Split: Why Time Ordering Matters

In most ML textbooks, you randomly shuffle the data and split it 80/20 into train and test. **Do not do this with financial time series.** Here is why.

Imagine your dataset has these rows (simplified):

```
2024-01-01  features_A  label=1
2024-01-02  features_B  label=0
2024-01-03  features_C  label=1   ← what if this lands in training?
...
2025-06-01  features_Z  label=0
```

The label for `2024-01-03` is "did the close on 2024-01-04 exceed the close on 2024-01-03?" If a random shuffle puts 2024-01-03 in training and 2024-01-04 in training too, the model was effectively trained using information it would not have had at prediction time on 2024-01-03 (it could not know 2024-01-04's closing price yet). This is called **data leakage** — future information contaminating the training process. The model appears to perform well on evaluation but fails completely in real use, because the patterns it learned are not causally available at prediction time.

`train.py` enforces a strict chronological split:

```python
def _time_split(df: pd.DataFrame, test_size: float):
    n     = len(df)
    split = int(n * (1 - test_size))
    return df.iloc[:split].copy(), df.iloc[split:].copy()
```

The oldest 80% of rows go to training. The newest 20% — dates the model never saw during training — form the test set. This simulates real deployment: the model trains on historical data and is evaluated on truly future data it never touched.

---

### StandardScaler: Putting All Features on Equal Footing

Logistic Regression works by computing a weighted sum of features:

```
score = w₀ + w₁·x₁ + w₂·x₂ + ··· + w₁₁·x₁₁
```

If `sentiment_mean` ranges from −10 to +10, and `price_to_ma5` ranges from 0.97 to 1.03, then `sentiment_mean` naturally dominates the score by a factor of roughly 100 — not because it is more informative, but because its numbers are bigger. The model's optimizer has to counteract this by learning a very small weight for `sentiment_mean`, which makes convergence slow and unstable.

**StandardScaler** fixes this by transforming each feature to have mean 0 and standard deviation 1:

```
x_scaled = (x − mean) / std
```

After scaling, a value of +2.0 in any feature means "this observation is 2 standard deviations above average" — a comparable statement regardless of the original scale of the feature. Every feature enters the model on equal footing, and the learned weights reflect true importance rather than raw magnitude.

The scaler must be **fit on the training set only**:

```python
scaler          = StandardScaler()
X_train_scaled  = scaler.fit_transform(X_train)  # learns mean + std from train
X_test_scaled   = scaler.transform(X_test)        # applies those same stats to test
```

`fit_transform` on the training set computes and stores the mean and standard deviation for each feature, then scales. `transform` on the test set applies those same stored statistics — it does not recompute from the test data.

Why does this matter? If you fit the scaler on the full dataset (train + test combined), the mean and std values are influenced by test-set data. When those statistics are then used to scale training features, test-set information has leaked into the training process. Fit on train, transform both.

Random Forest does not mathematically require scaling — decision trees split on thresholds, not weighted sums — but it receives the scaled data here for consistency and to preserve the option of comparing LR and RF predictions on the same input.

---

### The Majority-Class Baseline

Before training any model, `train.py` computes how well you can do with no model at all:

```python
majority_class = int(y_train.mode()[0])
baseline_acc   = (y_test == majority_class).mean()
```

If you always predict the most common class — UP, because stocks close higher on about 52.9% of trading days — you get 52.9% accuracy for free, with zero modeling effort. This is your **majority-class baseline**. Any model you build must meaningfully beat this to justify its existence.

A critical note on metric comparisons: the baseline's accuracy (0.529) and a model's F1 (0.618) are different metrics and cannot be directly compared to declare a winner. The correct comparison computes the same metric for both:

| | Accuracy | UP-class F1 | Weighted F1 |
|--|--|--|--|
| Always predict UP | 0.529 | ~0.69 | ~0.37 |
| Logistic Regression | 0.525 | 0.618 | ~0.50 |

The always-UP baseline achieves higher UP-class F1 (it gets perfect recall on UP days by definition) and higher accuracy. But its weighted F1 — which averages performance on both UP and DOWN — is far lower, because it gets zero credit on DOWN days. LR, by catching ~30% of DOWN days, earns substantially better weighted F1.

The honest summary: v1 shows the model extracts *some* directional signal, particularly on DOWN days the baseline cannot see at all. It does not decisively beat the trivial baseline on any single metric, and that gap is exactly what motivates v2.

---

### Logistic Regression

Despite the name, Logistic Regression is a **classification model**, not a regression model. It is one of the most important algorithms in machine learning — linear, interpretable, and often surprisingly strong when the underlying signal is linear (or close to it).

#### The Sigmoid Function

For each input feature vector `x`, Logistic Regression computes a linear combination of the features:

```
z = w₀ + w₁·x₁ + w₂·x₂ + ··· + w₁₁·x₁₁
```

Then applies the **sigmoid function** to squash `z` into a probability between 0 and 1:

```
P(UP) = 1 / (1 + e^(−z))
```

The sigmoid has a characteristic S-curve. For very negative `z` it approaches 0, for very positive `z` it approaches 1, and at `z = 0` it outputs exactly 0.5. The **decision boundary** is where `z = 0` — the line in feature space where the model is perfectly uncertain. Points on the UP side of that line get `P(UP) > 0.5`, points on the DOWN side get `P(UP) < 0.5`.

The model predicts UP when `P(UP) > 0.5`. The confidence reported in `predict.py` is `max(P(UP), P(DOWN))` — how certain the model is about whichever direction it chose.

#### How the Model Learns: Cross-Entropy Loss

Training finds the weights `w` that minimize **binary cross-entropy loss** over the training set:

```
Loss = −[y · log(P(UP)) + (1−y) · log(1−P(UP))]
```

When the true label is 1 (UP) and the model predicts `P(UP) = 0.95`, loss = −log(0.95) ≈ 0.05. Small. When the true label is 1 but the model predicts `P(UP) = 0.05`, loss = −log(0.05) ≈ 3.0. Very large. The logarithm penalizes confident wrong predictions severely, which forces the model to avoid extreme certainty on examples it is likely to be wrong about.

Gradient descent adjusts the weights in the direction that reduces the loss, iterating until convergence (`max_iter=1000` allows up to 1000 passes through the data).

#### L2 Regularization

scikit-learn's `LogisticRegression` applies **L2 regularization** by default. It adds a penalty term to the loss function that discourages large weights:

```
Penalized Loss = Loss + (1/C) · (w₁² + w₂² + ··· + w₁₁²)
```

The `C` parameter (default 1.0) controls the tradeoff: smaller `C` means stronger regularization, which means the penalty for large weights is heavier, which pushes all weights toward zero. The model is forced to find a simpler boundary using smaller coefficients.

Why does this matter on financial data? Financial signals are noisy. A high-weight model can fit the training noise precisely — it found that a specific combination of features predicted UP on historical data. But that specific combination was partially noise, and on unseen test data it fails. Regularization resists this by keeping the model's weights small, which prevents it from memorizing noise.

This is the same intuition behind L2 regularization in linear regression (where it is called Ridge regression). The math is: by squaring the weights in the penalty, L2 shrinks all weights proportionally toward zero but never exactly to zero, so every feature retains some influence.

#### How `predict.py` Reads the Model's Reasoning

After training, `lr.coef_[0]` is the learned weight vector — one weight per feature. Each weight represents how strongly that feature pushes the prediction toward UP (positive weight) or DOWN (negative weight), when the feature is above its average value.

For a specific prediction, `predict.py` computes:

```python
contributions = lr.coef_[0] * X_scaled_row
```

This is the elementwise product of the weight vector and the scaled feature values for this prediction. The result tells you not just which features matter in general (the weights alone), but which features are actually active on this particular day. A feature with a large weight has low influence if its value happens to be near the mean that day.

The top 3 by absolute value are reported as the "signals driving this prediction." A positive sign means that feature pushed the model toward UP; negative means it pushed toward DOWN.

---

### Random Forest

Random Forest is an **ensemble method** — it builds many independent decision trees and combines their predictions. The combination is more accurate than any single tree.

#### Decision Trees

A decision tree is a sequence of if/else questions about your input features:

```
Is RSI14 > 65?
├── Yes → Is sentiment_mean > 1.5?
│         ├── Yes → predict DOWN  (overbought + mixed news)
│         └── No  → predict UP
└── No  → Is price_to_ma20 < 0.97?
          ├── Yes → predict DOWN  (price below trend)
          └── No  → predict UP
```

Each split is chosen by finding the feature and threshold that best separates UP rows from DOWN rows in the training data — maximizing **Gini impurity reduction**. Gini impurity measures how mixed the classes are in a node: 0 means all one class (pure), 0.5 means a 50/50 split (maximally impure). The best split is the one that most reduces impurity across the two resulting child nodes.

A single deep tree (allowed to split until every leaf is pure) memorizes the training data exactly — it achieves 0% training error but generalizes poorly because it has learned noise as if it were signal. This is overfitting.

#### Bagging: Bootstrap Aggregation

Random Forest creates `n_estimators=200` trees. Each tree is trained on a **bootstrap sample** — a random draw of training rows **with replacement**, the same size as the original training set. "With replacement" means the same row can be selected multiple times in one bootstrap sample, and roughly 37% of rows will not appear at all in any given tree's training data (these are called out-of-bag samples).

Each tree is trained on a slightly different subset of the data, so each tree makes different mistakes. To predict a new point, all 200 trees vote. The majority wins. The variance of the average over many independent trees is much lower than the variance of any single tree — errors in different directions cancel out. This is the core benefit of ensemble methods: **variance reduction**.

With `n_jobs=-1`, scikit-learn trains all 200 trees in parallel across all available CPU cores.

#### Feature Subsampling

At each split point in each tree, Random Forest only considers a random subset of features rather than all 11. The default is `sqrt(n_features)` ≈ 3 features per split. This forces diversity: if one feature is very predictive (say, `rsi14` on a particular market regime), it will not appear at every split in every tree. Different trees specialize in different subsets of features, further decorrelating their errors and making the ensemble more robust.

Without feature subsampling you would get 200 very similar trees (all dominated by the same strong feature), which provides little variance reduction. The feature subsampling is what distinguishes a Random Forest from just "many decision trees on the same data."

#### Feature Importance

After training, `rf.feature_importances_` gives one importance score per feature. This score measures the total **Gini impurity reduction** contributed by that feature across all splits in all 200 trees, normalized to sum to 1. A high importance means that feature was used in many high-impact splits.

```python
importances = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values()
```

The red dashed line on the importance chart marks `1 / n_features` — what each feature's importance would be if all features were equally useful. Features above that line carry more than their fair share of the predictive signal.

---

### Evaluation Metrics

A single number like accuracy hides a lot of information about what a model is actually doing. Here is what each metric tells you and why several metrics together matter.

#### The Confusion Matrix

For a binary classifier, there are four possible outcomes for every prediction:

|  | Predicted DOWN | Predicted UP |
|--|--|--|
| **Actual DOWN** | True Negative (TN) | False Positive (FP) |
| **Actual UP** | False Negative (FN) | True Positive (TP) |

- **TP** (True Positive): correctly predicted UP on a day the stock actually went up
- **TN** (True Negative): correctly predicted DOWN on a day it actually went down
- **FP** (False Positive): predicted UP but the stock went down (false alarm)
- **FN** (False Negative): predicted DOWN but the stock went up (missed move)

Every evaluation metric is derived from these four numbers.

#### Accuracy

```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

"Of all predictions, how many were correct?" This is the most intuitive metric but the most dangerous one when classes are imbalanced. On this dataset, UP occurs ~53% of the time. A model that always predicts UP achieves 53% accuracy — with zero intelligence. Accuracy alone cannot distinguish a smart model from a trivial one.

#### Precision

```
Precision = TP / (TP + FP)
```

"Of all the times we predicted UP, what fraction were actually UP?" High precision means few false alarms. If your model is selective about when it says UP, and it's usually right when it does, precision is high. A model that only predicts UP when it's extremely confident might achieve 80% precision — but it will miss most UP days.

#### Recall

```
Recall = TP / (TP + FN)
```

"Of all the actual UP days, what fraction did we catch?" High recall means few missed opportunities. The always-UP baseline achieves 100% recall by definition — it never misses an UP day, because it predicts UP every day. But it also flags every DOWN day as UP, so its precision is terrible.

Precision and recall trade off against each other. Moving the decision threshold (the probability cutoff for predicting UP) changes the balance: a lower threshold creates more UP predictions, raising recall but lowering precision.

#### F1 Score

```
F1 = 2 · (Precision · Recall) / (Precision + Recall)
```

The harmonic mean of precision and recall. The harmonic mean penalizes extreme imbalances more than the arithmetic mean: a model with 100% recall and 10% precision gets F1 = 0.18, not 55%. This makes F1 a more honest single-number summary for imbalanced problems.

The always-UP baseline: precision ≈ 0.53 (the UP rate), recall = 1.0, F1 = 2(0.53) / (1 + 0.53) ≈ 0.69. This is the right number to compare against a model's F1.

#### Weighted F1

When you care about performance on both classes — UP and DOWN — weighted F1 averages the per-class F1 scores, weighting by class frequency. This is what scikit-learn's `classification_report` shows in the "weighted avg" row. It penalizes the always-UP baseline harshly because the baseline has F1 = 0 on the DOWN class. On weighted F1, LR (≈0.50) substantially beats the baseline (≈0.37).

#### Why the Model Has UP-Bias

```
DOWN recall: ~30%    ← we miss most DOWN days
UP   recall: ~73%    ← we catch most UP days
```

The model is biased toward predicting UP. Three compounding reasons:

1. **Label distribution**: UP occurs 52.6% of the time in training data. The model sees more UP examples and learns that UP is the safer default guess.
2. **Sentiment features are UP-skewed**: GDELT sources publish more positive news than negative on most days about major corporations. Positive earnings, product launches, and market optimism dominate. Bearish signals (bankruptcy, sell-off, regulatory action) are rarer in the data. The model learns that `sentiment_mean > 0` correlates with UP more than `sentiment_mean < 0` correlates with DOWN.
3. **The asymmetry of financial media**: Bad news gets heavy brief coverage; good news gets sustained incremental coverage. Negative tone spikes are sharp and brief, making them harder to correlate with the label over a daily aggregation window.

This UP-bias is the primary weakness v2 targets. FinBERT — trained specifically on financial text — produces sentiment scores that are more calibrated to distinguish bullish from bearish financial language than GDELT's generic tone scores.

---

### Why Logistic Regression Beats Random Forest Here

Final v1 result: LR F1 0.618, RF F1 0.528.

This is counterintuitive. Random Forest is generally considered a more powerful algorithm — it can fit non-linear decision boundaries that LR cannot. So why does the simpler model win?

The answer is the **bias-variance tradeoff**.

Every ML model makes two types of errors:
- **Bias**: systematic errors from oversimplification. A model that assumes a linear boundary (LR) will be wrong when the true pattern is curved. High bias = underfitting.
- **Variance**: sensitivity to noise in the training set. A model that fits 200 trees to every quirk in the data will learn patterns that are noise, not signal. High variance = overfitting.

Total error = Bias² + Variance + irreducible noise. There is no free lunch: reducing bias generally increases variance, and vice versa.

Financial data is **high-noise**. The true signal (sentiment and price momentum weakly correlating with next-day direction) is buried under random market fluctuations, macro events, and large institutional moves that no feature set can predict. In this environment, a high-variance model like Random Forest is at a structural disadvantage — it has enough capacity to fit the noise, and it does. The patterns it memorized from training data don't repeat on the test data.

Logistic Regression with L2 regularization is intentionally constrained. It can only learn a linear boundary, and regularization further limits how large its weights can grow. This bias makes it wrong on complex training examples — but those complex examples are often noise, not signal. On the test set, LR's generalization beats RF's memorization.

The lesson: **the right model is the one that matches the signal complexity of your domain, not the most powerful model available.** In noisy domains with weak linear signals, simpler regularized models often outperform complex ones. This is a recurring theme in financial ML and in any domain where the signal-to-noise ratio is low.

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
