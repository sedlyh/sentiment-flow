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
# → Prediction: UP | Confidence: 0.67 | Based on 14 headlines (2024-01-15)
```

---

## Architecture

```
Financial News (NewsAPI / scraper)
         │
         ▼
   Sentiment Scoring          Price Data (yfinance)
   (VADER / TextBlob)                │
         │                           │
         └──────────┬────────────────┘
                    ▼
           Feature Engineering
       (sentiment scores + RSI + MA)
                    │
                    ▼
            Trained Classifier
        (Logistic Regression v1 /
          FinBERT fine-tuned v2)
                    │
                    ▼
          Prediction + Confidence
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

- **Python 3.13** — actual runtime version (3.11+ compatible)
- **yfinance** — historical OHLCV price data
- **NewsAPI** — financial news headlines (free tier, 30-day window)
- **VADER / TextBlob** — rule-based sentiment scoring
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
# 1. Fetch raw data for a ticker
python src/ingest.py --ticker AAPL --days 30

# 2. Build the feature matrix (coming soon)
python src/features.py

# 3. Train models (coming soon)
python src/train.py

# 4. Run a prediction (coming soon)
python src/predict.py --ticker AAPL
```

To build a larger training dataset, run step 1 across multiple tickers before running step 2:

```bash
python src/ingest.py --ticker MSFT --days 30
python src/ingest.py --ticker TSLA --days 30
python src/ingest.py --ticker NVDA --days 30
# features.py will automatically combine all tickers in data/raw/
```

---

## src/ingest.py

The data ingestion layer. Pulls raw data from two sources and saves CSVs to `data/raw/`.

**Price data — `data/raw/{TICKER}_prices.csv`**

Fetched from [yfinance](https://github.com/ranaroussi/yfinance). Each row is one trading day with columns:

| Column | Description |
|--------|-------------|
| `Date` | Trading date (YYYY-MM-DD) |
| `Open` | Price at market open |
| `High` | Intraday high |
| `Low` | Intraday low |
| `Close` | Price at market close — used to compute the prediction label |
| `Volume` | Number of shares traded |

**Headlines — `data/raw/{TICKER}_headlines.csv`**

Fetched from the [NewsAPI](https://newsapi.org) `/everything` endpoint, searched by company name (not ticker symbol — e.g. `"Apple"` not `"AAPL"`, which yields far better coverage). Up to 300 articles per run (3 pages × 100).

| Column | Description |
|--------|-------------|
| `date` | Publish date (YYYY-MM-DD) |
| `headline` | Article title |
| `source` | Publication name (e.g. Reuters, CNBC) |
| `url` | Article URL |
| `ticker` | Ticker symbol — used as join key in features.py |

**NewsAPI free tier note:** Headlines are limited to the past 30 days. `--days` accepts any value but is capped at 30 automatically with a warning. Price data has no such limit.

**Public API** (importable from other modules):

```python
from src.ingest import fetch_prices, fetch_headlines

prices_df   = fetch_prices("AAPL", days=30)
headlines_df = fetch_headlines("AAPL", days=30, api_key="...")
```

---

## Project Structure

```
sentimentflow/
├── src/
│   ├── ingest.py       — fetch headlines + price data  ✅ done
│   ├── features.py     — build feature matrix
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
