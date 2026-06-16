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

- **Python 3.11**
- **yfinance** — historical OHLCV price data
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
```

Optional — if using NewsAPI for headlines:
```bash
cp .env.example .env
# Add your NEWSAPI_KEY to .env
```

---

## Usage (v1)

```bash
# Fetch data and train models
python src/ingest.py --ticker AAPL --years 3
python src/features.py
python src/train.py

# Run a prediction
python src/predict.py --ticker AAPL
```

---

## Project Structure

```
sentimentflow/
├── src/
│   ├── ingest.py       — fetch headlines + price data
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
