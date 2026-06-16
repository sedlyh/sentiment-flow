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
