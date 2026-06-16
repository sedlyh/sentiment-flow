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

**Next:** Create venv, install dependencies, start `src/ingest.py`.
