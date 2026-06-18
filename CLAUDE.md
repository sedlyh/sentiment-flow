# CLAUDE.md — SentimentFlow

> This file is the single source of truth for the SentimentFlow project.
> It was architected in a Claude.ai session (claude-sonnet-4-6) and this file
> bridges that context into every Claude Code session. Read this fully before
> touching any code.

---

## What This Project Is

**SentimentFlow** is a real-time market sentiment analysis engine that predicts
stock price movement direction (up/down next day) using financial news headlines
and social media sentiment as input signals.

This is a **portfolio project** built to be resume-ready and defensible in
interviews at AI/ML companies (Anthropic, OpenAI, etc.). It is not a tutorial
or homework assignment. Every decision should reflect production-quality thinking.

**Elevator pitch (30 seconds):**
> "I built an NLP pipeline that ingests financial news and Reddit sentiment in
> real time, trains a transformer-based classifier to predict next-day price
> movement direction for S&P 500 stocks, exposes it as a REST API, and includes
> a live dashboard. Trained on 3 years of historical data."

---

## Owner

- **Developer:** Sedly Hernandez
- **School:** Florida International University — B.S. Computer Science
- **Relevant background:** AWS experience (Lambda, API Gateway, RDS, Cognito,
  S3, CloudWatch, IAM, SAM, CodePipeline) from prior project BizLedger Pro.
  Python proficiency. Familiar with ML basics: linear regression, gradient
  descent, NumPy. No prior deep learning or NLP experience at project start.
- **Learning style:** Mixed — theory explained in context of building, not
  before. Learn by doing, not by reading.

---

## Build Philosophy

- Every version must be **functional and shippable** before moving to the next.
- No skipping steps. v1 must work before v2 starts.
- Git discipline from day one: meaningful commit messages, feature branches,
  PRs even when solo. The commit history itself is part of the portfolio.
- Prefer understanding over abstraction. Don't use a library without knowing
  what it's replacing.
- When in doubt, build the simpler thing first, then improve it.
- README and DEVLOG.md must stay up to date. A recruiter reading the repo
  should understand exactly what it does and how it was built.

---

## Version Roadmap

### v1 — Classical ML Baseline (Weeks 1–3)
**Goal:** End-to-end pipeline, no deep learning yet. Prove the concept works.

**What to build:**
- Data ingestion: GDELT GKG via BigQuery for headlines + tone scores,
  yfinance for price data. CLI: `python src/ingest.py --ticker AAPL --start 2022-01-01`
- Feature engineering: sentiment scores via VADER or TextBlob, technical
  indicators (moving averages, RSI, volume delta)
- Labels: binary — did the stock close higher the next day? (1/0)
- Models: Logistic Regression + Random Forest (scikit-learn)
- Evaluation: accuracy, precision, recall, F1, confusion matrix
- Output: a script that takes a ticker symbol and outputs a prediction

**Definition of done for v1:**
- `python predict.py --ticker AAPL` returns a prediction with confidence
- All code committed, README explains what the model does and its accuracy
- At least one matplotlib visualization (feature importance or confusion matrix)

**Concepts learned in v1:**
- Data pipelines, feature engineering, train/test split, cross-validation,
  classification metrics, overfitting vs underfitting, scikit-learn API

---

### v2 — Deep Learning with FinBERT (Weeks 4–7)
**Goal:** Replace classical model with a fine-tuned transformer. Learn NLP properly.

**What to build:**
- Fine-tune FinBERT (HuggingFace `ProsusAI/finbert`) on financial headlines
  labeled with our price movement ground truth
- PyTorch training loop: dataloaders, loss function, optimizer, scheduler
- MLflow for experiment tracking: log hyperparameters, metrics, artifacts
- Compare v2 accuracy vs v1 baseline — document the delta

**Definition of done for v2:**
- Fine-tuned model saved and versioned with MLflow
- Training curves plotted (loss vs epoch)
- README updated with v2 results and comparison table
- `mlflow ui` shows experiment history

**Concepts learned in v2:**
- Transformers, tokenization, attention (conceptually), transfer learning,
  fine-tuning, PyTorch DataLoader, training loops, experiment tracking,
  model versioning

**Known v1 weaknesses to address in v2:**
- **DOWN signal is weak.** v1 LR ends up biased toward predicting UP (69% recall
  on UP days, only 32% on DOWN days). The model learned that UP is the safer guess
  because the dataset is slightly UP-skewed (52.6% of days). v2 should explore
  class weighting (`class_weight="balanced"` or equivalent in PyTorch) and add
  features that specifically capture bearish signals (e.g. negative sentiment
  streak length, RSI divergence, volume spike on down days).
- **GDELT tone is a noisy sentiment proxy.** GDELT V2Tone is computed by their
  pipeline on the full article — it is not specifically financial sentiment. FinBERT
  fine-tuned on our labeled headlines will produce a far stronger sentiment signal.
- **Technical features use ratio-based MAs (price/MA) not raw MAs.** This was
  fixed in v1 and must be preserved in v2. Do NOT revert to raw MA values.
  Ratio features are scale-invariant and generalize across tickers regardless of
  price level. This decision is recorded here so it is not undone in future sessions.

---

### v3 — Production System (Weeks 8–12)
**Goal:** Make it real. Deploy it. Make it live.

**What to build:**
- FastAPI REST endpoint: `POST /predict` accepts ticker + date range, returns
  prediction + confidence + top contributing headlines
- Docker container for the API
- Deploy to AWS (Lambda with container image OR EC2 — decide at build time
  based on model size)
- Live data ingestion: scheduled fetch of headlines (AWS EventBridge or cron)
- Streamlit dashboard: enter a ticker, see prediction, confidence gauge,
  recent headlines that drove the prediction
- CI/CD: GitHub Actions — lint, test, build Docker image, push to ECR on merge

**Definition of done for v3:**
- Public URL that anyone can hit (or clear instructions for local Docker run)
- GitHub Actions badge in README showing build status
- Dashboard deployed (Streamlit Cloud is fine)
- End-to-end: new headline ingested → model predicts → dashboard updates

**Concepts learned in v3:**
- REST API design, containerization, cloud deployment, CI/CD pipelines,
  infrastructure as code basics, real-time data pipelines

---

### v4 — Research Tier (Ongoing, no deadline)
Optional extensions that push this toward grad school / research portfolio:

- Multi-modal input: combine headlines + earnings call transcripts +
  price chart image embeddings
- Backtesting framework: simulate trades based on predictions, report
  Sharpe ratio and drawdown
- Attention visualization: show which tokens drove the prediction (SHAP or
  BertViz)
- Short writeup / blog post explaining the architecture and results
- Comparison against baseline: beat buy-and-hold? Beat random? Be honest.

---

## Repository Structure (target by v1 completion)

```
sentimentflow/
├── CLAUDE.md               ← this file
├── README.md               ← project overview, results, how to run
├── DEVLOG.md               ← decision log, dated entries
├── .gitignore
├── requirements.txt        ← pinned dependencies
├── data/
│   ├── raw/                ← scraped headlines, price data (gitignored if large)
│   └── processed/          ← feature matrices, labeled datasets
├── notebooks/
│   └── exploration.ipynb   ← EDA, visualizations, experiments
├── src/
│   ├── ingest.py           ← data fetching and storage
│   ├── features.py         ← feature engineering pipeline
│   ├── train.py            ← model training script
│   ├── evaluate.py         ← metrics and visualizations
│   └── predict.py          ← inference entrypoint
├── models/                 ← saved model artifacts (gitignored if large, use MLflow)
├── api/
│   └── main.py             ← FastAPI app (v3)
├── dashboard/
│   └── app.py              ← Streamlit app (v3)
├── tests/                  ← unit tests (add as you build)
├── .github/
│   └── workflows/
│       └── ci.yml          ← GitHub Actions (v3)
└── Dockerfile              ← (v3)
```

---

## Git Workflow

- `main` — always stable, always runnable
- `dev` — active development branch
- Feature branches: `feature/data-ingestion`, `feature/finbert-finetuning`, etc.
- Commit messages: imperative, specific. "Add VADER sentiment scoring to
  features.py" not "update code"
- Tag each version completion: `git tag v1.0`, `git tag v2.0`
- Every PR (even solo) gets a one-paragraph description of what changed and why

---

## Tech Stack by Version

| Tool | Version Introduced | Purpose |
|---|---|---|
| Python 3.11+ | v1 | Core language |
| Git + GitHub | v1 | Versioning, portfolio visibility |
| venv | v1 | Dependency isolation |
| NumPy | v1 | Numerical operations |
| Pandas | v1 | Data manipulation |
| Matplotlib / Seaborn | v1 | Visualization |
| scikit-learn | v1 | Classical ML models |
| VADER / TextBlob | v1 | Rule-based sentiment scoring on GDELT tone scores |
| yfinance | v1 | Stock price data + ground truth labels |
| GDELT GKG (BigQuery) | v1 | Financial news headlines + pre-extracted tone |
| google-cloud-bigquery | v1 | Python client for BigQuery queries |
| python-dotenv | v1 | Environment variable management (.env) |
| HuggingFace Transformers | v2 | FinBERT tokenizer + model |
| PyTorch | v2 | Fine-tuning training loop |
| MLflow | v2 | Experiment tracking, model registry |
| FastAPI | v3 | REST API |
| Docker | v3 | Containerization |
| AWS (Lambda or EC2, S3, ECR, EventBridge) | v3 | Cloud deployment |
| GitHub Actions | v3 | CI/CD |
| Streamlit | v3 | Live dashboard |

---

## Data Sources

- **Headlines + sentiment:** GDELT GKG (Global Knowledge Graph) via Google BigQuery
  — table: `gdelt-bq.gdeltv2.gkg`, updated every 15 minutes, free up to 1TB/month,
  history back to 2013. Provides pre-extracted tone scores and financial theme tags
  per article (ECON_STOCKMARKET, ECON_EARNINGSREPORT, BUS_MERGERS, etc.).
- **Price data:** `yfinance` — free, reliable, 3+ years of historical OHLCV.
  Also the source of ground truth labels.
- **Ground truth labels:** derived from yfinance — did close[t+1] > close[t]?
- **Reddit sentiment (optional v2+):** PRAW (Reddit API) — WSB, stocks subreddits.

### GDELT Query Strategy
- Filter `V2Themes` for financial signals: `ECON_STOCKMARKET`, `ECON_EARNINGSREPORT`,
  `BUS_MERGERS`, `ECON_BANKRUPTCY`, `ECON_INFLATION`
- Filter `V2Organizations` or `V2Persons` for company/ticker mention
- Parse `V2Tone` first value (comma-separated) as float sentiment score
- Parse `DATE` from GDELT format `YYYYMMDDHHMMSS` → `YYYY-MM-DD`
- Aggregate daily: mean tone score + article count per ticker per day
- Auth: `GOOGLE_APPLICATION_CREDENTIALS` env var → service account JSON key

### Why GDELT over NewsAPI
NewsAPI free tier caps at 30 days of history — not viable for a 3-year training
dataset. GDELT provides the same data (headlines, tone, source) going back to 2013,
is completely free, has no rate limits on BigQuery queries, and is used in published
academic research on news-based stock prediction. This is a more credible data
source to cite in interviews and on the resume.

---

## Key Decisions Made (with rationale)

**Why financial NLP and not something else?**
Touches the full ML stack (data engineering, classical ML, deep learning, NLP,
deployment) in one project. Domain is well-documented with real papers to cite.
Specific enough to own, broad enough to keep building for months.

**Why GDELT via BigQuery and not NewsAPI?**
NewsAPI free tier caps at 30 days of history — completely unviable for a 3-year
training dataset. GDELT is free, has no rate limits, goes back to 2013, provides
pre-extracted tone scores and financial theme tags, and is used in published
academic research. Querying it via BigQuery is a real data engineering skill.
NewsAPI was the initial implementation and was replaced in the first iteration
of ingest.py — this decision is documented here so future sessions don't revert it.

**Why FinBERT and not general BERT?**
FinBERT was pre-trained on financial text (Reuters, Bloomberg, financial filings).
Fine-tuning it on our task will outperform general BERT with less data. It's also
a credible technical choice that shows domain awareness in interviews.

**Why classical ML first (v1) before deep learning (v2)?**
Forces understanding of feature engineering, baseline performance, and evaluation
metrics before adding the complexity of transformers. Also gives a comparison
baseline which makes the deep learning results more meaningful.

**Why FastAPI over Flask?**
Async support, automatic OpenAPI docs, type hints via Pydantic. Industry standard
for ML APIs in 2025+.

**Why Streamlit for dashboard?**
Fastest path to a visual demo. Recruiters and interviewers can see it work
without reading code. Can be replaced with React in v4 if desired.

---

## Change Log

| Date | Change | Reason |
|---|---|---|
| 2026-06-17 | Replaced NewsAPI with GDELT via BigQuery in ingest.py | NewsAPI free tier only goes 30 days back — not viable for 3-year training set |
| 2026-06-17 | ingest.py --days flag replaced with --start / --end date flags | GDELT has no day cap, date ranges are more precise and explicit |
| 2026-06-17 | Replaced raw MA features (ma5/ma10/ma20) with ratio features (price_to_ma5/10/20) | Raw MA values are not comparable across tickers (AAPL at $150 vs NVDA at $500). Ratios are scale-invariant and generalize. |
| 2026-06-17 | Expanded training set from 1 ticker (AAPL) to 5 (AAPL, MSFT, TSLA, NVDA, GOOGL) | Single-ticker model memorized AAPL-specific patterns. 5 tickers = 6,220 rows and generalizable cross-ticker signal. |

---

---

## What Claude Code Should Help With

- Writing and reviewing code for any component listed in this file
- Debugging data pipeline issues, model training errors, API bugs
- Explaining concepts as they come up during building (not in isolation)
- Reviewing commits and suggesting improvements
- Writing tests for new functionality
- Keeping README.md and DEVLOG.md entries accurate and professional

## What Claude Code Should NOT Do

- Skip a version or suggest jumping ahead before v(n) is functionally complete
- Add dependencies not in the stack above without explaining why
- Overengineer v1 — keep it simple, make it work, then improve
- Write code that Sedly doesn't understand. If a block is complex, explain it.

---

## Current Status

**Active version:** v1 — in progress
**Completed:**
- Project architecture designed
- CLAUDE.md written and committed
- ingest.py v1 built with NewsAPI (deprecated)
- ingest.py v2 rewritten with GDELT via BigQuery (current)

**Next action:** Set up Google Cloud service account, enable BigQuery API,
set GOOGLE_APPLICATION_CREDENTIALS in .env, run first ingest to confirm
GDELT data is pulling correctly for a test ticker (AAPL, last 3 years).