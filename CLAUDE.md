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
- Data ingestion: scrape/fetch financial news headlines (NewsAPI or
  yfinance + newspaper3k)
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
| VADER / TextBlob | v1 | Rule-based sentiment scoring |
| yfinance | v1 | Stock price data |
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

- **Headlines:** NewsAPI (free tier) or `newspaper3k` scraping financial sites
- **Price data:** `yfinance` — free, reliable, 3+ years of historical OHLCV
- **Reddit sentiment (optional v1+):** PRAW (Reddit API) — WSB, stocks subreddits
- **Ground truth labels:** derived from yfinance — did close[t+1] > close[t]?

---

## Key Decisions Made (with rationale)

**Why financial NLP and not something else?**
Touches the full ML stack (data engineering, classical ML, deep learning, NLP,
deployment) in one project. Domain is well-documented with real papers to cite.
Specific enough to own, broad enough to keep building for months.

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

**Active version:** v1 — not started  
**Next action:** Initialize repo structure, create venv, pin initial
dependencies, write first README draft, make first commit.