"""
predict.py — next-day stock direction prediction for a single ticker.

Loads saved model artifacts from models/, fetches the last 90 days of price
and headline data directly in memory (does not overwrite training data in
data/raw/), computes features, and outputs a direction prediction with
confidence score and the top signals that drove it.

Usage:
    python src/predict.py --ticker AAPL
    python src/predict.py --ticker MSFT
"""

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

from features import _compute_sentiment_features, _compute_technical_features
from ingest import _build_gdelt_query, _get_company_name

MODELS_DIR = Path("models")

# 90 days gives us 60+ trading days — well above the 20-day warmup needed
# for MA20 and RSI14, with enough recent headlines for a meaningful sentiment signal.
LOOKBACK_DAYS = 90


# ---------------------------------------------------------------------------
# Data fetching (in-memory — never writes to data/raw/)
# ---------------------------------------------------------------------------

def _fetch_prices(ticker: str) -> pd.DataFrame:
    """Pull the last LOOKBACK_DAYS of OHLCV data from yfinance, in memory."""
    end   = date.today()
    start = end - timedelta(days=LOOKBACK_DAYS)

    df = yf.Ticker(ticker).history(start=start.isoformat(), end=end.isoformat())

    if df.empty:
        print(f"[predict] Error: No price data for '{ticker}'. Check the symbol.", file=sys.stderr)
        sys.exit(1)

    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index = df.index.tz_localize(None).normalize()
    df.index.name = "Date"
    return df


def _fetch_headlines(ticker: str) -> pd.DataFrame:
    """Pull the last LOOKBACK_DAYS of GDELT headlines, in memory."""
    from google.cloud import bigquery

    end     = date.today()
    start   = end - timedelta(days=LOOKBACK_DAYS)
    company = _get_company_name(ticker)

    project_id = os.environ.get("GCP_PROJECT_ID")
    try:
        client = bigquery.Client(project=project_id)
    except Exception as exc:
        print(f"[predict] Error: Could not connect to BigQuery — {exc}", file=sys.stderr)
        sys.exit(1)

    query = _build_gdelt_query(company, ticker, start.isoformat(), end.isoformat())

    try:
        results = client.query(query).result()
    except Exception as exc:
        print(f"[predict] Error: BigQuery query failed — {exc}", file=sys.stderr)
        sys.exit(1)

    rows = []
    for row in results:
        raw_date = str(row["DATE"])
        try:
            article_date = datetime.strptime(raw_date[:8], "%Y%m%d").date().isoformat()
        except ValueError:
            continue
        raw_tone = row["V2Tone"] or ""
        try:
            tone = float(raw_tone.split(",")[0])
        except (ValueError, IndexError):
            tone = 0.0
        rows.append({"date": article_date, "tone": tone})

    if not rows:
        print(f"[predict] Warning: No headlines found for '{ticker}' — sentiment features will be 0.")
        return pd.DataFrame(columns=["date", "tone"])

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------

def _build_latest_row(ticker: str) -> tuple[pd.Series, str]:
    """
    Fetch fresh price and headline data, compute the feature vector for the
    most recent trading day, and return it as a Series alongside the date string.

    This is the prediction target: today's features → tomorrow's direction.
    """
    print(f"[predict] Fetching price data for {ticker}...")
    prices_df = _fetch_prices(ticker)

    print(f"[predict] Fetching headlines from GDELT...")
    headlines_df = _fetch_headlines(ticker)

    print(f"[predict] Computing features...")
    technical = _compute_technical_features(prices_df)
    sentiment = _compute_sentiment_features(headlines_df)

    df = technical.join(sentiment, how="left")
    df[["sentiment_mean", "sentiment_pos_ratio", "sentiment_neg_ratio"]] = (
        df[["sentiment_mean", "sentiment_pos_ratio", "sentiment_neg_ratio"]].fillna(0.0)
    )
    df["headline_count"] = df["headline_count"].fillna(0).astype(int)

    # Drop warmup rows (rolling windows need history) — keep the final row intact.
    # Unlike build_features() in features.py, we do NOT compute a label here.
    # The last row is the current day — its "next day" is what we're predicting.
    warmup_cols = ["price_change", "price_to_ma5", "price_to_ma10", "price_to_ma20", "rsi14"]
    df = df.dropna(subset=warmup_cols)

    if df.empty:
        print(
            f"[predict] Error: Not enough price history for {ticker}. "
            "Need at least 20 trading days.",
            file=sys.stderr,
        )
        sys.exit(1)

    latest      = df.iloc[-1]
    latest_date = df.index[-1].strftime("%Y-%m-%d")
    return latest, latest_date


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _top_signals(lr, feature_cols: list[str], X_scaled_row) -> list[str]:
    """
    Return the top 3 features by absolute contribution to this prediction.

    LR contribution = coefficient × scaled feature value. A positive value
    pushed the model toward UP; negative pushed it toward DOWN.
    """
    contributions = lr.coef_[0] * X_scaled_row
    ranked = sorted(range(len(contributions)), key=lambda i: abs(contributions[i]), reverse=True)
    signals = []
    for i in ranked[:3]:
        sign = "+" if contributions[i] > 0 else ""
        signals.append(f"{feature_cols[i]} ({sign}{contributions[i]:.2f})")
    return signals


def predict(ticker: str) -> dict:
    """
    Full prediction pipeline for one ticker.

    Returns a dict: ticker, date, prediction, confidence, prob_up, prob_down, signals.
    """
    required = [
        MODELS_DIR / "logistic_regression.joblib",
        MODELS_DIR / "scaler.joblib",
        MODELS_DIR / "feature_columns.json",
    ]
    for path in required:
        if not path.exists():
            print(f"[predict] Error: {path} not found. Run train.py first.", file=sys.stderr)
            sys.exit(1)

    lr     = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)

    latest, latest_date = _build_latest_row(ticker)

    missing = [c for c in feature_cols if c not in latest.index]
    if missing:
        print(f"[predict] Error: Feature vector is missing columns: {missing}", file=sys.stderr)
        sys.exit(1)

    X        = pd.DataFrame([latest[feature_cols].values], columns=feature_cols)
    X_scaled = scaler.transform(X)

    prediction_int = int(lr.predict(X_scaled)[0])
    proba          = lr.predict_proba(X_scaled)[0]   # [P(DOWN), P(UP)]
    label          = "UP" if prediction_int == 1 else "DOWN"
    confidence     = float(max(proba))

    return {
        "ticker":     ticker,
        "date":       latest_date,
        "prediction": label,
        "confidence": confidence,
        "prob_up":    float(proba[1]),
        "prob_down":  float(proba[0]),
        "signals":    _top_signals(lr, feature_cols, X_scaled[0]),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Predict next-day stock price direction for a ticker."
    )
    parser.add_argument("--ticker", required=True, type=str, help="Stock ticker symbol, e.g. AAPL")
    args   = parser.parse_args()
    ticker = args.ticker.upper()

    result = predict(ticker)

    arrow = "▲" if result["prediction"] == "UP" else "▼"
    print(f"\n{'═' * 44}")
    print(f"  SentimentFlow v1 — {ticker}")
    print(f"{'═' * 44}")
    print(f"  Based on:    {result['date']} market close")
    print(f"  Prediction:  {arrow}  {result['prediction']}")
    print(f"  Confidence:  {result['confidence'] * 100:.1f}%")
    print(f"  P(UP):       {result['prob_up'] * 100:.1f}%"
          f"   P(DOWN): {result['prob_down'] * 100:.1f}%")
    print(f"\n  Top signals driving this prediction:")
    for signal in result["signals"]:
        print(f"    · {signal}")
    print(f"{'═' * 44}\n")


if __name__ == "__main__":
    main()
