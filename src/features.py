"""
features.py — build the labeled feature matrix from raw price and headline data.

Loads CSVs from data/raw/, computes sentiment scores and technical indicators,
attaches next-day price movement labels, and saves the result to data/processed/.

Usage:
    python src/features.py                  # process all tickers in data/raw/
    python src/features.py --ticker AAPL    # process one ticker

Output:
    data/processed/features.csv — one row per (ticker, trading day), ready for train.py
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _load_prices(ticker: str) -> pd.DataFrame:
    path = RAW_DIR / f"{ticker}_prices.csv"
    if not path.exists():
        print(f"[features] Error: {path} not found. Run ingest.py first.", file=sys.stderr)
        sys.exit(1)
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    df.index = df.index.normalize()
    return df


def _load_headlines(ticker: str) -> pd.DataFrame:
    path = RAW_DIR / f"{ticker}_headlines.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "headline", "source", "url", "tone", "ticker"])
    return pd.read_csv(path)


def _compute_sentiment_features(headlines_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate GDELT tone scores to one row per date.

    GDELT V2Tone is a continuous score where positive = positive news coverage
    and negative = negative coverage. Unlike VADER (which scored raw text),
    this score is pre-computed by GDELT for each article — we just aggregate it.

    Returns a DataFrame indexed by date with columns:
        sentiment_mean, sentiment_pos_ratio, sentiment_neg_ratio, headline_count
    """
    if headlines_df.empty or "tone" not in headlines_df.columns:
        return pd.DataFrame(
            columns=["sentiment_mean", "sentiment_pos_ratio", "sentiment_neg_ratio", "headline_count"]
        )

    headlines_df = headlines_df.dropna(subset=["tone", "date"]).copy()
    headlines_df["tone"] = pd.to_numeric(headlines_df["tone"], errors="coerce")
    headlines_df = headlines_df.dropna(subset=["tone"])

    def aggregate(group):
        n = len(group)
        return pd.Series({
            "sentiment_mean":     group["tone"].mean(),
            "sentiment_pos_ratio": (group["tone"] > 0).sum() / n,
            "sentiment_neg_ratio": (group["tone"] < 0).sum() / n,
            "headline_count":     n,
        })

    sentiment = headlines_df.groupby("date").apply(aggregate)
    sentiment.index = pd.to_datetime(sentiment.index)
    return sentiment


def _compute_rsi(closes: pd.Series, window: int = 14) -> pd.Series:
    """
    Wilder's RSI using exponential weighted moving average.

    RSI = 100 - (100 / (1 + avg_gain / avg_loss)) over `window` days.
    Values near 70+ signal overbought, near 30- signal oversold.
    """
    delta = closes.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def _compute_technical_features(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute price-based features from OHLCV data.

    All features are computed on the Close price unless noted.
    Moving averages and RSI require a warmup period — early rows will be NaN
    and are dropped later in build_features().
    """
    df = pd.DataFrame(index=prices_df.index)

    close = prices_df["Close"]
    volume = prices_df["Volume"]

    # Daily return: how much did the price move today vs yesterday?
    df["price_change"] = close.pct_change()

    # Moving average ratios: price / MA instead of raw MA value.
    # A ratio of 1.02 means "2% above the moving average" — the same signal
    # regardless of whether the stock is at $15 or $500. Raw MA values vary
    # wildly across tickers and make the feature space incomparable.
    ma5  = close.rolling(5).mean()
    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()
    df["price_to_ma5"]  = close / ma5
    df["price_to_ma10"] = close / ma10
    df["price_to_ma20"] = close / ma20

    # Is today's close above the 5-day moving average? (momentum signal)
    df["price_above_ma5"] = (close > ma5).astype(int)

    # RSI: momentum oscillator — how strong is the current price trend?
    df["rsi14"] = _compute_rsi(close, window=14)

    # Volume change: unusual volume can precede big price moves
    df["volume_change"] = volume.pct_change()

    # Keep the raw close for computing the label; train.py will drop it
    df["close"] = close

    return df


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def build_features(ticker: str) -> pd.DataFrame:
    """
    Build the full feature matrix for one ticker.

    Joins sentiment features (from headlines) with technical features (from
    prices) on date, fills missing sentiment with 0 (neutral), computes the
    binary next-day direction label, and drops incomplete rows.

    Args:
        ticker: Stock symbol, e.g. "AAPL"

    Returns:
        DataFrame with one row per trading day, ready for train.py.
        Columns: ticker, date, sentiment_*, price_change, ma*, price_above_ma5,
                 rsi14, volume_change, close, label
    """
    print(f"[features] Processing {ticker}...")

    prices_df = _load_prices(ticker)
    headlines_df = _load_headlines(ticker)

    technical = _compute_technical_features(prices_df)
    sentiment = _compute_sentiment_features(headlines_df)

    # Left join: keep all trading days, fill days with no headlines as neutral
    df = technical.join(sentiment, how="left")
    df[["sentiment_mean", "sentiment_pos_ratio", "sentiment_neg_ratio"]] = (
        df[["sentiment_mean", "sentiment_pos_ratio", "sentiment_neg_ratio"]].fillna(0.0)
    )
    df["headline_count"] = df["headline_count"].fillna(0).astype(int)

    # Label: did the stock close higher the next trading day?
    # shift(-1) looks one row ahead. NaN > float evaluates to False in pandas (not NaN),
    # so we cast to float first — .where() then replaces the last row with NaN properly.
    next_close = prices_df["Close"].shift(-1)
    df["label"] = (
        (next_close > prices_df["Close"])
        .astype(float)
        .where(next_close.notna())
        .astype("Int64")
    )

    # Drop rows with NaN technical indicators (warmup period) or missing label (last row)
    before = len(df)
    df = df.dropna()
    dropped = before - len(df)

    df.insert(0, "ticker", ticker)
    df.index.name = "date"
    df = df.reset_index()

    print(f"[features] {ticker}: {len(df)} labeled rows ({dropped} dropped — warmup + last row)")

    if len(df) == 0:
        print(
            f"[features] Warning: no usable rows for {ticker}. "
            "You need more price history. Try ingesting more tickers to widen the dataset.",
            file=sys.stderr,
        )

    return df


def build_all_features(tickers: list[str] | None = None) -> pd.DataFrame:
    """
    Build and combine feature matrices for all tickers in data/raw/.

    If `tickers` is None, auto-detects all tickers from *_prices.csv files.
    Saves the combined result to data/processed/features.csv.

    Returns:
        Combined DataFrame across all tickers.
    """
    if tickers is None:
        price_files = sorted(RAW_DIR.glob("*_prices.csv"))
        if not price_files:
            print("[features] Error: no price files found in data/raw/. Run ingest.py first.", file=sys.stderr)
            sys.exit(1)
        tickers = [f.stem.replace("_prices", "") for f in price_files]

    print(f"[features] Tickers found: {tickers}")

    frames = [build_features(t) for t in tickers]
    frames = [f for f in frames if not f.empty]

    if not frames:
        print("[features] Error: no usable data across any ticker.", file=sys.stderr)
        sys.exit(1)

    combined = pd.concat(frames, ignore_index=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "features.csv"
    combined.to_csv(out, index=False)

    print(f"\n[features] Done. {len(combined)} total rows across {len(tickers)} ticker(s).")
    print(f"[features] Saved to {out}")
    print(f"[features] Label distribution:\n{combined['label'].value_counts().to_string()}")

    return combined


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build the labeled feature matrix from raw price and headline data."
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Process a single ticker (default: all tickers found in data/raw/)",
    )
    args = parser.parse_args()

    if args.ticker:
        df = build_features(args.ticker.upper())
        if not df.empty:
            PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            out = PROCESSED_DIR / "features.csv"
            df.to_csv(out, index=False)
            print(f"\n[features] Saved to {out}")
            print(f"[features] Label distribution:\n{df['label'].value_counts().to_string()}")
    else:
        build_all_features()


if __name__ == "__main__":
    main()
