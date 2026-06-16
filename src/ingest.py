"""
ingest.py — fetch raw price data and news headlines for a ticker.

Usage:
    python src/ingest.py --ticker AAPL --days 30

Outputs:
    data/raw/{TICKER}_prices.csv    — daily OHLCV from yfinance
    data/raw/{TICKER}_headlines.csv — headlines from NewsAPI
"""

import argparse
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

RAW_DIR = Path("data/raw")

# Legal suffixes to strip from company names before sending to NewsAPI.
# "Apple Inc." → "Apple" yields much better search coverage than the full legal name.
_LEGAL_SUFFIXES = [
    "Corporation", "Incorporated", "Inc.", "Inc", "Corp.", "Corp",
    "Ltd.", "Ltd", "Co.", "Co", "LLC", "L.L.C.", "PLC", "plc",
]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _get_company_name(ticker: str) -> str:
    """Return a clean company name for use in NewsAPI queries."""
    try:
        info = yf.Ticker(ticker).info
        name = info.get("longName") or info.get("shortName") or ticker
    except Exception:
        return ticker

    for suffix in _LEGAL_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)].rstrip(" ,.")
    return name.strip()


def _query_newsapi(
    query: str,
    from_date: str,
    to_date: str,
    api_key: str,
    page: int = 1,
) -> list[dict]:
    """
    Make one paginated request to the NewsAPI /everything endpoint.

    Returns the list of article dicts, or [] on any error.
    NewsAPI free tier: max 100 articles per page, max 30 days back.
    """
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "from": from_date,
        "to": to_date,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 100,
        "page": page,
        "apiKey": api_key,
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
    except requests.exceptions.RequestException as exc:
        print(f"[ingest] Warning: NewsAPI request failed — {exc}", file=sys.stderr)
        return []

    if resp.status_code == 401:
        print(
            "[ingest] Error: NEWSAPI_KEY is invalid or expired. Check your .env file.",
            file=sys.stderr,
        )
        sys.exit(1)

    if resp.status_code == 429:
        print(
            "[ingest] Warning: NewsAPI rate limit hit. Using articles collected so far.",
            file=sys.stderr,
        )
        return []

    if resp.status_code >= 500:
        print(
            f"[ingest] Warning: NewsAPI server error (HTTP {resp.status_code}). Skipping.",
            file=sys.stderr,
        )
        return []

    data = resp.json()
    return data.get("articles", [])


# ---------------------------------------------------------------------------
# Public functions (importable from features.py and train.py)
# ---------------------------------------------------------------------------

def fetch_prices(ticker: str, days: int = 30) -> pd.DataFrame:
    """
    Pull daily OHLCV price history from yfinance and save to data/raw/.

    Args:
        ticker: Stock symbol, e.g. "AAPL"
        days:   Number of calendar days to look back (yfinance has no 30-day cap)

    Returns:
        DataFrame with columns [Open, High, Low, Close, Volume], DatetimeIndex.
    """
    print(f"[ingest] Fetching price data for {ticker} (last {days} days)...")

    tk = yf.Ticker(ticker)
    df = tk.history(period=f"{days}d")

    if df.empty:
        print(
            f"[ingest] Error: No price data found for ticker '{ticker}'. "
            "Check the symbol and try again.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Keep only the standard OHLCV columns yfinance returns
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    # yfinance returns a tz-aware index; strip tz so dates save as plain YYYY-MM-DD
    df.index = df.index.tz_localize(None).normalize()
    df.index.name = "Date"

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"{ticker}_prices.csv"
    df.to_csv(out, date_format="%Y-%m-%d")

    print(f"[ingest] Got {len(df)} trading days. Saved to {out}")
    return df


def fetch_headlines(
    ticker: str,
    days: int = 30,
    api_key: str | None = None,
) -> pd.DataFrame:
    """
    Fetch financial news headlines from NewsAPI and save to data/raw/.

    NewsAPI free tier only returns articles up to 30 days old — days is capped
    at 30 automatically. To build a larger training set, call this for multiple
    tickers and concatenate the resulting CSVs in features.py.

    Args:
        ticker:  Stock symbol, e.g. "AAPL"
        days:    Lookback window in days (capped at 30 for free tier)
        api_key: NewsAPI key — loaded from NEWSAPI_KEY env var if not passed

    Returns:
        DataFrame with columns [date, headline, source, url, ticker].
        Returns an empty DataFrame (same columns) if no headlines are found.
    """
    COLUMNS = ["date", "headline", "source", "url", "ticker"]

    if days > 30:
        print(
            f"[ingest] Warning: NewsAPI free tier only goes back 30 days. "
            f"Capping --days at 30 (you passed {days}).",
            file=sys.stderr,
        )
        days = 30

    today = date.today()
    from_date = (today - timedelta(days=days)).isoformat()
    to_date = today.isoformat()

    print(f"[ingest] Looking up company name for {ticker}...")
    company = _get_company_name(ticker)

    print(f'[ingest] Searching NewsAPI for "{company}" from {from_date} to {to_date}')

    articles = []
    for page in range(1, 4):  # max 3 pages = 300 articles
        batch = _query_newsapi(company, from_date, to_date, api_key, page=page)
        print(f"[ingest] Page {page}: fetched {len(batch)} articles")
        articles.extend(batch)
        if len(batch) < 100:
            break  # last page — no point requesting further

    if not articles:
        print(
            f"[ingest] Warning: No headlines found for '{company}' in the last {days} days.",
            file=sys.stderr,
        )
        return pd.DataFrame(columns=COLUMNS)

    rows = []
    for article in articles:
        headline = article.get("title")
        if not headline or headline == "[Removed]":
            continue

        published_at = article.get("publishedAt", "")
        try:
            # NewsAPI returns ISO 8601 UTC timestamps: "2026-06-14T14:30:00Z"
            article_date = datetime.strptime(published_at, "%Y-%m-%dT%H:%M:%SZ").date().isoformat()
        except (ValueError, TypeError):
            article_date = ""

        source = (article.get("source") or {}).get("name", "")
        url = article.get("url", "")

        rows.append({
            "date": article_date,
            "headline": headline,
            "source": source,
            "url": url,
            "ticker": ticker,
        })

    df = pd.DataFrame(rows, columns=COLUMNS)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"{ticker}_headlines.csv"
    df.to_csv(out, index=False)

    print(f"[ingest] Total: {len(df)} headlines. Saved to {out}")
    return df


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Fetch raw price data and news headlines for a stock ticker."
    )
    parser.add_argument("--ticker", required=True, type=str, help="Stock ticker symbol, e.g. AAPL")
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Lookback window in days (default: 30; NewsAPI free tier caps at 30 for headlines)",
    )
    args = parser.parse_args()

    ticker = args.ticker.upper()

    api_key = os.environ.get("NEWSAPI_KEY")
    if not api_key:
        print(
            "[ingest] Error: NEWSAPI_KEY not found in environment. "
            "Add it to your .env file. See .env.example for the format.",
            file=sys.stderr,
        )
        sys.exit(1)

    fetch_prices(ticker, days=args.days)
    print()
    fetch_headlines(ticker, days=args.days, api_key=api_key)
    print()
    print("[ingest] Done.")


if __name__ == "__main__":
    main()
