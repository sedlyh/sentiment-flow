"""
ingest.py — fetch raw price data and news headlines for a ticker.

Price data:  yfinance (no date limit)
Headlines:   GDELT GKG (Global Knowledge Graph) via Google BigQuery
             Table: gdelt-bq.gdeltv2.gkg
             Covers global news from 2015 onwards — no 30-day cap.

Usage:
    python src/ingest.py --ticker AAPL
    python src/ingest.py --ticker AAPL --start 2023-01-01 --end 2026-01-01

Outputs:
    data/raw/{TICKER}_prices.csv    — daily OHLCV from yfinance
    data/raw/{TICKER}_headlines.csv — articles from GDELT with tone scores

Requirements:
    yfinance, google-cloud-bigquery, pandas, python-dotenv
    Auth: set GOOGLE_APPLICATION_CREDENTIALS in .env to point at a
    GCP service account JSON key file with BigQuery read permissions.
"""

import argparse
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

RAW_DIR = Path("data/raw")

# Legal suffixes to strip from company names before searching GDELT.
# "Apple Inc." → "Apple" gives better entity match coverage.
_LEGAL_SUFFIXES = [
    "Corporation", "Incorporated", "Inc.", "Inc", "Corp.", "Corp",
    "Ltd.", "Ltd", "Co.", "Co", "LLC", "L.L.C.", "PLC", "plc",
]

# Financial themes to filter on in GDELT's V2Themes field.
# Each article must mention at least one of these to be included.
_GDELT_THEMES = [
    "ECON_STOCKMARKET",
    "ECON_EARNINGSREPORT",
    "BUS_MERGERS",
    "ECON_BANKRUPTCY",
    "ECON_INFLATION",
]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _get_company_name(ticker: str) -> str:
    """Return a clean company name for use in GDELT entity searches."""
    try:
        info = yf.Ticker(ticker).info
        name = info.get("longName") or info.get("shortName") or ticker
    except Exception:
        return ticker

    for suffix in _LEGAL_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)].rstrip(" ,.")
    return name.strip()


def _build_gdelt_query(
    company: str,
    ticker: str,
    start_date: str,
    end_date: str,
) -> str:
    """
    Build the BigQuery SQL query for GDELT GKG.

    GDELT stores DATE as a STRING in YYYYMMDDHHMMSS format (e.g. "20230615143000").
    String comparison works correctly here because the format is zero-padded
    and lexicographically sortable.

    V2Organizations and V2Persons are semicolon-delimited entity lists.
    We use LOWER + LIKE for a case-insensitive substring match.

    V2Themes is a semicolon-delimited list of theme codes. We check for any
    of our target financial themes with LIKE.
    """
    # Convert YYYY-MM-DD → YYYYMMDDHHMMSS bounds for the DATE column
    gdelt_start = start_date.replace("-", "") + "000000"
    gdelt_end   = end_date.replace("-", "") + "235959"

    # Strip single quotes to prevent SQL injection from company/ticker values
    company_safe = company.replace("'", "")
    ticker_safe  = ticker.replace("'", "")

    theme_clauses = "\n                OR ".join(
        f"V2Themes LIKE '%{t}%'" for t in _GDELT_THEMES
    )

    return f"""
        SELECT
            DATE,
            SourceCommonName,
            DocumentIdentifier,
            V2Tone,
            V2Themes
        FROM `gdelt-bq.gdeltv2.gkg`
        WHERE
            DATE >= '{gdelt_start}'
            AND DATE <= '{gdelt_end}'
            AND (
                LOWER(V2Organizations) LIKE LOWER('%{company_safe}%')
                OR LOWER(V2Persons)    LIKE LOWER('%{company_safe}%')
                OR LOWER(V2Organizations) LIKE LOWER('%{ticker_safe}%')
            )
            AND (
                {theme_clauses}
            )
        LIMIT 100000
    """


# ---------------------------------------------------------------------------
# Public functions (importable from features.py and train.py)
# ---------------------------------------------------------------------------

def fetch_prices(ticker: str, days: int = 30) -> pd.DataFrame:
    """
    Pull daily OHLCV price history from yfinance and save to data/raw/.

    Args:
        ticker: Stock symbol, e.g. "AAPL"
        days:   Number of calendar days to look back (yfinance has no date cap)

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
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """
    Fetch financial news articles from GDELT GKG via Google BigQuery.

    GDELT (Global Database of Events, Language, and Tone) monitors news
    worldwide from 2015 onwards — no 30-day cap. Each row in the GKG table
    represents one article. V2Tone is GDELT's own tone score (positive = good
    news, negative = bad news), so no external sentiment scoring is needed here.

    Note: GDELT GKG does not store article titles. The 'headline' column in
    the output CSV contains the article URL (DocumentIdentifier). The tone
    column carries the sentiment signal; features.py uses it directly.

    Args:
        ticker:     Stock symbol, e.g. "AAPL"
        start_date: Inclusive start date as "YYYY-MM-DD". Defaults to 3 years ago.
        end_date:   Inclusive end date as "YYYY-MM-DD". Defaults to today.

    Returns:
        DataFrame with columns [date, headline, source, url, tone, ticker].
        Returns an empty DataFrame (same columns) if no articles are found.
    """
    from google.cloud import bigquery  # imported here so the module loads without GCP installed

    COLUMNS = ["date", "headline", "source", "url", "tone", "ticker"]

    today = date.today()
    if end_date is None:
        end_date = today.isoformat()
    if start_date is None:
        start_date = (today - timedelta(days=365 * 3)).isoformat()

    print(f"[ingest] Looking up company name for {ticker}...")
    company = _get_company_name(ticker)

    print(f'[ingest] Querying GDELT for "{company}" / "{ticker}" from {start_date} to {end_date}...')

    try:
        client = bigquery.Client()
    except Exception as exc:
        print(
            f"[ingest] Error: Could not initialize BigQuery client — {exc}\n"
            "Ensure GOOGLE_APPLICATION_CREDENTIALS is set in your .env file "
            "and points to a valid service account JSON key.",
            file=sys.stderr,
        )
        sys.exit(1)

    query = _build_gdelt_query(company, ticker, start_date, end_date)

    try:
        query_job = client.query(query)
        results = query_job.result()
    except Exception as exc:
        print(f"[ingest] Error: BigQuery query failed — {exc}", file=sys.stderr)
        sys.exit(1)

    rows = []
    for row in results:
        # DATE is a STRING in YYYYMMDDHHMMSS format — take first 8 chars for the date
        raw_date = str(row["DATE"])
        try:
            article_date = datetime.strptime(raw_date[:8], "%Y%m%d").date().isoformat()
        except ValueError:
            article_date = ""

        # V2Tone is comma-delimited; the first value is the overall tone score
        raw_tone = row["V2Tone"] or ""
        try:
            tone = float(raw_tone.split(",")[0])
        except (ValueError, IndexError):
            tone = 0.0

        source = row["SourceCommonName"] or ""
        url    = row["DocumentIdentifier"] or ""

        rows.append({
            "date":     article_date,
            "headline": url,   # GDELT GKG has no article text; URL identifies the article
            "source":   source,
            "url":      url,
            "tone":     tone,
            "ticker":   ticker,
        })

    if not rows:
        print(
            f"[ingest] Warning: No articles found for '{company}' between {start_date} and {end_date}.",
            file=sys.stderr,
        )
        return pd.DataFrame(columns=COLUMNS)

    df = pd.DataFrame(rows, columns=COLUMNS)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"{ticker}_headlines.csv"
    df.to_csv(out, index=False)

    print(f"[ingest] Total: {len(df)} articles from {df['date'].min()} to {df['date'].max()}. Saved to {out}")
    return df


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main():
    load_dotenv()

    today = date.today().isoformat()
    three_years_ago = (date.today() - timedelta(days=365 * 3)).isoformat()

    parser = argparse.ArgumentParser(
        description="Fetch raw price data and news headlines for a stock ticker."
    )
    parser.add_argument("--ticker", required=True, type=str, help="Stock ticker symbol, e.g. AAPL")
    parser.add_argument(
        "--start",
        type=str,
        default=three_years_ago,
        help=f"Start date for headlines as YYYY-MM-DD (default: {three_years_ago})",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=today,
        help=f"End date for headlines as YYYY-MM-DD (default: {today})",
    )
    args = parser.parse_args()

    ticker = args.ticker.upper()

    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        print(
            "[ingest] Error: GOOGLE_APPLICATION_CREDENTIALS not found in environment. "
            "Add it to your .env file pointing to your GCP service account JSON key. "
            "See .env.example for the format.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Price history: use the full span from start date to today
    start_dt = datetime.strptime(args.start, "%Y-%m-%d").date()
    price_days = (date.today() - start_dt).days + 1

    fetch_prices(ticker, days=price_days)
    print()
    fetch_headlines(ticker, start_date=args.start, end_date=args.end)
    print()
    print("[ingest] Done.")


if __name__ == "__main__":
    main()
