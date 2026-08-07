"""S&P 500 universe management for §4.8 recommendations.

Note on survivorship bias (§13): this list is the S&P 500 *as of today*.
Backtesting recommendations against it would overstate results, because
companies that were removed from the index — usually after doing badly — are
absent. Universe-level backtests need a point-in-time constituent list, which
this does not provide. Single-ticker backtests (§13, implemented) are unaffected.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Optional

logger = logging.getLogger(__name__)

WIKIPEDIA_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Fallback universe when the network is unavailable. Deliberately spread across
# sectors so the §4.8 3-per-sector cap is exercised rather than trivially
# satisfied by a single-industry list.
FALLBACK_UNIVERSE: list[tuple[str, str, str]] = [
    ("AAPL", "Apple Inc.", "Technology"),
    ("MSFT", "Microsoft Corporation", "Technology"),
    ("NVDA", "NVIDIA Corporation", "Technology"),
    ("AVGO", "Broadcom Inc.", "Technology"),
    ("ORCL", "Oracle Corporation", "Technology"),
    ("CRM", "Salesforce Inc.", "Technology"),
    ("AMD", "Advanced Micro Devices", "Technology"),
    ("GOOGL", "Alphabet Inc.", "Communication Services"),
    ("META", "Meta Platforms Inc.", "Communication Services"),
    ("NFLX", "Netflix Inc.", "Communication Services"),
    ("DIS", "Walt Disney Company", "Communication Services"),
    ("AMZN", "Amazon.com Inc.", "Consumer Cyclical"),
    ("TSLA", "Tesla Inc.", "Consumer Cyclical"),
    ("HD", "Home Depot Inc.", "Consumer Cyclical"),
    ("ORLY", "O'Reilly Automotive", "Consumer Cyclical"),
    ("MCD", "McDonald's Corporation", "Consumer Cyclical"),
    ("PG", "Procter & Gamble", "Consumer Defensive"),
    ("KO", "Coca-Cola Company", "Consumer Defensive"),
    ("COST", "Costco Wholesale", "Consumer Defensive"),
    ("WMT", "Walmart Inc.", "Consumer Defensive"),
    ("JPM", "JPMorgan Chase & Co.", "Financial Services"),
    ("V", "Visa Inc.", "Financial Services"),
    ("MA", "Mastercard Inc.", "Financial Services"),
    ("BAC", "Bank of America Corp.", "Financial Services"),
    ("BRK-B", "Berkshire Hathaway", "Financial Services"),
    ("UNH", "UnitedHealth Group", "Healthcare"),
    ("JNJ", "Johnson & Johnson", "Healthcare"),
    ("LLY", "Eli Lilly and Company", "Healthcare"),
    ("ABBV", "AbbVie Inc.", "Healthcare"),
    ("MRK", "Merck & Co.", "Healthcare"),
    ("XOM", "Exxon Mobil Corporation", "Energy"),
    ("CVX", "Chevron Corporation", "Energy"),
    ("COP", "ConocoPhillips", "Energy"),
    ("CAT", "Caterpillar Inc.", "Industrials"),
    ("GE", "GE Aerospace", "Industrials"),
    ("HON", "Honeywell International", "Industrials"),
    ("UNP", "Union Pacific Corporation", "Industrials"),
    ("NEE", "NextEra Energy", "Utilities"),
    ("SO", "Southern Company", "Utilities"),
    ("LIN", "Linde plc", "Basic Materials"),
    ("AMT", "American Tower Corp.", "Real Estate"),
    ("PLD", "Prologis Inc.", "Real Estate"),
]


def fetch_sp500() -> list[tuple[str, str, str]]:
    """Scrape the current S&P 500 constituent list.

    Falls back to the built-in list on any failure — a recommendations engine
    that returns nothing because Wikipedia changed its markup is worse than one
    working from a smaller universe.
    """
    try:
        import pandas as pd

        tables = pd.read_html(WIKIPEDIA_SP500)
        df = tables[0]
        rows = [
            (
                str(r["Symbol"]).replace(".", "-").strip().upper(),
                str(r["Security"]).strip(),
                str(r["GICS Sector"]).strip(),
            )
            for _, r in df.iterrows()
        ]
        if len(rows) < 400:
            raise ValueError(f"only {len(rows)} constituents parsed; markup likely changed")
        return rows
    except Exception as exc:  # noqa: BLE001 - any failure falls back
        logger.warning("S&P 500 fetch failed (%s); using fallback universe", exc)
        return list(FALLBACK_UNIVERSE)


def seed_universe(
    conn: sqlite3.Connection, rows: Optional[list[tuple[str, str, str]]] = None
) -> int:
    """Populate sp500_universe. Idempotent."""
    rows = rows if rows is not None else fetch_sp500()
    conn.executemany(
        """INSERT INTO sp500_universe (symbol, name, sector) VALUES (?, ?, ?)
           ON CONFLICT(symbol) DO UPDATE SET
               name = excluded.name, sector = excluded.sector""",
        rows,
    )
    return len(rows)


def universe_symbols(conn: sqlite3.Connection) -> list[str]:
    return [
        r["symbol"]
        for r in conn.execute("SELECT symbol FROM sp500_universe ORDER BY symbol").fetchall()
    ]
