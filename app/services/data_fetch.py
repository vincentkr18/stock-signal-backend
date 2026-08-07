"""Price ingestion — the single isolated boundary to the external data provider.

§10 requires this to be the *only* module that knows about yfinance, so
swapping providers later touches nothing else.

Two rules from §10 are enforced here and matter more than anything else in
this file:

  1. Always use adjusted close. Splits otherwise register as crashes.
  2. A failed fetch must leave the previous data in place and mark it stale —
     never write NULLs over good rows. yfinance is unofficial and will
     intermittently return empty frames; silently overwriting good data with
     an empty response is the failure mode §5 calls the most dangerous one.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable

import pandas as pd

from app.config import thresholds as T
from app.db.database import ensure_ticker
from app.services import cache, indicators

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2.0


class FetchError(RuntimeError):
    """Raised when a provider fetch fails or returns nothing usable."""


@dataclass
class FetchResult:
    symbol: str
    rows_written: int
    last_date: str | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


# ---------------------------------------------------------------------------
# Provider boundary
# ---------------------------------------------------------------------------

def fetch_history(symbol: str, period: str = "max") -> pd.DataFrame:
    """Download OHLCV for one symbol. Raises FetchError rather than returning empty.

    Returns a frame indexed by date with columns:
    open, high, low, close, adj_close, volume.
    """
    import yfinance as yf  # imported lazily so tests can run without network deps

    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            # auto_adjust=False keeps BOTH raw close and Adj Close. We need raw
            # close to derive the adjustment ratio for high/low in compute_all().
            raw = yf.Ticker(symbol).history(
                period=period, interval="1d", auto_adjust=False, actions=False
            )
            if raw is not None and not raw.empty:
                return _normalize(raw)
            last_error = FetchError(f"{symbol}: provider returned an empty frame")
        except Exception as exc:  # noqa: BLE001 - provider raises many types
            last_error = exc
            logger.warning("fetch %s attempt %d failed: %s", symbol, attempt + 1, exc)

        if attempt < MAX_RETRIES - 1:
            # Back off on rate limits (§10).
            time.sleep(RETRY_BACKOFF_SECONDS * (2**attempt))

    raise FetchError(f"{symbol}: fetch failed after {MAX_RETRIES} attempts") from last_error


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Map provider column names to our schema and drop unusable rows."""
    df = raw.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )

    # Some yfinance paths return only an adjusted 'Close' with no 'Adj Close'.
    # Falling back to close is correct there; assuming an unadjusted series
    # would be the dangerous direction.
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    df["adj_close"] = df["adj_close"].fillna(df["close"])

    df = df[["open", "high", "low", "close", "adj_close", "volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"

    # A row without a close is unusable; a row without volume is fine (indices).
    df = df[df["close"].notna()]
    df["volume"] = df["volume"].fillna(0)
    return df.sort_index()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

_PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]
_ALL_COLUMNS = _PRICE_COLUMNS + indicators.INDICATOR_COLUMNS

_UPSERT_SQL = f"""
INSERT INTO price_history (ticker_id, date, {", ".join(_ALL_COLUMNS)})
VALUES (?, ?, {", ".join("?" * len(_ALL_COLUMNS))})
ON CONFLICT(ticker_id, date) DO UPDATE SET
{", ".join(f"{c} = excluded.{c}" for c in _ALL_COLUMNS)}
"""


def _to_param(value):
    """SQLite can't bind numpy scalars or NaN; normalize to None/float/int."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if pd.isna(value) if not isinstance(value, str) else False:
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def store_prices(conn: sqlite3.Connection, ticker_id: int, df: pd.DataFrame) -> int:
    """UPSERT price+indicator rows. Idempotent per §3 — recompute never appends."""
    if df.empty:
        return 0

    rows = []
    for date, row in df.iterrows():
        values = [_to_param(row.get(col)) for col in _ALL_COLUMNS]
        rows.append([ticker_id, date.strftime("%Y-%m-%d"), *values])

    conn.executemany(_UPSERT_SQL, rows)

    # Every path that changes price data lands here — manual refresh, the
    # scheduler, and indicator recomputation alike. Invalidating at this one
    # chokepoint is what lets the derived-result cache be safe: a cached
    # holdings or portfolio-risk response can never outlive the prices it was
    # computed from, no matter how much TTL it had left (§5).
    cache.bump_version()
    return len(rows)


def record_fetch_status(
    conn: sqlite3.Connection, ticker_id: int, error: str | None
) -> None:
    """Track per-symbol fetch health so staleness is reportable per ticker (§5)."""
    now = datetime.now(timezone.utc).isoformat()
    if error is None:
        conn.execute(
            """INSERT INTO fetch_status
                   (ticker_id, last_success_at, last_attempt_at, last_error,
                    consecutive_failures)
               VALUES (?, ?, ?, NULL, 0)
               ON CONFLICT(ticker_id) DO UPDATE SET
                   last_success_at = excluded.last_success_at,
                   last_attempt_at = excluded.last_attempt_at,
                   last_error = NULL,
                   consecutive_failures = 0""",
            (ticker_id, now, now),
        )
    else:
        conn.execute(
            """INSERT INTO fetch_status
                   (ticker_id, last_success_at, last_attempt_at, last_error,
                    consecutive_failures)
               VALUES (?, NULL, ?, ?, 1)
               ON CONFLICT(ticker_id) DO UPDATE SET
                   last_attempt_at = excluded.last_attempt_at,
                   last_error = excluded.last_error,
                   consecutive_failures = fetch_status.consecutive_failures + 1""",
            (ticker_id, now, error),
        )


def refresh_symbol(
    conn: sqlite3.Connection, symbol: str, period: str = "max"
) -> FetchResult:
    """Fetch, compute indicators, and persist one symbol.

    On failure this records the error and returns — it does NOT touch
    price_history, so the previously stored data survives and simply reads as
    stale (§10).
    """
    symbol = symbol.upper()
    ticker_id = ensure_ticker(conn, symbol)

    try:
        raw = fetch_history(symbol, period=period)
    except FetchError as exc:
        logger.error("refresh %s failed: %s", symbol, exc)
        record_fetch_status(conn, ticker_id, str(exc))
        return FetchResult(symbol, 0, None, error=str(exc))

    enriched = indicators.compute_all(raw)
    written = store_prices(conn, ticker_id, enriched)
    record_fetch_status(conn, ticker_id, None)

    last_date = enriched.index[-1].strftime("%Y-%m-%d") if written else None
    return FetchResult(symbol, written, last_date)


def refresh_many(
    conn: sqlite3.Connection, symbols: Iterable[str], period: str = "max"
) -> list[FetchResult]:
    """Refresh a batch, isolating failures so one bad symbol can't abort the run."""
    return [refresh_symbol(conn, s, period=period) for s in symbols]


def recompute_indicators(conn: sqlite3.Connection, ticker_id: int) -> int:
    """Recompute indicators from stored prices without re-fetching.

    This is what a threshold change (§12) or an indicator bugfix needs — there
    is no reason to re-download history to fix our own math.
    """
    df = pd.read_sql_query(
        """SELECT date, open, high, low, close, adj_close, volume
             FROM price_history WHERE ticker_id = ? ORDER BY date""",
        conn,
        params=(ticker_id,),
        parse_dates=["date"],
    ).set_index("date")

    if df.empty:
        return 0
    return store_prices(conn, ticker_id, indicators.compute_all(df))


# ---------------------------------------------------------------------------
# Staleness (§5)
# ---------------------------------------------------------------------------

def is_stale(last_success_at: str | None) -> bool:
    """True when data is older than the staleness window, or never fetched."""
    if not last_success_at:
        return True
    try:
        ts = datetime.fromisoformat(last_success_at)
    except ValueError:
        return True
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    age = datetime.now(timezone.utc) - ts
    return age > timedelta(hours=T.STALE_AFTER_HOURS)


def get_data_as_of(conn: sqlite3.Connection, ticker_id: int) -> tuple[str | None, bool]:
    """Return (data_as_of, stale) for a ticker — required on every §5 response."""
    row = conn.execute(
        "SELECT last_success_at FROM fetch_status WHERE ticker_id = ?", (ticker_id,)
    ).fetchone()
    last_success = row["last_success_at"] if row else None
    return last_success, is_stale(last_success)
