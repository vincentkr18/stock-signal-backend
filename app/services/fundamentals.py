"""Fundamentals ingestion — populates `metrics`, which gates §4.5.

Kept beside data_fetch.py rather than inside it because fundamentals refresh on
a completely different cadence: prices change every day, balance sheets change
quarterly. Refetching `info` for 500 symbols on every price refresh would be
slow and pointless.

**Unit trap, verified against live data:** yfinance returns `debtToEquity` as a
*percentage*, not a ratio — AAPL reports 78.445, meaning 0.78x. Comparing that
raw against the §4.5 threshold of 2.0 would fail literally every company with
any debt at all. It is divided by 100 on the way in.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import date
from typing import Any, Optional

import pandas as pd

from app.db.database import ensure_ticker

logger = logging.getLogger(__name__)


class FundamentalsError(RuntimeError):
    pass


@dataclass
class FundamentalsResult:
    symbol: str
    ok: bool
    error: Optional[str] = None


def _num(value: Any) -> Optional[float]:
    """Coerce to float, mapping missing/NaN/infinite to None.

    yfinance returns a mix of None, NaN and occasionally strings; a NaN reaching
    SQLite would be stored as a real value and silently pass a `> 0` gate.
    """
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(out) or out in (float("inf"), float("-inf")):
        return None
    return out


def _extract_earnings_date(calendar: Any) -> Optional[str]:
    """Next earnings date as YYYY-MM-DD, or None.

    yfinance returns a dict whose 'Earnings Date' is a list of dates; the
    earliest future one is what §4.4's blackout needs.
    """
    if not isinstance(calendar, dict):
        return None
    raw = calendar.get("Earnings Date")
    if raw is None:
        return None
    dates = raw if isinstance(raw, (list, tuple)) else [raw]

    today = date.today()
    upcoming = []
    for d in dates:
        try:
            parsed = d if isinstance(d, date) else pd.Timestamp(d).date()
        except (TypeError, ValueError):
            continue
        if parsed >= today:
            upcoming.append(parsed)
    return min(upcoming).isoformat() if upcoming else None


def fetch_fundamentals(symbol: str) -> dict:
    """Pull one symbol's fundamental snapshot. Raises on total failure."""
    import yfinance as yf

    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info or {}
    except Exception as exc:  # noqa: BLE001 - provider raises many types
        raise FundamentalsError(f"{symbol}: {exc}") from exc

    if not info or info.get("marketCap") is None and info.get("longName") is None:
        raise FundamentalsError(f"{symbol}: provider returned no usable info")

    try:
        earnings_date = _extract_earnings_date(ticker.calendar)
    except Exception:  # noqa: BLE001 - calendar is optional, never fatal
        earnings_date = None

    # Liquidity floor (§4.5) is a dollar volume, but yfinance gives share
    # volume — multiply by price.
    price = _num(info.get("currentPrice")) or _num(info.get("regularMarketPrice"))
    avg_volume = _num(info.get("averageVolume"))
    avg_dollar_volume = (
        price * avg_volume if price is not None and avg_volume is not None else None
    )

    debt_to_equity = _num(info.get("debtToEquity"))
    if debt_to_equity is not None:
        # See module docstring: yfinance reports this as a percentage.
        debt_to_equity /= 100.0

    return {
        "name": info.get("longName") or info.get("shortName"),
        "sector": info.get("sector"),
        "pe_ratio": _num(info.get("trailingPE")),
        "pb_ratio": _num(info.get("priceToBook")),
        "eps": _num(info.get("trailingEps")),
        "dividend_yield": _num(info.get("dividendYield")),
        "market_cap": _num(info.get("marketCap")),
        "week52_high": _num(info.get("fiftyTwoWeekHigh")),
        "week52_low": _num(info.get("fiftyTwoWeekLow")),
        "beta": _num(info.get("beta")),
        "debt_to_equity": debt_to_equity,
        "current_ratio": _num(info.get("currentRatio")),
        "free_cash_flow": _num(info.get("freeCashflow")),
        "profit_margin": _num(info.get("profitMargins")),
        "return_on_equity": _num(info.get("returnOnEquity")),
        "revenue_growth_yoy": _num(info.get("revenueGrowth")),
        "next_earnings_date": earnings_date,
        "avg_dollar_volume_30d": avg_dollar_volume,
    }


_METRIC_COLUMNS = [
    "pe_ratio", "pb_ratio", "eps", "dividend_yield", "market_cap",
    "week52_high", "week52_low", "beta", "debt_to_equity", "current_ratio",
    "free_cash_flow", "profit_margin", "return_on_equity",
    "revenue_growth_yoy", "next_earnings_date", "avg_dollar_volume_30d",
]

_UPSERT = f"""
INSERT INTO metrics (ticker_id, {", ".join(_METRIC_COLUMNS)}, updated_at)
VALUES (?, {", ".join("?" * len(_METRIC_COLUMNS))}, CURRENT_TIMESTAMP)
ON CONFLICT(ticker_id) DO UPDATE SET
{", ".join(f"{c} = excluded.{c}" for c in _METRIC_COLUMNS)},
updated_at = CURRENT_TIMESTAMP
"""


def store_fundamentals(
    conn: sqlite3.Connection, ticker_id: int, data: dict
) -> None:
    """UPSERT the snapshot — one current row per ticker (§3)."""
    conn.execute(
        _UPSERT, [ticker_id, *[data.get(c) for c in _METRIC_COLUMNS]]
    )


def refresh_fundamentals(
    conn: sqlite3.Connection, symbol: str
) -> FundamentalsResult:
    """Fetch and persist one symbol's fundamentals.

    On failure the existing row is left untouched, same contract as prices
    (§10): stale data beats data silently overwritten with nulls.
    """
    symbol = symbol.upper()
    try:
        data = fetch_fundamentals(symbol)
    except FundamentalsError as exc:
        logger.warning("fundamentals %s failed: %s", symbol, exc)
        return FundamentalsResult(symbol, ok=False, error=str(exc))

    ticker_id = ensure_ticker(
        conn, symbol, name=data.get("name"), sector=data.get("sector")
    )
    store_fundamentals(conn, ticker_id, data)
    return FundamentalsResult(symbol, ok=True)


def get_metrics(conn: sqlite3.Connection, ticker_id: int) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM metrics WHERE ticker_id = ?", (ticker_id,)
    ).fetchone()
    return dict(row) if row else None
