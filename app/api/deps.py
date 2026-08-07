"""Shared FastAPI dependencies and query helpers."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from typing import Iterator

from fastapi import Depends, HTTPException, Query

from app.config import thresholds as T
from app.db import database


def get_db() -> Iterator[sqlite3.Connection]:
    conn = database.connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def validate_range(
    range_: str = Query("1y", alias="range", description=f"One of: {', '.join(T.VALID_RANGES)}")
) -> str:
    if range_ not in T.RANGE_TO_DAYS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid range '{range_}'. Valid: {', '.join(T.VALID_RANGES)}",
        )
    return range_


def resolve_ticker(
    symbol: str, conn: sqlite3.Connection = Depends(get_db)
) -> tuple[int, str]:
    """Resolve a path symbol to (ticker_id, canonical_symbol) or 404."""
    symbol = symbol.upper()
    ticker_id = database.get_ticker_id(conn, symbol)
    if ticker_id is None:
        raise HTTPException(status_code=404, detail=f"Ticker '{symbol}' is not tracked")
    return ticker_id, symbol


def range_start_date(range_: str) -> str:
    """Inclusive start date for a range window."""
    return (date.today() - timedelta(days=T.RANGE_TO_DAYS[range_])).strftime("%Y-%m-%d")


def fetch_series(
    conn: sqlite3.Connection, ticker_id: int, range_: str, columns: list[str]
) -> list[dict]:
    """Read a date-windowed slice of price_history.

    Column names are interpolated, so they must never come from user input —
    all call sites pass module-level literals.
    """
    cols = ", ".join(["date", *columns])
    rows = conn.execute(
        f"""SELECT {cols} FROM price_history
             WHERE ticker_id = ? AND date >= ?
             ORDER BY date ASC""",
        (ticker_id, range_start_date(range_)),
    ).fetchall()
    return [dict(r) for r in rows]
