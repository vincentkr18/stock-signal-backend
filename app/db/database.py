"""SQLite connection handling and schema init.

Single-user local tool (§12), so a file-backed SQLite DB with short-lived
connections is sufficient. WAL mode is enabled so the APScheduler refresh job
can write while the API reads.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = BACKEND_ROOT / "data" / "signals.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def get_db_path() -> Path:
    env_path = os.environ.get("SIGNALS_DB_PATH")
    if env_path:
        return Path(env_path)
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        return Path("/tmp/signals.db")
    return DEFAULT_DB_PATH


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else get_db_path()
    if path != Path(":memory:"):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except (OSError, PermissionError):
            path = Path("/tmp/signals.db")
            path.parent.mkdir(parents=True, exist_ok=True)

    # No detect_types: sqlite3's built-in TIMESTAMP converter is deprecated and
    # only parses "YYYY-MM-DD HH:MM:SS", so it chokes on the ISO-8601 strings
    # (with a 'T' separator and tz offset) that we store. Timestamps stay as
    # text and are parsed explicitly where needed.
    # check_same_thread=False is required, not a convenience. FastAPI runs sync
    # endpoints in a threadpool, and it does NOT guarantee that a dependency's
    # setup, the endpoint body, and its teardown all land on the same thread —
    # `yield conn` can be entered on one worker and `conn.close()` run on
    # another. With the default (True), sqlite3 raises ProgrammingError from
    # get_db()'s finally block, which surfaces as a 500 *after* the endpoint has
    # already produced a correct response.
    #
    # Safety here rests on the connection never being shared: get_db() opens one
    # per request and closes it in the same request, so no two threads touch a
    # connection concurrently even though two threads may touch it in sequence.
    # WAL mode (below) handles cross-connection concurrency.
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    # WAL lets the refresh job write while requests read.
    if path != Path(":memory:"):
        conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def get_conn(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Transactional connection: commits on success, rolls back on exception."""
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None, seed: bool = True) -> None:
    """Create tables if absent, then optionally seed the default watchlist."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_conn(db_path) as conn:
        conn.executescript(schema_sql)
        if seed:
            _seed_tickers(conn)


# ---------------------------------------------------------------------------
# Seed data (§3.1)
# ---------------------------------------------------------------------------

BASE_TICKERS = [
    "NVDA", "META", "BRK-B", "NFLX", "PG", "AVGO", "ORCL", "TSLA", "ANET", "ORLY",
    "V", "AAPL", "MSFT", "GOOGL", "AMD", "TSM", "PLTR", "SMCI", "AMZN", "SPOT",
]

# Tradable ETFs rather than raw ^GSPC/^IXIC (§3.1): same price action, but they
# carry volume, so the signal engine runs on them without special-casing.
INDEX_TICKERS = [
    ("SPY", "S&P 500 (SPDR ETF)"),
    ("QQQ", "Nasdaq-100 (Invesco ETF)"),
]

# Lookup form, so ensure_ticker() classifies these correctly no matter which
# path creates the row — seeding, the "+ Add" pill, or a holding on a symbol
# that isn't tracked yet.
INDEX_SYMBOLS = dict(INDEX_TICKERS)


def _seed_tickers(conn: sqlite3.Connection) -> None:
    """Insert the default watchlist. Idempotent — existing rows are untouched."""
    for symbol in BASE_TICKERS:
        conn.execute(
            "INSERT OR IGNORE INTO tickers (symbol, type) VALUES (?, 'stock')",
            (symbol,),
        )
    for symbol, name in INDEX_TICKERS:
        conn.execute(
            "INSERT OR IGNORE INTO tickers (symbol, name, type) VALUES (?, ?, 'index')",
            (symbol, name),
        )


# ---------------------------------------------------------------------------
# Ticker helpers used across routers
# ---------------------------------------------------------------------------

def get_ticker_id(conn: sqlite3.Connection, symbol: str) -> int | None:
    row = conn.execute(
        "SELECT id FROM tickers WHERE symbol = ?", (symbol.upper(),)
    ).fetchone()
    return row["id"] if row else None


def ensure_ticker(
    conn: sqlite3.Connection,
    symbol: str,
    name: str | None = None,
    ticker_type: str | None = None,
    sector: str | None = None,
) -> int:
    """Get-or-create a ticker row, returning its id.

    `ticker_type` defaults to None rather than 'stock' so the INDEX_TICKERS
    table can settle it. Without this, adding SPY through the UI's "+ Add"
    pill typed it 'stock', and §6 then rendered a P/E and a §4.5 safety gate
    for an ETF — neither of which means anything for a fund, and the gate
    fails closed on the missing fundamentals so it read as a red flag rather
    than as "not applicable".
    """
    symbol = symbol.upper()
    if ticker_type is None:
        ticker_type = "index" if symbol in INDEX_SYMBOLS else "stock"
        if name is None:
            name = INDEX_SYMBOLS.get(symbol)
    conn.execute(
        "INSERT OR IGNORE INTO tickers (symbol, name, type, sector) VALUES (?, ?, ?, ?)",
        (symbol, name, ticker_type, sector),
    )
    # Backfill metadata discovered later (yfinance name/sector arrive on first fetch).
    if name or sector:
        conn.execute(
            """UPDATE tickers
               SET name = COALESCE(?, name), sector = COALESCE(?, sector)
               WHERE symbol = ?""",
            (name, sector, symbol),
        )
    row = conn.execute("SELECT id FROM tickers WHERE symbol = ?", (symbol,)).fetchone()
    return row["id"]
