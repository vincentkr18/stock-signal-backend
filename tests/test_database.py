"""Schema and persistence tests.

These cover the specific defects found while validating the requirements doc —
the missing uniqueness constraints that would have made every refresh append
duplicate rows.
"""

from __future__ import annotations

import sqlite3
import threading

import pytest

from app.db import database
from app.services import data_fetch, indicators


def test_schema_creates_all_tables(conn):
    names = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    expected = {
        "tickers", "price_history", "signals", "metrics", "holdings",
        "watchlist", "sp500_universe", "recommendations", "portfolio_risk",
        "refresh_log", "fetch_status",
    }
    assert expected <= names


def test_indexes_exist(conn):
    """Full S&P 500 scans (§4.8) need these; without them the recommendation
    engine table-scans price_history."""
    names = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        ).fetchall()
    }
    assert "idx_price_ticker_date" in names
    assert "idx_signals_ticker_date" in names


def test_init_db_is_idempotent(db_path):
    database.init_db(db_path, seed=True)
    database.init_db(db_path, seed=True)  # must not raise
    with database.get_conn(db_path) as conn:
        n = conn.execute("SELECT COUNT(*) AS n FROM tickers").fetchone()["n"]
    assert n == len(database.BASE_TICKERS) + len(database.INDEX_TICKERS)


def test_seed_includes_benchmark_and_index_types(db_path):
    database.init_db(db_path, seed=True)
    with database.get_conn(db_path) as conn:
        spy = conn.execute(
            "SELECT type FROM tickers WHERE symbol = 'SPY'"
        ).fetchone()
        # SPY must be tracked regardless — §4.8 benchmark, §13 baseline.
        assert spy is not None
        assert spy["type"] == "index"


def test_ticker_type_check_constraint(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO tickers (symbol, type) VALUES ('XXX', 'etf')")


def test_price_history_upsert_does_not_duplicate(conn, ohlcv):
    """The defect found in validation: without UNIQUE(ticker_id, date), every
    refresh appends a full duplicate history."""
    ticker_id = database.ensure_ticker(conn, "TEST")
    enriched = indicators.compute_all(ohlcv)

    data_fetch.store_prices(conn, ticker_id, enriched)
    first = conn.execute("SELECT COUNT(*) AS n FROM price_history").fetchone()["n"]

    data_fetch.store_prices(conn, ticker_id, enriched)
    second = conn.execute("SELECT COUNT(*) AS n FROM price_history").fetchone()["n"]

    assert first == len(ohlcv)
    assert second == first, "refresh duplicated rows instead of updating in place"


def test_price_upsert_updates_values_in_place(conn, ohlcv):
    ticker_id = database.ensure_ticker(conn, "TEST")
    enriched = indicators.compute_all(ohlcv)
    data_fetch.store_prices(conn, ticker_id, enriched)

    corrected = enriched.copy()
    corrected.loc[corrected.index[-1], "close"] = 999.0
    data_fetch.store_prices(conn, ticker_id, corrected)

    row = conn.execute(
        "SELECT close FROM price_history WHERE ticker_id = ? ORDER BY date DESC LIMIT 1",
        (ticker_id,),
    ).fetchone()
    assert row["close"] == pytest.approx(999.0)


def test_signals_unique_constraint(conn):
    ticker_id = database.ensure_ticker(conn, "TEST")
    sql = """INSERT INTO signals (ticker_id, date, signal_type, price)
             VALUES (?, '2024-01-05', 'BUY', 100.0)"""
    conn.execute(sql, (ticker_id,))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(sql, (ticker_id,))


def test_metrics_one_row_per_ticker(conn):
    ticker_id = database.ensure_ticker(conn, "TEST")
    conn.execute("INSERT INTO metrics (ticker_id, pe_ratio) VALUES (?, 20.0)", (ticker_id,))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO metrics (ticker_id, pe_ratio) VALUES (?, 21.0)", (ticker_id,))


def test_recommendations_one_row_per_symbol(conn):
    conn.execute("INSERT INTO recommendations (symbol, score) VALUES ('AAPL', 0.9)")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO recommendations (symbol, score) VALUES ('AAPL', 0.8)")


def test_deleting_ticker_cascades_to_prices(conn, ohlcv):
    ticker_id = database.ensure_ticker(conn, "TEST")
    data_fetch.store_prices(conn, ticker_id, indicators.compute_all(ohlcv))
    conn.execute("DELETE FROM tickers WHERE id = ?", (ticker_id,))
    remaining = conn.execute(
        "SELECT COUNT(*) AS n FROM price_history WHERE ticker_id = ?", (ticker_id,)
    ).fetchone()["n"]
    assert remaining == 0


def test_ensure_ticker_backfills_metadata(conn):
    ticker_id = database.ensure_ticker(conn, "TEST")
    database.ensure_ticker(conn, "TEST", name="Test Corp", sector="Technology")
    row = conn.execute("SELECT name, sector FROM tickers WHERE id = ?", (ticker_id,)).fetchone()
    assert row["name"] == "Test Corp"
    assert row["sector"] == "Technology"


def test_ensure_ticker_classifies_known_etfs_as_index(conn):
    """§6 hides the fundamentals group for `type = 'index'`.

    Adding SPY through the UI's "+ Add" pill goes through ensure_ticker, which
    used to default every symbol to 'stock'. The ETF then rendered a P/E and
    ran the §4.5 safety gate, which fails closed on the fundamentals an ETF
    doesn't report — so "not applicable" displayed as a red flag.
    """
    database.ensure_ticker(conn, "SPY")
    row = conn.execute("SELECT type, name FROM tickers WHERE symbol = 'SPY'").fetchone()
    assert row["type"] == "index"
    assert row["name"] == "S&P 500 (SPDR ETF)"


def test_ensure_ticker_defaults_unknown_symbols_to_stock(conn):
    database.ensure_ticker(conn, "TEST")
    row = conn.execute("SELECT type FROM tickers WHERE symbol = 'TEST'").fetchone()
    assert row["type"] == "stock"


def test_ensure_ticker_explicit_type_still_wins(conn):
    """An explicit argument must override the lookup, not be ignored by it."""
    database.ensure_ticker(conn, "WEIRD", ticker_type="index")
    row = conn.execute("SELECT type FROM tickers WHERE symbol = 'WEIRD'").fetchone()
    assert row["type"] == "index"


def test_nan_indicators_persist_as_null(conn, ohlcv):
    """Warm-up bars must land as SQL NULL, not 0.0 — §4.3 excludes NULL inputs
    from scoring, and a 0.0 RSI would read as a maximally oversold signal."""
    ticker_id = database.ensure_ticker(conn, "TEST")
    data_fetch.store_prices(conn, ticker_id, indicators.compute_all(ohlcv))
    row = conn.execute(
        "SELECT sma_200, rsi_14 FROM price_history WHERE ticker_id = ? ORDER BY date LIMIT 1",
        (ticker_id,),
    ).fetchone()
    assert row["sma_200"] is None
    assert row["rsi_14"] is None


def test_connection_survives_use_from_another_thread(db_path):
    """FastAPI's threadpool can run a dependency's teardown on a different
    thread than its setup, so `yield conn` and `conn.close()` need not share a
    thread. With sqlite3's default check_same_thread=True that raises
    ProgrammingError from get_db()'s finally block — surfacing as a 500 *after*
    the endpoint already returned correct data.

    Caught by running the real uvicorn server; TestClient never reproduced it
    because it drives requests on a single thread.
    """
    database.init_db(db_path, seed=False)
    conn = database.connect(db_path)
    captured: dict = {}

    def use_from_other_thread():
        try:
            conn.execute("SELECT 1").fetchone()
            conn.close()
        except Exception as exc:  # pragma: no cover - only on regression
            captured["error"] = exc

    thread = threading.Thread(target=use_from_other_thread)
    thread.start()
    thread.join()

    assert "error" not in captured, f"cross-thread use failed: {captured.get('error')}"
