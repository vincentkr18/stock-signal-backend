"""Shared fixtures. Every test gets its own temp DB — no shared state."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def _clear_cache():
    """Reset the derived-result cache around every test.

    Not optional. The cache is process-wide and keyed by ticker_id, but each
    test gets a fresh temp DB that starts numbering at id 1 again — so without
    this, one test would read another's cached price frame under the same key
    and assert against data from a different database entirely.
    """
    from app.services import cache

    cache.reset()
    yield
    cache.reset()


@pytest.fixture
def db_path(tmp_path: Path, monkeypatch) -> Path:
    path = tmp_path / "test.db"
    monkeypatch.setenv("SIGNALS_DB_PATH", str(path))
    return path


@pytest.fixture
def conn(db_path: Path):
    from app.db import database

    database.init_db(db_path, seed=False)
    connection = database.connect(db_path)
    yield connection
    connection.close()


@pytest.fixture
def client(db_path, monkeypatch):
    """App client over an unseeded DB with all network fetches failing."""
    from app.db import database
    from app.services import data_fetch

    real_init_db = database.init_db
    monkeypatch.setattr(
        database, "init_db", lambda p=None, seed=True: real_init_db(p, seed=False)
    )
    real_init_db(db_path, seed=False)
    monkeypatch.setattr(
        data_fetch,
        "fetch_history",
        lambda *a, **k: (_ for _ in ()).throw(data_fetch.FetchError("no network in tests")),
    )

    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def seeded_backtest_client(client, db_path):
    """Client with TEST plus the SPY benchmark, both carrying history."""
    from app.db import database
    from app.services import data_fetch
    from tests.test_backtest import _frame

    with database.get_conn(db_path) as conn:
        ticker_id = database.ensure_ticker(conn, "TEST")
        data_fetch.store_prices(conn, ticker_id, _frame(600))
        data_fetch.record_fetch_status(conn, ticker_id, None)

        bench_id = database.ensure_ticker(conn, "SPY", ticker_type="index")
        data_fetch.store_prices(conn, bench_id, _frame(600, seed=9))
        data_fetch.record_fetch_status(conn, bench_id, None)
    return client


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    """300 business days of synthetic OHLCV — past the 250-bar warm-up (§3.1)."""
    rng = np.random.default_rng(42)
    n = 300
    close = 100 + rng.normal(0, 1.5, n).cumsum()
    # Anchored to today so the relative range windows in §5 (7d/1m/1y/...)
    # actually intersect the data.
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "adj_close": close,
            "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        },
        index=idx,
    )
