"""§11 step 11 — scheduled refresh tests.

No network: `fetch_history` is stubbed by the `client` fixture, so these
exercise the failure-isolation and logging paths, which is what actually needs
testing. A refresh that silently does nothing is the §5 failure mode.
"""

from __future__ import annotations

import pytest

from app.db import database
from app.services import data_fetch, scheduler


@pytest.fixture(autouse=True)
def _reset_scheduler():
    scheduler.shutdown()
    yield
    scheduler.shutdown()


@pytest.fixture
def stocked_db(db_path, monkeypatch):
    database.init_db(db_path, seed=False)
    monkeypatch.setattr(
        data_fetch,
        "fetch_history",
        lambda *a, **k: (_ for _ in ()).throw(data_fetch.FetchError("no network in tests")),
    )
    with database.get_conn(db_path) as conn:
        for symbol in ("AAA", "BBB"):
            database.ensure_ticker(conn, symbol)
    return db_path


def test_refresh_records_a_log_row(stocked_db):
    """§5: a run must leave evidence — silence must not imply success."""
    scheduler.refresh_all()
    with database.get_conn(stocked_db) as conn:
        row = conn.execute("SELECT * FROM refresh_log ORDER BY id DESC LIMIT 1").fetchone()
    assert row is not None
    assert row["started_at"] and row["finished_at"]


def test_failures_are_counted_not_swallowed(stocked_db):
    result = scheduler.refresh_all()
    assert result["tickers_failed"] == 2
    assert result["tickers_ok"] == 0
    assert result["errors"]


def test_failure_detail_is_persisted(stocked_db):
    scheduler.refresh_all()
    with database.get_conn(stocked_db) as conn:
        row = conn.execute("SELECT * FROM refresh_log ORDER BY id DESC LIMIT 1").fetchone()
    assert row["tickers_failed"] == 2
    assert row["error_detail"]


def test_one_bad_symbol_does_not_abort_the_run(stocked_db, monkeypatch):
    """Isolation: a single exception must not kill the remaining symbols."""
    calls = []

    def flaky(conn, symbol, period="max"):
        calls.append(symbol)
        if symbol == "AAA":
            raise RuntimeError("boom")
        return data_fetch.FetchResult(symbol, 0, None, error="stubbed")

    monkeypatch.setattr(data_fetch, "refresh_symbol", flaky)
    result = scheduler.refresh_all()
    assert set(calls) == {"AAA", "BBB"}
    assert result["tickers_failed"] == 2


def test_concurrent_runs_are_skipped(stocked_db):
    """yfinance is rate-limited; overlapping runs would double the request rate
    and make throttling worse, not better."""
    scheduler._run_lock.acquire()
    try:
        result = scheduler.refresh_all()
        assert result["skipped"] is True
        assert "already running" in result["reason"]
    finally:
        scheduler._run_lock.release()


def test_lock_is_released_after_a_run(stocked_db):
    scheduler.refresh_all()
    assert scheduler._run_lock.acquire(blocking=False)
    scheduler._run_lock.release()


def test_refresh_writes_a_portfolio_risk_snapshot(stocked_db):
    scheduler.refresh_all()
    with database.get_conn(stocked_db) as conn:
        n = conn.execute("SELECT COUNT(*) AS n FROM portfolio_risk").fetchone()["n"]
    assert n == 1


def test_scheduler_not_running_by_default():
    """The scheduler makes network calls, so it must be opt-in — never started
    by a plain import or a test run."""
    assert scheduler.is_running() is False


def test_start_is_idempotent():
    first = scheduler.start(interval_minutes=60)
    second = scheduler.start(interval_minutes=60)
    if first is not None:
        assert first is second


def test_shutdown_stops_it():
    if scheduler.start(interval_minutes=60) is not None:
        assert scheduler.is_running() is True
    scheduler.shutdown()
    assert scheduler.is_running() is False


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def test_manual_refresh_endpoint_waits_when_asked(client, db_path):
    with database.get_conn(db_path) as conn:
        database.ensure_ticker(conn, "AAA")
    body = client.post("/api/refresh", params={"wait": True}).json()
    assert body["skipped"] is False
    assert body["finished_at"]


def test_manual_refresh_defaults_to_background(client):
    body = client.post("/api/refresh").json()
    assert "background" in body["reason"].lower()


def test_refresh_status_reports_scheduler_state(client):
    body = client.get("/api/refresh/status").json()
    assert body["scheduler_running"] is False
    assert body["refresh_interval_minutes"] > 0


def test_refresh_status_surfaces_last_run(client, db_path):
    with database.get_conn(db_path) as conn:
        database.ensure_ticker(conn, "AAA")
    client.post("/api/refresh", params={"wait": True})
    body = client.get("/api/refresh/status").json()
    assert body["last_run"] is not None
    assert body["last_run"]["started_at"]
