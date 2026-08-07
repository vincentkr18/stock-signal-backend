"""API contract tests.

The staleness assertions here back the §5 requirement that a failed fetch must
degrade *visibly* — the doc calls silently serving stale prices the single most
dangerous failure mode in a tool people put money behind.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.config import thresholds as T
from app.db import database
from app.services import data_fetch, indicators


@pytest.fixture
def seeded_client(client, db_path, ohlcv):
    """A client with one ticker that has price history and a fresh fetch stamp."""
    with database.get_conn(db_path) as conn:
        ticker_id = database.ensure_ticker(conn, "TEST")
        data_fetch.store_prices(conn, ticker_id, indicators.compute_all(ohlcv))
        data_fetch.record_fetch_status(conn, ticker_id, None)
    return client


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------

def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_add_and_list_ticker(client):
    assert client.post("/api/tickers", json={"symbol": "aapl"}).status_code == 201
    symbols = [t["symbol"] for t in client.get("/api/tickers").json()]
    assert "AAPL" in symbols  # normalized to uppercase


def test_add_duplicate_ticker_conflicts(client):
    client.post("/api/tickers", json={"symbol": "AAPL"})
    assert client.post("/api/tickers", json={"symbol": "AAPL"}).status_code == 409


def test_add_ticker_rejects_blank_symbol(client):
    assert client.post("/api/tickers", json={"symbol": "   "}).status_code == 422


def test_delete_ticker(client):
    client.post("/api/tickers", json={"symbol": "AAPL"})
    assert client.delete("/api/tickers/AAPL").status_code == 204
    assert [t["symbol"] for t in client.get("/api/tickers").json()] == []


def test_delete_benchmark_hides_instead_of_removing(client):
    """SPY is the §4.8 RS benchmark and §13 baseline — deleting it would break
    both, so the delete must downgrade to a hide."""
    client.post("/api/tickers", json={"symbol": "SPY", "type": "index"})
    assert client.delete("/api/tickers/SPY").status_code == 204

    assert "SPY" not in [t["symbol"] for t in client.get("/api/tickers").json()]
    hidden = client.get("/api/tickers", params={"include_hidden": True}).json()
    assert "SPY" in [t["symbol"] for t in hidden]


def test_delete_unknown_ticker_404s(client):
    assert client.delete("/api/tickers/NOPE").status_code == 404


# ---------------------------------------------------------------------------
# Series endpoints
# ---------------------------------------------------------------------------

def test_prices_returns_bars_with_indicators(seeded_client):
    r = seeded_client.get("/api/tickers/TEST/prices", params={"range": "1y"})
    assert r.status_code == 200
    body = r.json()
    assert body["symbol"] == "TEST"
    assert len(body["bars"]) > 0
    assert {"date", "close", "sma_20", "bb_upper", "regime"} <= set(body["bars"][0])


def test_rsi_exposes_reference_levels_from_config(seeded_client):
    """§12: the chart's 30/70 lines must come from the same config the rules
    fire on, or they can drift apart silently."""
    from app.config import thresholds as T

    body = seeded_client.get("/api/tickers/TEST/rsi").json()
    assert body["oversold"] == T.RSI_OVERSOLD
    assert body["overbought"] == T.RSI_OVERBOUGHT
    assert {"rsi_14", "stoch_k", "stoch_d"} <= set(body["bars"][0])


def test_macd_returns_all_three_components(seeded_client):
    body = seeded_client.get("/api/tickers/TEST/macd").json()
    assert {"macd", "macd_signal", "macd_hist"} <= set(body["bars"][0])


def test_unknown_symbol_404s(client):
    assert client.get("/api/tickers/NOPE/prices").status_code == 404


def test_invalid_range_rejected(seeded_client):
    r = seeded_client.get("/api/tickers/TEST/prices", params={"range": "3y"})
    assert r.status_code == 400
    assert "Invalid range" in r.json()["detail"]


@pytest.mark.parametrize("rng", ["7d", "1m", "3m", "6m", "1y", "5y", "10y"])
def test_all_documented_ranges_accepted(seeded_client, rng):
    assert seeded_client.get("/api/tickers/TEST/prices", params={"range": rng}).status_code == 200


def test_range_narrows_the_window(seeded_client):
    wide = len(seeded_client.get("/api/tickers/TEST/prices", params={"range": "10y"}).json()["bars"])
    narrow = len(seeded_client.get("/api/tickers/TEST/prices", params={"range": "7d"}).json()["bars"])
    assert narrow < wide


# ---------------------------------------------------------------------------
# Staleness contract (§5)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("endpoint", ["prices", "rsi", "macd"])
def test_every_series_response_carries_freshness(seeded_client, endpoint):
    body = seeded_client.get(f"/api/tickers/TEST/{endpoint}").json()
    assert "data_as_of" in body and "stale" in body
    assert body["stale"] is False
    assert body["data_as_of"] is not None


def test_never_fetched_ticker_reads_stale(client):
    client.post("/api/tickers", json={"symbol": "AAPL"})
    body = client.get("/api/tickers").json()
    assert body[0]["stale"] is True
    assert body[0]["data_as_of"] is None


def test_old_data_reads_stale(db_path, seeded_client):
    from app.config import thresholds as T

    old = (datetime.now(timezone.utc) - timedelta(hours=T.STALE_AFTER_HOURS + 1)).isoformat()
    with database.get_conn(db_path) as conn:
        conn.execute("UPDATE fetch_status SET last_success_at = ?", (old,))
    assert seeded_client.get("/api/tickers/TEST/prices").json()["stale"] is True


def test_failed_fetch_preserves_existing_data(db_path, seeded_client):
    """§10's core rule: a failed fetch must leave previous data in place and
    mark it stale, never write NULLs over good rows."""
    before = seeded_client.get("/api/tickers/TEST/prices", params={"range": "10y"}).json()

    r = seeded_client.post("/api/tickers/TEST/refresh")
    assert r.status_code == 200
    assert r.json()["ok"] is False  # the fetch did fail

    after = seeded_client.get("/api/tickers/TEST/prices", params={"range": "10y"}).json()
    assert after["bars"] == before["bars"], "failed fetch destroyed stored prices"


def test_failed_fetch_is_recorded_and_counted(db_path, seeded_client):
    seeded_client.post("/api/tickers/TEST/refresh")
    status = seeded_client.get("/api/refresh/status").json()
    entry = next(t for t in status["tickers"] if t["symbol"] == "TEST")
    assert entry["consecutive_failures"] == 1
    assert entry["last_error"] is not None


def test_refresh_status_reports_stale_count(client):
    client.post("/api/tickers", json={"symbol": "AAPL"})
    body = client.get("/api/refresh/status").json()
    assert body["any_stale"] is True
    assert body["stale_count"] >= 1


# ---------------------------------------------------------------------------
# Phase 2 endpoints (§11 step 4)
# ---------------------------------------------------------------------------

def test_volume_endpoint(seeded_client):
    body = seeded_client.get("/api/tickers/TEST/volume").json()
    assert {"volume", "obv", "rel_volume", "volume_sma_20"} <= set(body["bars"][0])
    assert body["confirm_threshold"] == T.REL_VOLUME_CONFIRM


def test_trend_endpoint_exposes_chop_threshold(seeded_client):
    """The chart's 20-line must come from the same config §4.1 gates on."""
    body = seeded_client.get("/api/tickers/TEST/trend").json()
    assert body["chop_threshold"] == T.ADX_TREND_THRESHOLD
    assert {"adx_14", "di_plus", "di_minus", "regime"} <= set(body["bars"][0])


def test_risk_endpoint_returns_framing(seeded_client):
    body = seeded_client.get("/api/tickers/TEST/risk").json()
    assert body["atr_14"] is not None
    assert body["suggested_stop"] < body["price"] < body["suggested_target"]
    assert body["risk_reward"] == pytest.approx(1.5)
    assert body["max_drawdown_1y"] is not None


def test_risk_endpoint_computes_position_size_on_request(seeded_client):
    body = seeded_client.get(
        "/api/tickers/TEST/risk", params={"portfolio_value": 100_000}
    ).json()
    shares = body["position_size_shares"]
    assert shares is not None
    # Sizing must risk ~1% of the portfolio if the stop is hit (§4.4).
    assert shares * (body["price"] - body["suggested_stop"]) == pytest.approx(1000.0, rel=0.01)


def test_risk_endpoint_omits_position_size_by_default(seeded_client):
    assert seeded_client.get("/api/tickers/TEST/risk").json()["position_size_shares"] is None


@pytest.mark.parametrize("endpoint", ["volume", "trend", "risk"])
def test_new_endpoints_carry_freshness(seeded_client, endpoint):
    body = seeded_client.get(f"/api/tickers/TEST/{endpoint}").json()
    assert "data_as_of" in body and "stale" in body


# ---------------------------------------------------------------------------
# Signals (§11 step 5)
# ---------------------------------------------------------------------------

def test_regenerate_then_read_signals(seeded_client):
    gen = seeded_client.post("/api/tickers/TEST/signals/regenerate").json()
    assert gen["signals_generated"] > 0

    body = seeded_client.get("/api/tickers/TEST/signals", params={"range": "10y"}).json()
    assert body["count"] > 0
    first = body["signals"][0]
    assert first["signal_type"] in ("BUY", "SELL")
    assert first["band"] in ("HIGH", "MEDIUM", "LOW")
    # §3: components must explain the confidence number.
    assert isinstance(first["components"], list) and first["components"]


def test_signal_regeneration_is_idempotent(seeded_client):
    first = seeded_client.post("/api/tickers/TEST/signals/regenerate").json()
    seeded_client.post("/api/tickers/TEST/signals/regenerate")
    body = seeded_client.get("/api/tickers/TEST/signals", params={"range": "10y"}).json()
    assert body["count"] == first["signals_generated"]


def test_performance_summary_shape(seeded_client):
    seeded_client.post("/api/tickers/TEST/signals/regenerate")
    body = seeded_client.get("/api/tickers/TEST/performance-summary").json()
    assert {"buy_signals", "sell_signals", "closed_trades", "wins",
            "losses", "by_regime"} <= set(body)


def test_performance_summary_warns_on_thin_sample(seeded_client):
    """§13: a handful of trades is not evidence."""
    seeded_client.post("/api/tickers/TEST/signals/regenerate")
    body = seeded_client.get("/api/tickers/TEST/performance-summary").json()
    if body["closed_trades"] < 20:
        assert body["sample_warning"] is not None


def test_signals_endpoint_404s_for_unknown_symbol(client):
    assert client.get("/api/tickers/NOPE/signals").status_code == 404
