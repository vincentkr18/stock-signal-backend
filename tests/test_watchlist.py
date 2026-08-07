"""§4.7 watchlist verdict tests.

§4.7 requires WAIT to name its blocker. A bare WAIT is unactionable — the user
cannot tell whether to check back tomorrow or abandon the idea — so the blocker
assertions below are testing a real requirement, not cosmetics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.config import thresholds as T
from app.db import database
from app.services import data_fetch, indicators, watchlist
from tests.test_scoring import bar


def _frame(closes: list[float]) -> pd.DataFrame:
    arr = np.array(closes, dtype=float)
    n = len(arr)
    df = pd.DataFrame(
        {"open": arr, "high": arr + 1.0, "low": arr - 1.0, "close": arr,
         "adj_close": arr, "volume": np.full(n, 2_000_000.0)},
        index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n),
    )
    return indicators.compute_all(df)


def _row(id_=1, target_price=None, notes=None) -> dict:
    return {"id": id_, "target_price": target_price, "notes": notes}


# ---------------------------------------------------------------------------
# Blocker naming (§4.7)
# ---------------------------------------------------------------------------

def test_blocker_names_no_trend():
    """§4.7's own example: "ADX 14, no trend"."""
    blocker = watchlist._identify_blocker(bar(adx_14=14.0), confidence=20.0)
    assert "ADX 14" in blocker and "no trend" in blocker


def test_blocker_names_overbought_rsi():
    """§4.7's other example: "RSI 78, overbought"."""
    blocker = watchlist._identify_blocker(bar(adx_14=30.0, rsi_14=78.0), confidence=20.0)
    assert "RSI 78" in blocker and "overbought" in blocker


def test_blocker_names_overbought_stochastic():
    blocker = watchlist._identify_blocker(
        bar(adx_14=30.0, rsi_14=50.0, stoch_k=90.0), confidence=20.0
    )
    assert "Stochastic" in blocker


def test_blocker_names_overextended_bollinger():
    blocker = watchlist._identify_blocker(
        bar(adx_14=30.0, rsi_14=50.0, stoch_k=50.0, bb_pct_b=1.2), confidence=20.0
    )
    assert "Bollinger" in blocker


def test_blocker_names_downtrend():
    blocker = watchlist._identify_blocker(
        bar(adx_14=30.0, rsi_14=50.0, stoch_k=50.0, bb_pct_b=0.5,
            adj_close=90.0, sma_200=100.0),
        confidence=20.0,
    )
    assert "SMA200" in blocker


def test_blocker_falls_back_to_confidence():
    blocker = watchlist._identify_blocker(
        bar(adx_14=30.0, rsi_14=50.0, stoch_k=50.0, bb_pct_b=0.5,
            adj_close=110.0, sma_200=100.0, regime=T.REGIME_BULL),
        confidence=35.0,
    )
    assert "confidence" in blocker.lower()


def test_no_trend_outranks_overbought():
    """Ordered by decisiveness: in chop the entry signal itself is unreliable,
    so ADX is reported ahead of RSI."""
    blocker = watchlist._identify_blocker(bar(adx_14=12.0, rsi_14=85.0), confidence=20.0)
    assert "ADX" in blocker


# ---------------------------------------------------------------------------
# Verdicts (§4.7)
# ---------------------------------------------------------------------------

def _status(**kw) -> watchlist.WatchlistStatus:
    base = dict(id=1, symbol="TEST", current_price=100.0, atr_14=2.0,
                regime=T.REGIME_BULL)
    base.update(kw)
    return watchlist.WatchlistStatus(**base)


def test_avoid_on_bear_regime_below_sma200():
    status = _status(regime=T.REGIME_BEAR)
    verdict, blocker = watchlist._decide(
        status, bar(adj_close=90.0, sma_200=100.0, regime=T.REGIME_BEAR), 70.0
    )
    assert verdict == watchlist.VERDICT_AVOID
    assert "SMA200" in blocker
    # The magnitude belongs in the message — "below SMA200" alone just restates
    # the rule and tells the user nothing about severity.
    assert "10.0%" in blocker


def test_marginally_below_sma200_is_not_avoid():
    """A close 0.2% under a flat SMA200 is noise around the line, not a
    downtrend. Without a magnitude floor, every ticker drifting sideways across
    its own 200-day average would be blacklisted."""
    status = _status(regime=T.REGIME_BEAR, current_price=99.8)
    verdict, _ = watchlist._decide(
        status,
        bar(adj_close=99.8, sma_200=100.0, adx_14=25.0, regime=T.REGIME_BEAR),
        30.0,
    )
    assert verdict != watchlist.VERDICT_AVOID


def test_buy_now_requires_bull_confidence_and_proximity():
    status = _status()
    verdict, blocker = watchlist._decide(
        status, bar(adj_close=100.0, sma_20=99.0, sma_200=90.0, regime=T.REGIME_BULL), 70.0
    )
    assert verdict == watchlist.VERDICT_BUY_NOW
    assert blocker is None


def test_buy_now_blocked_when_extended_beyond_one_atr():
    """§4.7: "price within 1xATR of a valid entry". Buying far above support is
    chasing, and the ATR stop would sit correspondingly far below."""
    status = _status(current_price=120.0, atr_14=2.0)
    verdict, blocker = watchlist._decide(
        status, bar(adj_close=120.0, sma_20=100.0, sma_200=90.0, regime=T.REGIME_BULL), 70.0
    )
    assert verdict == watchlist.VERDICT_WAIT
    assert "1xATR" in blocker


def test_buy_now_requires_minimum_confidence():
    status = _status()
    verdict, _ = watchlist._decide(
        status, bar(adj_close=100.0, sma_20=99.0, sma_200=90.0, regime=T.REGIME_BULL), 45.0
    )
    assert verdict != watchlist.VERDICT_BUY_NOW


def test_near_target_within_three_percent():
    status = _status(regime=T.REGIME_CHOP, target_price=98.0,
                     distance_to_target_pct=2.0)
    verdict, _ = watchlist._decide(
        status, bar(adj_close=100.0, sma_200=90.0, regime=T.REGIME_CHOP), 30.0
    )
    assert verdict == watchlist.VERDICT_NEAR_TARGET


def test_not_near_target_when_far_away():
    status = _status(regime=T.REGIME_CHOP, target_price=80.0,
                     distance_to_target_pct=25.0)
    verdict, blocker = watchlist._decide(
        status, bar(adj_close=100.0, sma_200=90.0, adx_14=12.0, regime=T.REGIME_CHOP), 30.0
    )
    assert verdict == watchlist.VERDICT_WAIT
    assert blocker


def test_wait_always_names_a_blocker():
    """The §4.7 requirement that makes the verdict actionable."""
    status = _status(regime=T.REGIME_CHOP)
    verdict, blocker = watchlist._decide(
        status, bar(adj_close=100.0, sma_200=90.0, adx_14=15.0, regime=T.REGIME_CHOP), 25.0
    )
    assert verdict == watchlist.VERDICT_WAIT
    assert blocker


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

def test_evaluate_populates_indicator_context():
    frame = _frame(list(100 + np.linspace(0, 50, 300)))
    status = watchlist.evaluate_watchlist_entry(_row(), frame, "TEST")
    assert status.current_price is not None
    assert status.rsi_14 is not None
    assert status.adx_14 is not None
    assert status.price_vs_sma200 is not None
    # §4.4 framing so the card can show what a buy would risk.
    assert status.suggested_stop is not None and status.suggested_target is not None


def test_evaluate_computes_distance_to_target():
    frame = _frame(list(100 + np.linspace(0, 50, 300)))
    status = watchlist.evaluate_watchlist_entry(_row(target_price=100.0), frame, "TEST")
    assert status.distance_to_target_pct is not None


def test_evaluate_without_history_degrades_visibly():
    status = watchlist.evaluate_watchlist_entry(_row(), pd.DataFrame(), "TEST")
    assert status.verdict == watchlist.VERDICT_WAIT
    assert status.blocker and status.warnings


def test_downtrend_yields_avoid():
    frame = _frame(list(np.linspace(200, 100, 400)))
    status = watchlist.evaluate_watchlist_entry(_row(), frame, "TEST")
    assert status.verdict in (watchlist.VERDICT_AVOID, watchlist.VERDICT_WAIT)
    if status.verdict == watchlist.VERDICT_WAIT:
        assert status.blocker


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@pytest.fixture
def wl_client(client, db_path):
    with database.get_conn(db_path) as conn:
        ticker_id = database.ensure_ticker(conn, "TEST")
        data_fetch.store_prices(conn, ticker_id, _frame(list(100 + np.linspace(0, 50, 300))))
        data_fetch.record_fetch_status(conn, ticker_id, None)
    return client


def test_add_and_list_watchlist(wl_client):
    r = wl_client.post("/api/watchlist", json={"symbol": "TEST", "target_price": 120.0})
    assert r.status_code == 201
    assert r.json()["verdict"] in (
        watchlist.VERDICT_BUY_NOW, watchlist.VERDICT_NEAR_TARGET,
        watchlist.VERDICT_WAIT, watchlist.VERDICT_AVOID,
    )
    body = wl_client.get("/api/watchlist").json()
    assert len(body["items"]) == 1


def test_duplicate_watchlist_entry_conflicts(wl_client):
    wl_client.post("/api/watchlist", json={"symbol": "TEST"})
    assert wl_client.post("/api/watchlist", json={"symbol": "TEST"}).status_code == 409


def test_watchlist_rejects_nonpositive_target(wl_client):
    r = wl_client.post("/api/watchlist", json={"symbol": "TEST", "target_price": -5})
    assert r.status_code == 422


def test_delete_watchlist_item(wl_client):
    created = wl_client.post("/api/watchlist", json={"symbol": "TEST"}).json()
    assert wl_client.delete(f"/api/watchlist/{created['id']}").status_code == 204
    assert wl_client.get("/api/watchlist").json()["items"] == []


def test_delete_unknown_watchlist_item_404s(wl_client):
    assert wl_client.delete("/api/watchlist/999").status_code == 404


def test_watchlist_wait_entries_expose_their_blocker(wl_client):
    wl_client.post("/api/watchlist", json={"symbol": "TEST"})
    for item in wl_client.get("/api/watchlist").json()["items"]:
        if item["verdict"] == watchlist.VERDICT_WAIT:
            assert item["blocker"], "WAIT verdict with no named blocker"


def test_watchlist_response_carries_freshness(wl_client):
    body = wl_client.get("/api/watchlist").json()
    assert "data_as_of" in body and "stale" in body
