"""§4.6 holdings tracker tests.

The central design claim of §4.6 is that the *action* must be driven by a
trailing ATR stop, not raw P/L, so winners are allowed to run. The ratchet
tests below are what enforce that.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.config import thresholds as T
from app.db import database
from app.services import data_fetch, holdings, indicators


def _frame(closes: list[float], start: str | None = None) -> pd.DataFrame:
    n = len(closes)
    arr = np.array(closes, dtype=float)
    idx = (
        pd.bdate_range(start=start, periods=n) if start
        else pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    )
    df = pd.DataFrame(
        {"open": arr, "high": arr + 1.0, "low": arr - 1.0, "close": arr,
         "adj_close": arr, "volume": np.full(n, 2_000_000.0)},
        index=idx,
    )
    return indicators.compute_all(df)


def _rising(n: int = 300, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.linspace(0, 50, n) + rng.normal(0, 1.0, n).cumsum() * 0.2
    return _frame(list(close))


# ---------------------------------------------------------------------------
# Trailing stop (§4.6)
# ---------------------------------------------------------------------------

def test_trailing_stop_is_highest_close_less_two_atr():
    closes = pd.Series([100.0, 110.0, 105.0])
    stop, highest = holdings.compute_trailing_stop(closes, atr=2.0)
    assert highest == 110.0
    assert stop == pytest.approx(106.0)  # 110 - 2*2


def test_trailing_stop_ratchets_and_never_falls():
    """A stop that can fall isn't a stop — it follows the price into a loss."""
    rising = pd.Series([100.0, 105.0, 110.0])
    then_falling = pd.Series([100.0, 105.0, 110.0, 102.0, 95.0])

    high_stop, _ = holdings.compute_trailing_stop(rising, atr=2.0)
    later_stop, _ = holdings.compute_trailing_stop(then_falling, atr=2.0)

    # Price collapsed, but the stop stays anchored to the peak.
    assert later_stop == pytest.approx(high_stop)


def test_trailing_stop_needs_atr():
    closes = pd.Series([100.0, 110.0])
    stop, highest = holdings.compute_trailing_stop(closes, atr=None)
    assert stop is None
    assert highest == 110.0  # still reported


def test_trailing_stop_on_empty_series():
    assert holdings.compute_trailing_stop(pd.Series([], dtype=float), 2.0) == (None, None)


# ---------------------------------------------------------------------------
# Time stop (§4.6 dead money)
# ---------------------------------------------------------------------------

def test_time_stop_flags_stalled_position():
    """No +1xATR progress after 30 bars is dead money."""
    flat = pd.Series([100.0] * (T.TIME_STOP_BARS + 5))
    assert holdings.check_time_stop(flat, buy_price=100.0, atr=2.0) is True


def test_time_stop_not_flagged_when_position_progressed():
    moved = pd.Series([100.0] * 30 + [105.0])
    assert holdings.check_time_stop(moved, buy_price=100.0, atr=2.0) is False


def test_time_stop_not_flagged_before_the_window():
    flat = pd.Series([100.0] * 10)
    assert holdings.check_time_stop(flat, buy_price=100.0, atr=2.0) is False


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

@pytest.fixture
def holding_row(conn):
    frame = _rising()
    ticker_id = database.ensure_ticker(conn, "TEST")
    data_fetch.store_prices(conn, ticker_id, frame)
    buy_date = frame.index[250].strftime("%Y-%m-%d")
    buy_price = float(frame.iloc[250]["adj_close"])
    cursor = conn.execute(
        "INSERT INTO holdings (ticker_id, buy_date, buy_price, shares) VALUES (?, ?, ?, ?)",
        (ticker_id, buy_date, buy_price, 10.0),
    )
    row = conn.execute(
        """SELECT h.*, t.symbol FROM holdings h JOIN tickers t ON t.id = h.ticker_id
            WHERE h.id = ?""",
        (cursor.lastrowid,),
    ).fetchone()
    return row, frame


def test_evaluate_holding_computes_pl(holding_row):
    row, frame = holding_row
    status = holdings.evaluate_holding(row, frame, "TEST")
    assert status.current_price is not None
    assert status.market_value == pytest.approx(status.current_price * status.shares)
    assert status.cost_basis == pytest.approx(status.buy_price * status.shares)
    expected = 100.0 * (status.current_price - status.buy_price) / status.buy_price
    assert status.unrealized_pl_pct == pytest.approx(expected)


def test_evaluate_holding_sets_trailing_stop(holding_row):
    row, frame = holding_row
    status = holdings.evaluate_holding(row, frame, "TEST")
    assert status.trailing_stop is not None
    assert status.highest_close_since_buy >= status.buy_price
    assert status.distance_to_stop_pct is not None


def test_stop_breach_forces_sell_regardless_of_rules(conn):
    """The trailing stop is a hard exit — §4.6 says "breach = hard SELL"."""
    # Rise, then collapse well through the stop.
    closes = list(np.linspace(100, 160, 260)) + list(np.linspace(160, 90, 40))
    frame = _frame(closes)
    ticker_id = database.ensure_ticker(conn, "TEST")
    data_fetch.store_prices(conn, ticker_id, frame)

    buy_date = frame.index[250].strftime("%Y-%m-%d")
    cursor = conn.execute(
        "INSERT INTO holdings (ticker_id, buy_date, buy_price, shares) VALUES (?, ?, ?, ?)",
        (ticker_id, buy_date, float(frame.iloc[250]["adj_close"]), 10.0),
    )
    row = conn.execute("SELECT * FROM holdings WHERE id = ?", (cursor.lastrowid,)).fetchone()

    status = holdings.evaluate_holding(row, frame, "TEST")
    assert status.stop_breached is True
    assert status.signal == "SELL"
    assert status.signal_confidence == 100.0


def test_context_distinguishes_profit_take_from_loss_cut():
    """§4.6: "SELL fired, you're up 12.4%" vs "SELL fired but you're down 3%"
    are different events and must not read identically."""
    profit = holdings._build_context(12.4, "SELL", 105.0, stop_breached=False)
    loss = holdings._build_context(-3.0, "SELL", 105.0, stop_breached=False)
    assert "profit-take" in profit and "up 12.4%" in profit
    assert "loss-cut" in loss and "down 3.0%" in loss


def test_context_on_breach_names_the_breach():
    text = holdings._build_context(-5.0, "SELL", 105.0, stop_breached=True)
    assert "stop breached" in text.lower()


def test_closed_holding_reports_realized_result(conn):
    frame = _rising()
    ticker_id = database.ensure_ticker(conn, "TEST")
    data_fetch.store_prices(conn, ticker_id, frame)
    cursor = conn.execute(
        """INSERT INTO holdings (ticker_id, buy_date, buy_price, shares,
                                 is_closed, sell_date, sell_price)
           VALUES (?, '2024-01-02', 100.0, 10.0, 1, '2024-06-01', 120.0)""",
        (ticker_id,),
    )
    row = conn.execute("SELECT * FROM holdings WHERE id = ?", (cursor.lastrowid,)).fetchone()

    status = holdings.evaluate_holding(row, frame, "TEST")
    assert status.is_closed is True
    assert status.unrealized_pl_pct == pytest.approx(20.0)
    # A closed position carries no live risk state.
    assert status.trailing_stop is None
    assert status.stop_breached is False


def test_holding_without_price_history_degrades_visibly(conn):
    ticker_id = database.ensure_ticker(conn, "TEST")
    cursor = conn.execute(
        "INSERT INTO holdings (ticker_id, buy_date, buy_price, shares) VALUES (?, '2024-01-02', 100.0, 5.0)",
        (ticker_id,),
    )
    row = conn.execute("SELECT * FROM holdings WHERE id = ?", (cursor.lastrowid,)).fetchone()
    status = holdings.evaluate_holding(row, pd.DataFrame(), "TEST")
    assert status.warnings
    assert status.current_price is None


def test_buy_date_after_history_is_flagged(conn):
    """A typo'd future buy date must warn, not silently compute nothing."""
    frame = _rising()
    ticker_id = database.ensure_ticker(conn, "TEST")
    data_fetch.store_prices(conn, ticker_id, frame)
    future = (pd.Timestamp.today() + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    cursor = conn.execute(
        "INSERT INTO holdings (ticker_id, buy_date, buy_price, shares) VALUES (?, ?, 100.0, 5.0)",
        (ticker_id, future),
    )
    row = conn.execute("SELECT * FROM holdings WHERE id = ?", (cursor.lastrowid,)).fetchone()
    status = holdings.evaluate_holding(row, frame, "TEST")
    assert any("buy date" in w for w in status.warnings)


# ---------------------------------------------------------------------------
# Portfolio totals (§4.9 inputs)
# ---------------------------------------------------------------------------

def test_portfolio_totals_aggregate_open_positions():
    open_h = holdings.HoldingStatus(
        id=1, symbol="A", buy_date="2024-01-02", buy_price=100.0, shares=10.0,
        current_price=120.0, market_value=1200.0, cost_basis=1000.0,
        trailing_stop=110.0,
    )
    closed_h = holdings.HoldingStatus(
        id=2, symbol="B", buy_date="2024-01-02", buy_price=50.0, shares=10.0,
        is_closed=True, market_value=600.0, cost_basis=500.0,
    )
    totals = holdings.portfolio_totals([open_h, closed_h])

    assert totals["open_positions"] == 1
    assert totals["portfolio_value"] == pytest.approx(1200.0)
    assert totals["unrealized_pl"] == pytest.approx(200.0)
    # §4.9: "if every stop hits tomorrow, what do I lose?" = 10 * (120-110)
    assert totals["total_capital_at_risk"] == pytest.approx(100.0)


def test_breached_positions_count_at_full_value():
    """Found on a real portfolio: excluding breached positions made capital at
    risk read 0.0% on a 2.1-beta portfolio during a broad pullback — minimum
    risk reported at the moment risk was highest.

    A position through its stop is not safe; its exit is already triggered and
    its remaining downside is unbounded until sold, so it counts in full.
    """
    breached = holdings.HoldingStatus(
        id=1, symbol="A", buy_date="2024-01-02", buy_price=100.0, shares=10.0,
        current_price=90.0, market_value=900.0, cost_basis=1000.0,
        trailing_stop=110.0, stop_breached=True,
    )
    assert holdings.portfolio_totals([breached])["total_capital_at_risk"] == 900.0


def test_totals_on_empty_portfolio():
    totals = holdings.portfolio_totals([])
    assert totals["open_positions"] == 0
    assert totals["portfolio_value"] == 0


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@pytest.fixture
def portfolio_client(client, db_path):
    from app.db import database as db

    with db.get_conn(db_path) as conn:
        ticker_id = db.ensure_ticker(conn, "TEST")
        data_fetch.store_prices(conn, ticker_id, _rising())
        data_fetch.record_fetch_status(conn, ticker_id, None)
    return client


def test_add_and_list_holding(portfolio_client):
    r = portfolio_client.post(
        "/api/holdings",
        json={"symbol": "TEST", "buy_date": "2025-01-02", "buy_price": 120.0, "shares": 10},
    )
    assert r.status_code == 201
    body = portfolio_client.get("/api/holdings").json()
    assert len(body["holdings"]) == 1
    assert body["totals"]["open_positions"] == 1


def test_add_holding_rejects_future_buy_date(portfolio_client):
    future = (pd.Timestamp.today() + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    r = portfolio_client.post(
        "/api/holdings",
        json={"symbol": "TEST", "buy_date": future, "buy_price": 100.0, "shares": 1},
    )
    assert r.status_code == 422


def test_add_holding_rejects_nonpositive_values(portfolio_client):
    r = portfolio_client.post(
        "/api/holdings",
        json={"symbol": "TEST", "buy_date": "2025-01-02", "buy_price": 0, "shares": 10},
    )
    assert r.status_code == 422


def test_close_holding(portfolio_client):
    created = portfolio_client.post(
        "/api/holdings",
        json={"symbol": "TEST", "buy_date": "2025-01-02", "buy_price": 100.0, "shares": 10},
    ).json()

    closed = portfolio_client.post(
        f"/api/holdings/{created['id']}/close",
        json={"sell_date": "2025-06-02", "sell_price": 130.0},
    ).json()
    assert closed["is_closed"] is True
    assert closed["unrealized_pl_pct"] == pytest.approx(30.0)


def test_closing_twice_conflicts(portfolio_client):
    created = portfolio_client.post(
        "/api/holdings",
        json={"symbol": "TEST", "buy_date": "2025-01-02", "buy_price": 100.0, "shares": 10},
    ).json()
    payload = {"sell_date": "2025-06-02", "sell_price": 130.0}
    portfolio_client.post(f"/api/holdings/{created['id']}/close", json=payload)
    r = portfolio_client.post(f"/api/holdings/{created['id']}/close", json=payload)
    assert r.status_code == 409


def test_delete_holding(portfolio_client):
    created = portfolio_client.post(
        "/api/holdings",
        json={"symbol": "TEST", "buy_date": "2025-01-02", "buy_price": 100.0, "shares": 10},
    ).json()
    assert portfolio_client.delete(f"/api/holdings/{created['id']}").status_code == 204
    assert portfolio_client.get("/api/holdings").json()["holdings"] == []


def test_delete_unknown_holding_404s(portfolio_client):
    assert portfolio_client.delete("/api/holdings/999").status_code == 404


def test_holdings_response_carries_freshness(portfolio_client):
    body = portfolio_client.get("/api/holdings").json()
    assert "data_as_of" in body and "stale" in body
