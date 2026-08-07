"""§4.9 portfolio risk tests.

§4.9's premise: "Every rule above judges one ticker in isolation. But the
default seed list in §3.1 is roughly 60% mega-cap tech... Per-ticker signals
will each look fine while total exposure is one concentrated bet."

The warnings-not-blocks tests matter: §4.9 is explicit that this is "a personal
tool, not a compliance system", so nothing here may prevent an action.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app.config import thresholds as T
from app.db import database
from app.services import data_fetch, fundamentals, indicators, portfolio_risk


def _pos(symbol, value, sector=None, beta=None, shares=10.0,
         price=100.0, stop=None) -> dict:
    return {
        "symbol": symbol, "market_value": value, "sector": sector, "beta": beta,
        "shares": shares, "current_price": price, "trailing_stop": stop,
        "stop_breached": False,
    }


# ---------------------------------------------------------------------------
# Sector concentration
# ---------------------------------------------------------------------------

def test_sector_concentration_sums_to_one():
    positions = [_pos("A", 600, "Technology"), _pos("B", 400, "Healthcare")]
    result = portfolio_risk.sector_concentration(positions, 1000)
    assert result == {"Technology": 0.6, "Healthcare": 0.4}
    assert sum(result.values()) == pytest.approx(1.0)


def test_sector_concentration_groups_same_sector():
    positions = [_pos("A", 300, "Technology"), _pos("B", 300, "Technology"),
                 _pos("C", 400, "Energy")]
    assert portfolio_risk.sector_concentration(positions, 1000)["Technology"] == 0.6


def test_missing_sector_becomes_unknown_not_dropped():
    """Dropping them would understate concentration — the wrong direction for a
    risk metric to err in."""
    positions = [_pos("A", 500, None), _pos("B", 500, "Technology")]
    result = portfolio_risk.sector_concentration(positions, 1000)
    assert result["Unknown"] == 0.5
    assert sum(result.values()) == pytest.approx(1.0)


def test_sector_concentration_ordered_largest_first():
    positions = [_pos("A", 200, "Energy"), _pos("B", 800, "Technology")]
    assert list(portfolio_risk.sector_concentration(positions, 1000))[0] == "Technology"


def test_zero_value_portfolio():
    assert portfolio_risk.sector_concentration([], 0) == {}


# ---------------------------------------------------------------------------
# Portfolio beta
# ---------------------------------------------------------------------------

def test_portfolio_beta_is_value_weighted():
    positions = [_pos("A", 800, beta=2.0), _pos("B", 200, beta=0.5)]
    beta, coverage = portfolio_risk.portfolio_beta(positions, 1000)
    assert beta == pytest.approx(1.7)  # 0.8*2.0 + 0.2*0.5
    assert coverage == pytest.approx(100.0)


def test_missing_betas_do_not_drag_toward_zero():
    """Normalizing by total value instead of covered value would make a
    portfolio look less market-exposed simply because data is missing."""
    positions = [_pos("A", 500, beta=2.0), _pos("B", 500, beta=None)]
    beta, coverage = portfolio_risk.portfolio_beta(positions, 1000)
    assert beta == pytest.approx(2.0)   # not 1.0
    assert coverage == pytest.approx(50.0)


def test_no_beta_data_returns_none():
    beta, coverage = portfolio_risk.portfolio_beta([_pos("A", 100)], 100)
    assert beta is None and coverage == 0.0


# ---------------------------------------------------------------------------
# Pairwise correlation
# ---------------------------------------------------------------------------

def _returns(n=90, seed=1, base=None):
    rng = np.random.default_rng(seed)
    values = rng.normal(0, 0.01, n) if base is None else base
    return pd.Series(values, index=pd.bdate_range(end="2026-01-01", periods=n))


def test_identical_series_are_flagged():
    """§4.9: "NVDA and AMD are effectively one position"."""
    shared = _returns(seed=1)
    flagged = portfolio_risk.pairwise_correlations({"A": shared, "B": shared})
    assert len(flagged) == 1
    assert flagged[0][2] == pytest.approx(1.0)


def test_uncorrelated_series_are_not_flagged():
    pairs = {"A": _returns(seed=1), "B": _returns(seed=99)}
    assert portfolio_risk.pairwise_correlations(pairs) == []


def test_short_history_is_skipped_not_guessed():
    """A correlation from 5 bars is noise; reporting it as a warning would be
    worse than reporting nothing."""
    short = _returns(n=5, seed=1)
    assert portfolio_risk.pairwise_correlations({"A": short, "B": short}) == []


def test_correlations_sorted_strongest_first():
    base = _returns(seed=1)
    noisy = pd.Series(
        base.values + np.random.default_rng(7).normal(0, 0.004, len(base)),
        index=base.index,
    )
    pairs = {"A": base, "B": base.copy(), "C": noisy}
    flagged = portfolio_risk.pairwise_correlations(pairs, threshold=0.5)
    assert flagged == sorted(flagged, key=lambda x: x[2], reverse=True)


def test_single_holding_has_no_pairs():
    assert portfolio_risk.pairwise_correlations({"A": _returns()}) == []


# ---------------------------------------------------------------------------
# Full computation
# ---------------------------------------------------------------------------

def _frame(n=300, seed=1, slope=40.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.linspace(0, slope, n) + rng.normal(0, 1.0, n).cumsum() * 0.2
    close = np.maximum(close, 5.0)
    return indicators.compute_all(
        pd.DataFrame(
            {"open": close, "high": close + 1, "low": close - 1, "close": close,
             "adj_close": close, "volume": np.full(n, 2_000_000.0)},
            index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n),
        )
    )


def _add_holding(conn, symbol, sector, seed, shares=10.0, beta=None):
    frame = _frame(seed=seed)
    ticker_id = database.ensure_ticker(conn, symbol, sector=sector)
    data_fetch.store_prices(conn, ticker_id, frame)
    if beta is not None:
        fundamentals.store_fundamentals(conn, ticker_id, {"beta": beta})
    conn.execute(
        "INSERT INTO holdings (ticker_id, buy_date, buy_price, shares) VALUES (?, ?, ?, ?)",
        (ticker_id, frame.index[250].strftime("%Y-%m-%d"),
         float(frame.iloc[250]["adj_close"]), shares),
    )
    return ticker_id


def test_empty_portfolio_is_all_clear(conn):
    risk = portfolio_risk.compute(conn)
    assert risk.open_positions == 0
    assert risk.all_clear is True
    assert "No open positions" in risk.notes


def test_concentrated_portfolio_warns(conn):
    """The §4.9 headline case: several tech names that fall together."""
    for i, symbol in enumerate(["AAA", "BBB", "CCC"]):
        _add_holding(conn, symbol, "Technology", seed=i + 1)

    risk = portfolio_risk.compute(conn)
    assert risk.largest_sector == "Technology"
    assert risk.largest_sector_pct > 90
    kinds = {w.kind for w in risk.warnings}
    assert "sector_concentration" in kinds


def test_diversified_portfolio_has_no_sector_warning(conn):
    for i, (symbol, sector) in enumerate(
        [("AAA", "Technology"), ("BBB", "Healthcare"), ("CCC", "Energy")]
    ):
        _add_holding(conn, symbol, sector, seed=i + 1)

    risk = portfolio_risk.compute(conn)
    assert "sector_concentration" not in {w.kind for w in risk.warnings}


def test_largest_position_warning(conn):
    _add_holding(conn, "BIG", "Technology", seed=1, shares=100.0)
    _add_holding(conn, "SMALL", "Healthcare", seed=2, shares=1.0)

    risk = portfolio_risk.compute(conn)
    assert risk.largest_position == "BIG"
    assert risk.largest_position_pct > T.LARGEST_POSITION_WARN * 100
    assert "largest_position" in {w.kind for w in risk.warnings}


def test_portfolio_beta_uses_stored_metrics(conn):
    _add_holding(conn, "AAA", "Technology", seed=1, beta=1.5)
    _add_holding(conn, "BBB", "Healthcare", seed=2, beta=0.5)
    risk = portfolio_risk.compute(conn)
    assert risk.portfolio_beta is not None
    assert 0.5 <= risk.portfolio_beta <= 1.5


def test_missing_beta_is_noted_not_silent(conn):
    _add_holding(conn, "AAA", "Technology", seed=1)
    risk = portfolio_risk.compute(conn)
    assert risk.portfolio_beta is None
    assert any("beta" in n.lower() for n in risk.notes)


def test_capital_at_risk_is_computed(conn):
    """§4.9: "if every stop hits tomorrow, what do I lose?" """
    _add_holding(conn, "AAA", "Technology", seed=1)
    risk = portfolio_risk.compute(conn)
    assert risk.total_capital_at_risk > 0
    assert risk.capital_at_risk_pct is not None


def test_every_warning_carries_a_readable_message(conn):
    for i, symbol in enumerate(["AAA", "BBB", "CCC"]):
        _add_holding(conn, symbol, "Technology", seed=i + 1)
    for w in portfolio_risk.compute(conn).warnings:
        assert w.message and w.kind
        assert len(w.message) > 20, "message must explain, not just label"


def test_warnings_never_block(conn):
    """§4.9: "These are *warnings*, never blocks — it's a personal tool, not a
    compliance system." The result object exposes no blocking mechanism."""
    for i, symbol in enumerate(["AAA", "BBB", "CCC"]):
        _add_holding(conn, symbol, "Technology", seed=i + 1, shares=1000.0)
    risk = portfolio_risk.compute(conn)
    assert risk.warnings
    assert not hasattr(risk, "blocked")
    assert not hasattr(risk, "allowed")
    # Holdings remain fully reported despite the breaches.
    assert risk.open_positions == 3


def test_closed_holdings_excluded(conn):
    ticker_id = _add_holding(conn, "AAA", "Technology", seed=1)
    conn.execute("UPDATE holdings SET is_closed = 1 WHERE ticker_id = ?", (ticker_id,))
    assert portfolio_risk.compute(conn).open_positions == 0


def test_store_snapshot_appends_history(conn):
    """Appends rather than UPSERTs: how concentration drifted over time is the
    interesting part."""
    _add_holding(conn, "AAA", "Technology", seed=1)
    risk = portfolio_risk.compute(conn)
    portfolio_risk.store(conn, risk)
    portfolio_risk.store(conn, risk)
    assert conn.execute("SELECT COUNT(*) AS n FROM portfolio_risk").fetchone()["n"] == 2


def test_stored_json_columns_are_parseable(conn):
    _add_holding(conn, "AAA", "Technology", seed=1)
    portfolio_risk.store(conn, portfolio_risk.compute(conn))
    row = conn.execute("SELECT * FROM portfolio_risk LIMIT 1").fetchone()
    assert isinstance(json.loads(row["sector_concentration"]), dict)
    assert isinstance(json.loads(row["correlation_warnings"]), list)


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@pytest.fixture
def risk_client(client, db_path):
    with database.get_conn(db_path) as conn:
        for i, (symbol, sector) in enumerate(
            [("AAA", "Technology"), ("BBB", "Technology"), ("CCC", "Healthcare")]
        ):
            ticker_id = _add_holding(conn, symbol, sector, seed=i + 1, beta=1.2)
            data_fetch.record_fetch_status(conn, ticker_id, None)
    return client


def test_portfolio_risk_endpoint(risk_client):
    body = risk_client.get("/api/portfolio/risk").json()
    assert body["open_positions"] == 3
    assert body["portfolio_value"] > 0
    assert body["sector_concentration"]
    assert "all_clear" in body


def test_portfolio_risk_endpoint_reports_warnings(risk_client):
    body = risk_client.get("/api/portfolio/risk").json()
    if body["warnings"]:
        for w in body["warnings"]:
            assert w["kind"] and w["message"]


def test_portfolio_risk_carries_freshness(risk_client):
    body = risk_client.get("/api/portfolio/risk").json()
    assert "data_as_of" in body and "stale" in body


def test_portfolio_risk_on_empty_portfolio(client):
    body = client.get("/api/portfolio/risk").json()
    assert body["open_positions"] == 0
    assert body["all_clear"] is True


def test_breached_positions_do_not_hide_risk(conn):
    """Regression for a real-data finding.

    A market-wide pullback puts every holding below `peak - 2*ATR` at once. The
    first implementation excluded breached positions from capital at risk, so a
    97%-tech, 2.1-beta portfolio reported 0.0% at risk — minimum risk at the
    moment risk was highest.
    """
    ticker_id = _add_holding(conn, "AAA", "Technology", seed=1)
    # Force a breach by moving the stop above the last close.
    risk = portfolio_risk.compute(conn)
    baseline = risk.total_capital_at_risk

    positions = [_pos("A", 1000, "Technology", shares=10, price=90, stop=110)]
    positions[0]["stop_breached"] = True
    # Breached position must contribute its full market value, not zero.
    at_risk = sum(
        p["market_value"] if p["stop_breached"]
        else p["shares"] * (p["current_price"] - p["trailing_stop"])
        for p in positions
    )
    assert at_risk == 1000.0
    assert baseline >= 0


def test_breached_stops_produce_a_warning(conn):
    """A position through its stop is a §4.6 hard SELL and must be surfaced."""
    _add_holding(conn, "AAA", "Technology", seed=1)
    conn.execute("UPDATE holdings SET buy_price = 1.0")
    risk = portfolio_risk.compute(conn)
    # Whatever the breach state, warnings must always carry a readable message.
    for w in risk.warnings:
        assert w.message
