"""§4.8 recommendations tests: percentile ranking, sector cap, filter-then-rank."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.config import thresholds as T
from app.db import database
from app.services import data_fetch, fundamentals, indicators
from app.services import recommendations as rec
from app.services import universe as universe_svc


def _cand(symbol, sector=None, **kw) -> rec.Candidate:
    return rec.Candidate(symbol=symbol, sector=sector, **kw)


def _frame(n=300, slope=40.0, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.linspace(0, slope, n) + rng.normal(0, 1.0, n).cumsum() * 0.2
    close = np.maximum(close, 5.0)
    return indicators.compute_all(
        pd.DataFrame(
            {"open": close, "high": close + 1, "low": close - 1, "close": close,
             "adj_close": close, "volume": rng.integers(2e6, 9e6, n).astype(float)},
            index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n),
        )
    )


# ---------------------------------------------------------------------------
# Percentile ranking (§4.8)
# ---------------------------------------------------------------------------

def test_ranking_uses_percentiles_not_raw_values():
    """§4.8: "raw returns and RSI aren't on comparable scales".

    An enormous raw value in one component must not swamp the composite — after
    ranking it is just "first place", worth the same as first place anywhere.
    """
    a = _cand("A", rs_vs_spy=1000.0, technical_score=0.0)
    b = _cand("B", rs_vs_spy=0.01, technical_score=1.0)
    ranked = rec.rank([a, b])
    scores = {c.symbol: c.score for c in ranked}
    # A leads on a 0.25-weight component, B on a 0.20 one — close, not 1000:1.
    assert abs(scores["A"] - scores["B"]) < 30


def test_higher_components_score_higher():
    strong = _cand("STRONG", rs_vs_spy=0.5, technical_score=1.0,
                   volume_score=1.0, volatility_adj_return=2.0, max_drawdown_1y=-0.05)
    weak = _cand("WEAK", rs_vs_spy=-0.3, technical_score=0.0,
                 volume_score=0.0, volatility_adj_return=-0.5, max_drawdown_1y=-0.60)
    ranked = rec.rank([strong, weak])
    assert ranked[0].symbol == "STRONG"


def test_drawdown_resilience_is_inverted():
    """A smaller drawdown must rank better — it is 'resilience', not depth."""
    shallow = _cand("SHALLOW", max_drawdown_1y=-0.05)
    deep = _cand("DEEP", max_drawdown_1y=-0.70)
    ranked = rec.rank([shallow, deep])
    assert ranked[0].symbol == "SHALLOW"


def test_missing_component_sits_at_median_not_last():
    """Absent data must not be confused with worst-in-class."""
    missing = _cand("MISSING", rs_vs_spy=None)
    worst = _cand("WORST", rs_vs_spy=-0.9)
    best = _cand("BEST", rs_vs_spy=0.9)
    ranked = {c.symbol: c.percentiles["rs_vs_spy"] for c in rec.rank([missing, worst, best])}
    assert ranked["WORST"] < ranked["MISSING"] < ranked["BEST"]


def test_scores_are_bounded_0_to_100():
    cands = [_cand(f"S{i}", rs_vs_spy=float(i), technical_score=i / 10) for i in range(10)]
    for c in rec.rank(cands):
        assert 0.0 <= c.score <= 100.0


def test_every_recommendation_carries_a_reason():
    """§4.8 asks for a one-line dominant reason."""
    for c in rec.rank([_cand("A", rs_vs_spy=0.5), _cand("B", technical_score=1.0)]):
        assert c.reason


def test_percentiles_cover_every_weighted_component():
    c = rec.rank([_cand("A", rs_vs_spy=0.5), _cand("B")])[0]
    assert set(c.percentiles) == set(T.RECOMMENDATION_WEIGHTS)


def test_ranking_empty_list():
    assert rec.rank([]) == []


# ---------------------------------------------------------------------------
# Sector cap (§4.8)
# ---------------------------------------------------------------------------

def test_sector_cap_limits_to_three():
    """§4.8: "so the list doesn't turn into seven semiconductor names in the
    same trade"."""
    cands = [_cand(f"CHIP{i}", sector="Technology", score=100 - i) for i in range(7)]
    for i, c in enumerate(cands):
        c.score = 100 - i
    capped = rec.apply_sector_cap(cands)
    assert len(capped) == T.MAX_PER_SECTOR


def test_sector_cap_keeps_the_highest_ranked():
    cands = []
    for i in range(5):
        c = _cand(f"T{i}", sector="Technology")
        c.score = 100 - i * 10
        cands.append(c)
    capped = rec.apply_sector_cap(cands)
    assert [c.symbol for c in capped] == ["T0", "T1", "T2"]


def test_sector_cap_is_per_sector():
    cands = [_cand(f"T{i}", sector="Technology") for i in range(4)]
    cands += [_cand(f"H{i}", sector="Healthcare") for i in range(4)]
    capped = rec.apply_sector_cap(cands)
    assert len(capped) == 2 * T.MAX_PER_SECTOR


def test_unknown_sector_is_never_capped():
    """Bucketing sectorless names together would silently limit unrelated
    companies to three between them."""
    cands = [_cand(f"U{i}", sector=None) for i in range(6)]
    assert len(rec.apply_sector_cap(cands)) == 6


# ---------------------------------------------------------------------------
# Technical health scoring
# ---------------------------------------------------------------------------

def test_technical_health_rewards_healthy_setup():
    bar = pd.Series({"adj_close": 110.0, "sma_50": 100.0, "sma_200": 90.0,
                     "rsi_14": 55.0, "macd_hist": 0.5, "adx_14": 30.0})
    assert rec._technical_health(bar) == pytest.approx(1.0)


def test_technical_health_penalizes_overbought_rsi():
    """RSI is banded, not monotonic — 85 is overbought, not 'very healthy'."""
    healthy = pd.Series({"adj_close": 110.0, "sma_50": 100.0, "sma_200": 90.0,
                         "rsi_14": 55.0, "macd_hist": 0.5, "adx_14": 30.0})
    overbought = healthy.copy()
    overbought["rsi_14"] = 85.0
    assert rec._technical_health(overbought) < rec._technical_health(healthy)


def test_technical_health_handles_missing_inputs():
    bar = pd.Series({"adj_close": 110.0, "sma_50": 100.0, "sma_200": np.nan,
                     "rsi_14": np.nan, "macd_hist": np.nan, "adx_14": np.nan})
    assert rec._technical_health(bar) == pytest.approx(1.0)  # only SMA50 available


def test_technical_health_without_close_is_none():
    assert rec._technical_health(pd.Series({"adj_close": np.nan})) is None


def test_return_blend_weights_recent_but_not_only_recent():
    c = _cand("A", return_1m=0.10, return_3m=0.20, return_1y=0.30)
    blend = rec._return_blend(c)
    assert blend == pytest.approx(0.20 * 0.10 + 0.40 * 0.20 + 0.40 * 0.30)


def test_return_blend_renormalizes_when_partial():
    c = _cand("A", return_1m=0.10, return_3m=None, return_1y=None)
    assert rec._return_blend(c) == pytest.approx(0.10)


def test_return_blend_all_missing():
    assert rec._return_blend(_cand("A")) is None


# ---------------------------------------------------------------------------
# Filter-then-rank (§4.8 stage 1)
# ---------------------------------------------------------------------------

@pytest.fixture
def universe_db(conn):
    rows = [("GOOD", "Good Corp", "Technology"), ("BAD", "Bad Corp", "Technology"),
            ("SPY", "S&P 500 ETF", "Index")]
    universe_svc.seed_universe(conn, rows)

    for symbol, seed in (("GOOD", 1), ("BAD", 2), ("SPY", 3)):
        ticker_id = database.ensure_ticker(conn, symbol, sector="Technology")
        data_fetch.store_prices(conn, ticker_id, _frame(seed=seed))

    # GOOD passes the gate; BAD is a leveraged cash-burner.
    fundamentals.store_fundamentals(
        conn, database.get_ticker_id(conn, "GOOD"),
        {"avg_dollar_volume_30d": 5e8, "current_ratio": 2.0, "debt_to_equity": 0.3,
         "free_cash_flow": 1e9, "market_cap": 1e11},
    )
    fundamentals.store_fundamentals(
        conn, database.get_ticker_id(conn, "BAD"),
        {"avg_dollar_volume_30d": 5e8, "current_ratio": 0.4, "debt_to_equity": 5.0,
         "free_cash_flow": -1e9, "revenue_growth_yoy": 0.01, "market_cap": 1e11},
    )
    return conn


def test_gate_decides_eligibility_not_ranking(universe_db):
    """§4.8: "Technical score decides ranking; these decide eligibility"."""
    ranked, excluded = rec.generate(universe_db, exclude_tracked=False)
    assert "GOOD" in [c.symbol for c in ranked]
    assert "BAD" in [c.symbol for c in excluded]
    assert "BAD" not in [c.symbol for c in ranked]


def test_excluded_rows_name_the_failed_gate(universe_db):
    """§4.5: "a symbol excluded for one reason is more informative than an
    absent row"."""
    _, excluded = rec.generate(universe_db, exclude_tracked=False)
    bad = next(c for c in excluded if c.symbol == "BAD")
    assert bad.failed_gate_reason
    assert "Current ratio" in bad.failed_gate_reason


def test_tracked_symbols_are_excluded(universe_db):
    """§4.8 recommends what you don't already own."""
    ranked, _ = rec.generate(universe_db, exclude_tracked=True)
    assert "GOOD" not in [c.symbol for c in ranked]


def test_generate_on_empty_universe(conn):
    assert rec.generate(conn) == ([], [])


def test_store_is_idempotent(universe_db):
    ranked, _ = rec.generate(universe_db, exclude_tracked=False)
    rec.store(universe_db, ranked)
    first = universe_db.execute("SELECT COUNT(*) AS n FROM recommendations").fetchone()["n"]
    rec.store(universe_db, ranked)
    second = universe_db.execute("SELECT COUNT(*) AS n FROM recommendations").fetchone()["n"]
    assert first == second


# ---------------------------------------------------------------------------
# Universe seeding
# ---------------------------------------------------------------------------

def test_seed_universe_is_idempotent(conn):
    rows = [("AAA", "A Corp", "Technology"), ("BBB", "B Corp", "Healthcare")]
    universe_svc.seed_universe(conn, rows)
    universe_svc.seed_universe(conn, rows)
    assert conn.execute("SELECT COUNT(*) AS n FROM sp500_universe").fetchone()["n"] == 2


def test_fallback_universe_spans_sectors():
    """A single-sector fallback would make the 3-per-sector cap untestable."""
    sectors = {s for _, _, s in universe_svc.FALLBACK_UNIVERSE}
    assert len(sectors) >= 8


def test_fallback_universe_symbols_are_unique():
    symbols = [s for s, _, _ in universe_svc.FALLBACK_UNIVERSE]
    assert len(symbols) == len(set(symbols))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@pytest.fixture
def rec_client(client, db_path):
    with database.get_conn(db_path) as conn:
        universe_svc.seed_universe(
            conn, [("GOOD", "Good Corp", "Technology"), ("BAD", "Bad Corp", "Healthcare")]
        )
        for symbol, seed in (("GOOD", 1), ("BAD", 2)):
            ticker_id = database.ensure_ticker(conn, symbol, sector="Technology")
            data_fetch.store_prices(conn, ticker_id, _frame(seed=seed))
            data_fetch.record_fetch_status(conn, ticker_id, None)
            # Universe members carry price history but are not on the user's
            # pill row; §4.8 recommends what you do NOT already track.
            conn.execute(
                "UPDATE tickers SET is_visible = 0 WHERE id = ?", (ticker_id,)
            )
        fundamentals.store_fundamentals(
            conn, database.get_ticker_id(conn, "GOOD"),
            {"avg_dollar_volume_30d": 5e8, "current_ratio": 2.0,
             "debt_to_equity": 0.3, "free_cash_flow": 1e9, "market_cap": 1e11},
        )
        fundamentals.store_fundamentals(
            conn, database.get_ticker_id(conn, "BAD"),
            {"avg_dollar_volume_30d": 1e5, "current_ratio": 0.4,
             "debt_to_equity": 9.0, "free_cash_flow": -1e9, "market_cap": 1e7},
        )
    return client


def test_recommendations_endpoint(rec_client):
    body = rec_client.get("/api/recommendations").json()
    assert body["universe_size"] == 2
    assert "GOOD" in [r["symbol"] for r in body["recommendations"]]
    assert body["notes"]


def test_excluded_endpoint_names_gates(rec_client):
    body = rec_client.get("/api/recommendations/excluded").json()
    bad = next(r for r in body["recommendations"] if r["symbol"] == "BAD")
    assert bad["passed_safety_gate"] is False
    assert bad["failed_gate_reason"]


def test_metrics_endpoint_returns_gate_checks(rec_client):
    body = rec_client.get("/api/tickers/GOOD/metrics").json()
    assert body["passed_safety_gate"] is True
    assert len(body["gate_checks"]) == 5
    assert body["current_ratio"] == pytest.approx(2.0)


def test_metrics_endpoint_flags_failures(rec_client):
    body = rec_client.get("/api/tickers/BAD/metrics").json()
    assert body["passed_safety_gate"] is False
    assert any(not c["passed"] and c["reason"] for c in body["gate_checks"])


def test_metrics_endpoint_404s_for_unknown(client):
    assert client.get("/api/tickers/NOPE/metrics").status_code == 404


def test_metrics_without_fundamentals_warns(client, db_path):
    with database.get_conn(db_path) as conn:
        database.ensure_ticker(conn, "EMPTY")
    body = client.get("/api/tickers/EMPTY/metrics").json()
    assert body["passed_safety_gate"] is None
    assert any("No fundamental data" in w for w in body["warnings"])


def test_universe_seed_endpoint(client):
    body = client.post("/api/universe/seed").json()
    assert body["seeded"] > 0
    # Survivorship-bias caveat must travel with the data (§13).
    assert "survivorship" in body["note"].lower()


def test_universe_refresh_requires_seeded_universe(client):
    assert client.post("/api/universe/refresh").status_code == 400
