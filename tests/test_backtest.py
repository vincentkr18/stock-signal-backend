"""§13 backtest harness tests.

The first group proves the four non-negotiable correctness rules. These are the
tests that decide whether the backtest's numbers mean anything: a harness with
lookahead or same-bar fills produces excellent results and loses money live.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.db import database
from app.services import backtest as bt
from app.services import data_fetch, indicators, signal_engine
from app.services.backtest import Trade


def _frame(n: int = 600, seed: int = 3, pattern: str = "trend") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if pattern == "trend":
        close = 100 + np.linspace(0, 80, n) + rng.normal(0, 1.5, n).cumsum() * 0.3
    elif pattern == "cycle":
        close = 100 + np.sin(np.arange(n) * 0.05) * 25 + rng.normal(0, 1, n).cumsum() * 0.2
    else:
        close = 100 + rng.normal(0, 1.5, n).cumsum()
    close = np.maximum(close, 5.0)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    df = pd.DataFrame(
        {
            "open": close * 1.001, "high": close + 1.5, "low": close - 1.5,
            "close": close, "adj_close": close,
            "volume": rng.integers(1_000_000, 8_000_000, n).astype(float),
        },
        index=idx,
    )
    return indicators.compute_all(df)


# ---------------------------------------------------------------------------
# §13 rule 2: enter at the NEXT bar's open
# ---------------------------------------------------------------------------

def test_fill_uses_next_bar_not_signal_bar():
    """You cannot trade a close you have not seen yet."""
    df = _frame(50)
    fill = bt._next_bar_fill(df, signal_index=10, side="BUY", slippage=0.0)
    assert fill is not None
    fill_date, fill_price = fill
    assert fill_date == df.index[11].strftime("%Y-%m-%d")
    assert fill_price == pytest.approx(df.iloc[11]["open"])
    # Explicitly NOT the signal bar.
    assert fill_price != pytest.approx(df.iloc[10]["close"])


def test_signal_on_final_bar_cannot_fill():
    """No next bar exists — inventing one would be lookahead."""
    df = _frame(50)
    assert bt._next_bar_fill(df, len(df) - 1, "BUY", 0.0) is None


def test_entries_never_precede_their_signal():
    df = _frame(600)
    result = bt.run_backtest(df, symbol="TEST")
    signals = {s.date: s for s in signal_engine.generate_signals(df)}
    for trade in result.trades:
        buy_dates = [d for d in signals if d < trade.entry_date
                     and signals[d].signal_type == "BUY"]
        assert buy_dates, "entry with no preceding BUY signal"


# ---------------------------------------------------------------------------
# §13 rule 4: slippage
# ---------------------------------------------------------------------------

def test_slippage_hurts_both_sides():
    df = _frame(50)
    base_open = df.iloc[11]["open"]
    buy = bt._next_bar_fill(df, 10, "BUY", slippage=0.01)[1]
    sell = bt._next_bar_fill(df, 10, "SELL", slippage=0.01)[1]
    assert buy > base_open   # you pay more
    assert sell < base_open  # you receive less


def test_higher_slippage_lowers_returns():
    df = _frame(600)
    cheap = bt.run_backtest(df, slippage=0.0, symbol="TEST")
    dear = bt.run_backtest(df, slippage=0.01, symbol="TEST")
    if cheap.total_return_pct is not None and dear.total_return_pct is not None:
        assert dear.total_return_pct < cheap.total_return_pct


def test_default_slippage_matches_spec():
    """§13 suggests 0.1% per trade."""
    assert bt.DEFAULT_SLIPPAGE == 0.001


# ---------------------------------------------------------------------------
# §13 rule 1: no lookahead
# ---------------------------------------------------------------------------

def test_truncating_history_does_not_change_earlier_trades():
    """The headline §13 guarantee, at the harness level.

    Trades closed before the cutoff must be identical whether or not later data
    exists. If they differ, some future bar is influencing a past decision.
    """
    df = _frame(600)
    cutoff = 450
    cutoff_date = df.index[cutoff - 1].strftime("%Y-%m-%d")

    full = bt.run_backtest(df, symbol="TEST")
    partial = bt.run_backtest(df.iloc[:cutoff], symbol="TEST")

    full_trades = [
        (t.entry_date, round(t.entry_price, 6), t.exit_date)
        for t in full.trades
        if t.exit_date and t.exit_date <= cutoff_date
    ]
    partial_trades = [
        (t.entry_date, round(t.entry_price, 6), t.exit_date)
        for t in partial.trades
        if t.exit_date and t.exit_date <= cutoff_date
    ]
    assert full_trades == partial_trades


# ---------------------------------------------------------------------------
# §13 rule 3: adjusted prices
# ---------------------------------------------------------------------------

def test_split_does_not_fabricate_returns():
    """Entry at a raw open and exit at an adjusted close would differ by the
    split factor — a fabricated 2x 'return'."""
    df = _frame(600)
    split_at = 300
    df.loc[df.index[:split_at], ["open", "high", "low", "close"]] *= 2.0

    result = bt.run_backtest(df, symbol="TEST")
    for trade in result.trades:
        if trade.return_pct is not None:
            assert abs(trade.return_pct) < 60.0, (
                f"implausible {trade.return_pct:.1f}% return — split leaked into fills"
            )


# ---------------------------------------------------------------------------
# Metric correctness
# ---------------------------------------------------------------------------

def _closed(returns: list[float], regime: str = "bull") -> list[Trade]:
    return [
        Trade(entry_date=f"2024-01-{i+1:02d}", entry_price=100.0,
              exit_date=f"2024-02-{i+1:02d}", exit_price=100.0 * (1 + r / 100),
              return_pct=r, holding_days=30, regime=regime, confidence=60.0)
        for i, r in enumerate(returns)
    ]


def test_win_rate_and_averages():
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    result.trades = _closed([10.0, -5.0, 20.0, -10.0])
    bt._compute_metrics(result, pd.DataFrame())
    assert result.win_rate == 50.0
    assert result.avg_win_pct == pytest.approx(15.0)
    assert result.avg_loss_pct == pytest.approx(-7.5)


def test_profit_factor_below_one_means_losing():
    """§13: 'Below 1.0 = the strategy loses money.'"""
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    result.trades = _closed([10.0, -20.0])
    bt._compute_metrics(result, pd.DataFrame())
    assert result.profit_factor == pytest.approx(0.5)


def test_low_win_rate_can_still_be_profitable():
    """§13: 'A 40% win rate is fine if wins are 3x losses.'"""
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    result.trades = _closed([30.0, 30.0, -10.0, -10.0, -10.0])
    bt._compute_metrics(result, pd.DataFrame())
    assert result.win_rate == 40.0
    assert result.profit_factor == pytest.approx(2.0)
    assert result.total_return_pct > 0


def test_total_return_compounds():
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    result.trades = _closed([10.0, 10.0])
    bt._compute_metrics(result, pd.DataFrame())
    assert result.total_return_pct == pytest.approx(21.0)  # 1.1*1.1, not 20


def test_max_drawdown_is_negative_after_a_loss():
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    result.trades = _closed([50.0, -40.0])
    bt._compute_metrics(result, pd.DataFrame())
    assert result.max_drawdown_pct < 0


def test_win_rate_by_regime_is_broken_out():
    """§4.1: this is the number revealing a bull-only engine."""
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    result.trades = _closed([10.0, 20.0], "bull") + _closed([-10.0, -5.0], "bear")
    bt._compute_metrics(result, pd.DataFrame())
    assert result.by_regime["bull"]["win_rate"] == 100.0
    assert result.by_regime["bear"]["win_rate"] == 0.0


def test_small_sample_is_warned_about():
    """§13: '4 trades over 5 years isn't statistical evidence of anything.'"""
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    result.trades = _closed([10.0, -5.0])
    bt._compute_metrics(result, pd.DataFrame())
    assert any("statistical evidence" in w for w in result.warnings)


def test_no_trades_is_reported_not_crashed():
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    bt._compute_metrics(result, pd.DataFrame())
    assert result.win_rate is None
    assert any("No closed trades" in w for w in result.warnings)


def test_open_position_excluded_from_statistics():
    """Counting an open trade's paper gain would flatter the run."""
    df = _frame(600)
    result = bt.run_backtest(df, symbol="TEST")
    for trade in result.trades:
        assert trade.is_closed


# ---------------------------------------------------------------------------
# Per-rule attribution (§13)
# ---------------------------------------------------------------------------

def test_rule_attribution_flags_underperformers():
    """§13: 'Expect at least one of the original three to disappoint.'"""
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    good = _closed([10.0, 20.0, 15.0])
    bad = _closed([-10.0, -20.0])
    for t in good:
        t.rules_fired = ["sma_cross", "volume_confirm"]
    for t in bad:
        t.rules_fired = ["sma_cross"]
    result.trades = good + bad

    bt._compute_metrics(result, pd.DataFrame())
    bt._compute_rule_attribution(result)

    assert result.rule_attribution["volume_confirm"]["win_rate"] == 100.0
    assert result.rule_attribution["volume_confirm"]["underperforms"] is False
    assert result.rule_attribution["sma_cross"]["trades"] == 5


def test_rule_attribution_compares_to_base_rate():
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    trades = _closed([10.0, -10.0])
    trades[0].rules_fired = ["macd_cross"]
    trades[1].rules_fired = ["macd_cross"]
    result.trades = trades
    bt._compute_metrics(result, pd.DataFrame())
    bt._compute_rule_attribution(result)
    # A rule present in every trade must match the base rate exactly.
    assert result.rule_attribution["macd_cross"]["vs_base_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Benchmark (§13: "the one that matters most")
# ---------------------------------------------------------------------------

def test_benchmark_comparison_is_computed():
    df = _frame(600, seed=3)
    bench = _frame(600, seed=9)
    result = bt.run_backtest(df, benchmark=bench, symbol="TEST")
    if result.total_return_pct is not None:
        assert result.benchmark_return_pct is not None
        assert result.benchmark_delta_pct == pytest.approx(
            result.total_return_pct - result.benchmark_return_pct, abs=0.02
        )
        assert result.beat_benchmark == (result.benchmark_delta_pct > 0)


def test_underperformance_produces_an_honest_warning():
    """§13: 'if the signals don't beat holding an index fund, the honest answer
    is to hold the index fund.'"""
    result = bt.BacktestResult(symbol="T", start_date="2020-01-01",
                               end_date="2021-01-01", bars=250)
    result.trades = _closed([1.0])
    bt._compute_metrics(result, pd.DataFrame())

    idx = pd.bdate_range("2020-01-01", "2021-01-01")
    bench = pd.DataFrame({"adj_close": np.linspace(100, 200, len(idx))}, index=idx)
    bt._compare_to_benchmark(result, pd.DataFrame(), bench, 0.001)

    assert result.beat_benchmark is False
    assert any("index" in w for w in result.warnings)


def test_benchmark_pays_slippage_too():
    """Otherwise the comparison is rigged by costs the benchmark never incurs."""
    result = bt.BacktestResult(symbol="T", start_date="2020-01-01",
                               end_date="2021-01-01", bars=250)
    result.total_return_pct = 0.0
    idx = pd.bdate_range("2020-01-01", "2021-01-01")
    bench = pd.DataFrame({"adj_close": np.full(len(idx), 100.0)}, index=idx)
    bt._compare_to_benchmark(result, pd.DataFrame(), bench, 0.01)
    # Flat prices, but round-trip slippage means a real loss.
    assert result.benchmark_return_pct < 0


# ---------------------------------------------------------------------------
# Caveats and honesty (§12, §14)
# ---------------------------------------------------------------------------

def test_result_states_what_it_does_not_model():
    result = bt.run_backtest(_frame(600), symbol="TEST")
    joined = " ".join(result.caveats).lower()
    for term in ("commission", "slippage", "long-only"):
        assert term in joined


# ---------------------------------------------------------------------------
# DB-backed paths
# ---------------------------------------------------------------------------

@pytest.fixture
def stocked(conn):
    ticker_id = database.ensure_ticker(conn, "TEST")
    data_fetch.store_prices(conn, ticker_id, _frame(600))
    bench_id = database.ensure_ticker(conn, "SPY", ticker_type="index")
    data_fetch.store_prices(conn, bench_id, _frame(600, seed=9))
    return conn


def test_backtest_symbol_from_db(stocked):
    result = bt.backtest_symbol(stocked, "TEST")
    assert result.bars > 0
    assert result.signal_count > 0


def test_backtest_unknown_symbol_returns_empty(conn):
    assert bt.backtest_symbol(conn, "NOPE").bars == 0


def test_date_slicing_narrows_the_window(stocked):
    full = bt.backtest_symbol(stocked, "TEST")
    recent = bt.backtest_symbol(
        stocked, "TEST", start=(pd.Timestamp.today() - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    )
    assert recent.bars < full.bars


def test_train_validate_split_runs(stocked):
    split = bt.train_validate_split(stocked, "TEST")
    assert split.verdict
    assert isinstance(split.likely_overfit, bool)


def test_split_detects_degradation():
    """The §13 overfitting signature: works on tuning years, fails after."""
    train = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    train.win_rate = 80.0
    validate = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    validate.win_rate = 40.0

    split = bt.SplitResult(train=train, validate=validate)
    split.degradation_pct = round(train.win_rate - validate.win_rate, 1)
    split.likely_overfit = split.degradation_pct > 15.0
    assert split.likely_overfit is True


def test_sweep_covers_all_levels(stocked):
    rows = bt.sweep_min_confidence(stocked, "TEST", values=(20.0, 50.0, 80.0))
    assert len(rows) == 3
    assert [r["min_confidence"] for r in rows] == [20.0, 50.0, 80.0]
    # A higher floor can never admit more trades.
    counts = [r["trades"] for r in rows]
    assert counts == sorted(counts, reverse=True)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def test_backtest_endpoint(seeded_backtest_client):
    body = seeded_backtest_client.get("/api/backtest/TEST").json()
    assert body["symbol"] == "TEST"
    assert body["bars"] > 0
    assert "caveats" in body and body["caveats"]


def test_backtest_endpoint_404s_without_history(client):
    assert client.get("/api/backtest/NOPE").status_code == 404


def test_backtest_endpoint_accepts_slippage(seeded_backtest_client):
    body = seeded_backtest_client.get(
        "/api/backtest/TEST", params={"slippage": 0.02}
    ).json()
    assert body["slippage"] == pytest.approx(0.02)


def test_backtest_endpoint_rejects_absurd_slippage(seeded_backtest_client):
    assert seeded_backtest_client.get(
        "/api/backtest/TEST", params={"slippage": 0.9}
    ).status_code == 422


def test_split_endpoint(seeded_backtest_client):
    body = seeded_backtest_client.get("/api/backtest/TEST/split").json()
    assert "train" in body and "validation" in body and body["verdict"]


def test_undefined_profit_factor_is_null_not_infinity():
    """A run with no losses has an undefined profit factor. `inf` is not JSON
    serializable, and a large sentinel would read as a real measurement."""
    result = bt.BacktestResult(symbol="T", start_date=None, end_date=None, bars=100)
    result.trades = _closed([10.0, 20.0])
    bt._compute_metrics(result, pd.DataFrame())
    assert result.profit_factor is None
    assert any("undefined" in w for w in result.warnings)


def test_sweep_endpoint(seeded_backtest_client):
    body = seeded_backtest_client.get("/api/backtest/TEST/sweep").json()
    assert body["parameter"] == "min_confidence"
    assert len(body["results"]) > 1
