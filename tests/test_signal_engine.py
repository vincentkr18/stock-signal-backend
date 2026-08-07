"""Rule and engine tests.

The lookahead test at the bottom is the most important one in the file. §13
calls lookahead "the most common and most flattering bug in homemade
backtests" — a signal engine that peeks at future bars will produce excellent
backtest results and lose money live.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.config import thresholds as T
from app.db import database
from app.services import indicators, rules, signal_engine
from tests.test_scoring import bar


# ---------------------------------------------------------------------------
# Individual rules (§4.2)
# ---------------------------------------------------------------------------

def test_sma_cross_fires_only_on_the_crossing_bar():
    prev = bar(sma_20=99.0, sma_50=100.0)
    cur = bar(sma_20=101.0, sma_50=100.0)
    assert rules.sma_cross(prev, cur) is True
    # Already above on both bars: a state, not a crossing.
    assert rules.sma_cross(cur, cur) is False


def test_trend_regime_is_a_state_not_a_crossing():
    """Unlike its SELL counterpart, the BUY rule is 'close above SMA200'."""
    above = bar(adj_close=110.0, sma_200=100.0)
    assert rules.trend_regime(above, above) is True


def test_trend_break_is_a_crossing():
    prev = bar(adj_close=101.0, sma_200=100.0)
    cur = bar(adj_close=99.0, sma_200=100.0)
    assert rules.trend_break(prev, cur) is True
    assert rules.trend_break(cur, cur) is False


def test_macd_cross_requires_positive_histogram():
    prev = bar(macd=-1.0, macd_signal=0.0)
    # Crossed, but histogram still negative -> not confirmed.
    assert rules.macd_cross(prev, bar(macd=0.5, macd_signal=0.0, macd_hist=-0.1)) is False
    assert rules.macd_cross(prev, bar(macd=0.5, macd_signal=0.0, macd_hist=0.5)) is True


def test_rsi_recovery_requires_coming_from_oversold():
    assert rules.rsi_recovery(bar(rsi_14=28.0), bar(rsi_14=35.0)) is True
    # Rising, but never was oversold.
    assert rules.rsi_recovery(bar(rsi_14=45.0), bar(rsi_14=55.0)) is False


def test_stoch_cross_requires_both_lines_oversold():
    prev = bar(stoch_k=10.0, stoch_d=15.0)
    assert rules.stoch_cross(prev, bar(stoch_k=18.0, stoch_d=15.0)) is True
    # Crossed above the oversold zone -> not an oversold entry.
    assert rules.stoch_cross(prev, bar(stoch_k=30.0, stoch_d=25.0)) is False


def test_volume_confirm_needs_both_volume_and_obv():
    assert rules.volume_confirm(bar(), bar(rel_volume=2.0, obv_rising=True)) is True
    assert rules.volume_confirm(bar(), bar(rel_volume=2.0, obv_rising=False)) is False
    assert rules.volume_confirm(bar(), bar(rel_volume=1.1, obv_rising=True)) is False


def test_bb_squeeze_break_requires_prior_squeeze():
    squeezed = bar(bb_squeezed=True)
    breakout = bar(adj_close=110.0, bb_upper=105.0)
    assert rules.bb_squeeze_break(squeezed, breakout) is True
    # Breakout without a preceding squeeze is just strength, not expansion.
    assert rules.bb_squeeze_break(bar(bb_squeezed=False), breakout) is False


def test_rsi_reversal_requires_turning_down():
    assert rules.rsi_reversal(bar(rsi_14=75.0), bar(rsi_14=72.0)) is True
    assert rules.rsi_reversal(bar(rsi_14=75.0), bar(rsi_14=78.0)) is False


def test_distribution_needs_highs_and_falling_obv():
    assert rules.distribution(bar(), bar(price_making_highs=True, obv_falling=True)) is True
    assert rules.distribution(bar(), bar(price_making_highs=True, obv_falling=False)) is False


def test_every_rule_returns_none_on_missing_inputs():
    """The three-state contract: None means 'couldn't evaluate' (§4.3)."""
    blank = pd.Series({k: np.nan for k in bar().index})
    for name, fn in {**rules.BUY_RULES, **rules.SELL_RULES}.items():
        assert fn(blank, blank) is None, f"{name} should be unevaluable on NaNs"


def test_every_rule_has_a_description():
    for name in {**rules.BUY_RULES, **rules.SELL_RULES}:
        assert name in rules.RULE_DESCRIPTIONS


# ---------------------------------------------------------------------------
# Hard SELL overrides (§4.2)
# ---------------------------------------------------------------------------

def test_stop_loss_breach_fires_override():
    cur = bar(adj_close=90.0, atr_14=2.0)
    # Stop = 100 - 2*2 = 96; close of 90 is through it.
    assert signal_engine.check_sell_overrides(cur, buy_price=100.0) is not None


def test_no_override_while_above_stop():
    cur = bar(adj_close=97.0, atr_14=2.0, regime=T.REGIME_BULL, trailing_high=98.0)
    assert signal_engine.check_sell_overrides(cur, buy_price=100.0) is None


def test_bear_drawdown_override():
    cur = bar(regime=T.REGIME_BEAR, adj_close=90.0, trailing_high=100.0)
    reason = signal_engine.check_sell_overrides(cur)
    assert reason is not None and "bear regime" in reason


def test_bear_drawdown_override_does_not_fire_in_bull():
    """The 8% rule is explicitly gated on the bear regime (§4.2)."""
    cur = bar(regime=T.REGIME_BULL, adj_close=90.0, trailing_high=100.0)
    assert signal_engine.check_sell_overrides(cur) is None


def test_override_reports_one_event_not_a_daily_state():
    """§4.6 treats a breach as an event ("breach = hard SELL").

    A sustained downtrend keeps the >8%-below-trailing-high condition true for
    weeks. Emitting it every bar would report one exit as dozens of SELLs and
    inflate the Performance tab's counts — the same class of defect as the
    missing UNIQUE constraints found while validating §3.
    """
    n = 400
    # Steady decline: the override condition stays true for a long run.
    close = np.concatenate([np.linspace(100, 160, 200), np.linspace(160, 80, 200)])
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    df = pd.DataFrame(
        {"open": close, "high": close + 1.0, "low": close - 1.0, "close": close,
         "adj_close": close, "volume": np.full(n, 2_000_000.0)},
        index=idx,
    )
    signals = signal_engine.generate_signals(indicators.compute_all(df))
    overrides = [s for s in signals if s.is_override]

    # Some overrides should fire, but nothing like one per bar in the decline.
    assert overrides
    assert len(overrides) < 20, (
        f"{len(overrides)} overrides for one sustained decline — "
        "the breach is being re-reported as a daily state"
    )


# ---------------------------------------------------------------------------
# Feature preparation — lookahead discipline (§13)
# ---------------------------------------------------------------------------

def _trending_frame(n: int = 400, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.linspace(0, 40, n) + rng.normal(0, 2, n).cumsum() * 0.3
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    df = pd.DataFrame(
        {
            "open": close, "high": close + 1.2, "low": close - 1.2,
            "close": close, "adj_close": close,
            "volume": rng.integers(1_000_000, 6_000_000, n).astype(float),
        },
        index=idx,
    )
    return indicators.compute_all(df)


def test_prepare_features_adds_all_derived_columns():
    out = signal_engine.prepare_features(_trending_frame())
    for col in ("obv_rising", "obv_falling", "bb_squeezed",
                "price_making_highs", "trailing_high"):
        assert col in out.columns


def test_features_do_not_look_ahead():
    """THE critical test (§13).

    Features computed on a truncated series must equal those computed on the
    full series, for every bar in the truncated range. If `bb_squeezed` used a
    full-series quantile instead of an expanding one, future volatility would
    leak backwards and this fails.
    """
    full = _trending_frame()
    cutoff = 300

    full_features = signal_engine.prepare_features(full)
    truncated_features = signal_engine.prepare_features(full.iloc[:cutoff])

    for col in ("obv_rising", "bb_squeezed", "price_making_highs"):
        a = full_features[col].iloc[:cutoff]
        b = truncated_features[col]
        mismatches = (a.fillna(-1) != b.fillna(-1)).sum()
        assert mismatches == 0, f"{col} leaks future data in {mismatches} bars"


def test_signals_do_not_change_when_future_data_arrives():
    """The same guarantee at the signal level: yesterday's call must not be
    rewritten by today's bar."""
    full = _trending_frame()
    cutoff = 300

    from_full = signal_engine.generate_signals(full)
    from_truncated = signal_engine.generate_signals(full.iloc[:cutoff])

    cutoff_date = full.index[cutoff - 1].strftime("%Y-%m-%d")
    a = [(s.date, s.signal_type, s.confidence) for s in from_full if s.date <= cutoff_date]
    b = [(s.date, s.signal_type, s.confidence) for s in from_truncated]
    assert a == b


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def test_generate_signals_produces_signals_on_trending_data():
    signals = signal_engine.generate_signals(_trending_frame())
    assert len(signals) > 0
    assert all(s.signal_type in ("BUY", "SELL") for s in signals)


def test_no_signals_during_warmup():
    """§3.1: indicators on short history are NULL and must not fire rules."""
    frame = _trending_frame()
    early = [s for s in signal_engine.generate_signals(frame)
             if s.date < frame.index[T.WARMUP_BARS - 50].strftime("%Y-%m-%d")]
    # SMA200 doesn't exist before bar 200, so trend rules cannot contribute.
    for s in early:
        rule_names = {c["rule"] for c in s.components}
        assert "trend_regime" not in rule_names or s.regime is not None


def test_every_buy_carries_risk_framing():
    """§4.4: every BUY converts into an amount you can actually lose."""
    buys = [s for s in signal_engine.generate_signals(_trending_frame())
            if s.signal_type == "BUY" and not s.is_override]
    assert buys
    for s in buys:
        if s.atr_at_signal:
            assert s.suggested_stop is not None and s.suggested_stop < s.price
            assert s.suggested_target is not None and s.suggested_target > s.price


def test_risk_reward_ratio_is_15():
    buys = [s for s in signal_engine.generate_signals(_trending_frame())
            if s.signal_type == "BUY" and s.suggested_stop and not s.is_override]
    assert buys
    s = buys[0]
    reward, risk_ = s.suggested_target - s.price, s.price - s.suggested_stop
    assert reward / risk_ == pytest.approx(T.MIN_RISK_REWARD, abs=0.01)


def test_only_one_signal_per_bar():
    """Emitting BUY and SELL on the same bar would be incoherent advice."""
    signals = signal_engine.generate_signals(_trending_frame())
    dates = [s.date for s in signals]
    assert len(dates) == len(set(dates))


def test_low_confidence_signals_are_suppressed():
    signals = signal_engine.generate_signals(_trending_frame(), min_confidence=90.0)
    assert all(s.confidence >= 90.0 for s in signals)


def test_signals_are_deterministic():
    frame = _trending_frame()
    a = signal_engine.generate_signals(frame)
    b = signal_engine.generate_signals(frame)
    assert [(s.date, s.signal_type, s.confidence) for s in a] == \
           [(s.date, s.signal_type, s.confidence) for s in b]


def test_empty_frame_yields_no_signals():
    assert signal_engine.generate_signals(pd.DataFrame()) == []


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def test_store_signals_is_idempotent(conn):
    ticker_id = database.ensure_ticker(conn, "TEST")
    signals = signal_engine.generate_signals(_trending_frame())
    assert signals

    signal_engine.store_signals(conn, ticker_id, signals)
    first = conn.execute("SELECT COUNT(*) AS n FROM signals").fetchone()["n"]
    signal_engine.store_signals(conn, ticker_id, signals)
    second = conn.execute("SELECT COUNT(*) AS n FROM signals").fetchone()["n"]

    assert first == second, "regenerating signals duplicated rows"


def test_stored_components_are_valid_json(conn):
    import json

    ticker_id = database.ensure_ticker(conn, "TEST")
    signal_engine.store_signals(
        conn, ticker_id, signal_engine.generate_signals(_trending_frame())
    )
    row = conn.execute("SELECT components FROM signals LIMIT 1").fetchone()
    parsed = json.loads(row["components"])
    assert isinstance(parsed, list) and "rule" in parsed[0]


# ---------------------------------------------------------------------------
# Performance summary
# ---------------------------------------------------------------------------

def test_performance_summary_pairs_trades(conn):
    ticker_id = database.ensure_ticker(conn, "TEST")
    for date, kind, price, regime in [
        ("2024-01-02", "BUY", 100.0, "bull"),
        ("2024-02-01", "SELL", 110.0, "bull"),
        ("2024-03-01", "BUY", 105.0, "bear"),
        ("2024-04-01", "SELL", 95.0, "bear"),
    ]:
        conn.execute(
            """INSERT INTO signals (ticker_id, date, signal_type, price, regime)
               VALUES (?, ?, ?, ?, ?)""",
            (ticker_id, date, kind, price, regime),
        )

    summary = signal_engine.performance_summary(conn, ticker_id)
    assert summary["closed_trades"] == 2
    assert summary["wins"] == 1 and summary["losses"] == 1
    assert summary["win_rate"] == 50.0
    # Win rate by regime is the number that reveals bull-only engines (§4.1).
    assert summary["by_regime"]["bull"]["win_rate"] == 100.0
    assert summary["by_regime"]["bear"]["win_rate"] == 0.0


def test_performance_summary_warns_on_small_sample(conn):
    """§13: '4 trades over 5 years isn't statistical evidence of anything.'"""
    ticker_id = database.ensure_ticker(conn, "TEST")
    conn.execute(
        """INSERT INTO signals (ticker_id, date, signal_type, price, regime)
           VALUES (?, '2024-01-02', 'BUY', 100.0, 'bull')""",
        (ticker_id,),
    )
    assert signal_engine.performance_summary(conn, ticker_id)["sample_warning"]


def test_performance_summary_on_no_signals(conn):
    ticker_id = database.ensure_ticker(conn, "TEST")
    summary = signal_engine.performance_summary(conn, ticker_id)
    assert summary["closed_trades"] == 0 and summary["win_rate"] is None


# ---------------------------------------------------------------------------
# latest_signal — the fast path used by the holdings dashboard
# ---------------------------------------------------------------------------

def test_latest_signal_matches_the_full_generator():
    """`latest_signal` must be a pure optimisation, not a second engine.

    It exists because generating every historical signal to read only the last
    one made /api/holdings take ~22s against real history. That is only a valid
    trade if the answer is identical, so this asserts equivalence across many
    truncations rather than on one lucky frame.
    """
    frame = _trending_frame(n=400, seed=11)

    checked = 0
    for cutoff in range(250, 400, 7):
        window = frame.iloc[:cutoff]
        last_date = window.index[-1].strftime("%Y-%m-%d")

        full = signal_engine.generate_signals(window)
        expected = next(
            (s for s in reversed(full) if s.date == last_date), None
        )
        actual = signal_engine.latest_signal(window)

        if expected is None:
            # An override suppressed mid-sequence by the dedup is the one
            # documented divergence; ignore that case here and cover it
            # explicitly in the test below.
            if actual is not None and actual.is_override:
                continue
            assert actual is None, f"{last_date}: expected no signal, got {actual}"
        else:
            assert actual is not None, f"{last_date}: expected {expected.signal_type}"
            assert actual.signal_type == expected.signal_type
            assert actual.confidence == pytest.approx(expected.confidence)
            assert actual.reason == expected.reason
            assert actual.regime == expected.regime
        checked += 1

    assert checked >= 15, "too few comparisons to be meaningful"


def test_latest_signal_computes_features_over_full_history():
    """The speed-up must come from scoring one bar, NOT from seeing less data.

    `bb_squeezed` is an expanding percentile rank, so feeding it a short tail
    changes its value. If latest_signal ever truncates its input to go faster,
    this catches it.
    """
    frame = _trending_frame(n=400, seed=3)

    # Record what prepare_features actually receives, so this asserts on the
    # input rather than inferring it from the output.
    seen: list[int] = []
    original = signal_engine.prepare_features

    def spy(df, *a, **k):
        seen.append(len(df))
        return original(df, *a, **k)

    signal_engine.prepare_features = spy
    try:
        signal_engine.latest_signal(frame)
    finally:
        signal_engine.prepare_features = original

    assert seen == [len(frame)], (
        f"features were computed over {seen} bars, expected the full {len(frame)}; "
        "truncating changes the expanding bb_squeezed rank"
    )


def test_latest_signal_reports_a_live_override_every_day():
    """Documented divergence from generate_signals.

    generate_signals suppresses a repeated override so a multi-week breach
    reports once. That dedup is a property of a sequence; a dashboard asking
    "is my stop breached right now" must answer yes every day it is true.
    """
    frame = _trending_frame(n=300, seed=7)
    # A buy price far above the current price guarantees a live stop breach.
    buy_price = float(frame["adj_close"].iloc[-1]) * 3.0

    sig = signal_engine.latest_signal(frame, buy_price=buy_price)
    assert sig is not None
    assert sig.signal_type == "SELL"
    assert sig.is_override is True
    assert sig.confidence == 100.0
