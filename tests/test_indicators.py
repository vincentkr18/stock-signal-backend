"""Indicator correctness tests.

§10.1: "Write a small test comparing a few known values against a hand-checked
spreadsheet row — indicator bugs are silent and produce plausible-looking wrong
charts."

The RSI case below uses Wilder's own worked example from *New Concepts in
Technical Trading Systems*, which is the standard reference series. If
wilder_smooth() were replaced with a conventional 2/(n+1) EMA, this test fails
— which is exactly the silent bug §10.1 warns about.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.config import thresholds as T
from app.services import indicators as ind


# Wilder's published RSI example series (closes).
WILDER_CLOSES = [
    44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08,
    45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64,
]


def test_rsi_matches_wilder_reference():
    """RSI(14) on Wilder's published series: 70.46, 66.25, 66.48, ...

    Hand-check of the first value: over bars 1-14 the average gain is
    3.34/14 = 0.23857 and the average loss is 1.40/14 = 0.10000, so
    RS = 2.3857 and RSI = 100 - 100/(1+RS) = 70.46.

    This is the test that catches an incorrectly seeded Wilder average — an
    ewm() seeded from the first observation returns ~50.7 here.
    """
    result = ind.rsi(pd.Series(WILDER_CLOSES), period=14)
    expected = [70.4641, 66.2496, 66.4809, 69.3469, 66.2947, 57.9150]
    assert result.iloc[14:].tolist() == pytest.approx(expected, abs=0.01)


def test_rsi_warmup_is_null_not_zero():
    """Warm-up bars must be NaN, never a default — §4.3 requires NULL inputs to
    be excluded from scoring, and a 0.0 would read as 'extremely oversold'."""
    result = ind.rsi(pd.Series(WILDER_CLOSES), period=14)
    assert result.iloc[:14].isna().all()


def test_rsi_all_gains_is_100():
    rising = pd.Series(np.arange(1, 40, dtype=float))
    assert ind.rsi(rising).iloc[-1] == pytest.approx(100.0)


def test_wilder_smoothing_differs_from_standard_ema():
    """Guards the specific bug §10.1 flags: Wilder's alpha is 1/n, not 2/(n+1)."""
    s = pd.Series(np.arange(1, 60, dtype=float))
    assert not np.isclose(
        ind.wilder_smooth(s, 14).iloc[-1], ind.ema(s, 14).iloc[-1], atol=0.5
    )


def test_sma_is_simple_mean():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = ind.sma(s, 3)
    assert result.iloc[2] == pytest.approx(2.0)
    assert result.iloc[4] == pytest.approx(4.0)
    assert result.iloc[:2].isna().all()


def test_macd_relationships_hold():
    close = pd.Series(np.linspace(100, 160, 120) + np.sin(np.arange(120)) * 3)
    out = ind.macd(close)
    tail = out.dropna()
    assert np.allclose(tail["macd"], tail["ema_12"] - tail["ema_26"])
    assert np.allclose(tail["macd_hist"], tail["macd"] - tail["macd_signal"])


def test_true_range_accounts_for_gaps():
    """TR must exceed the intraday range when the bar gaps."""
    high = pd.Series([10.0, 20.0])
    low = pd.Series([9.0, 19.0])
    close = pd.Series([9.5, 19.5])
    tr = ind.true_range(high, low, close)
    assert tr.iloc[1] == pytest.approx(20.0 - 9.5)  # gap up from prior close


def test_atr_is_positive_and_warms_up():
    n = 60
    rng = np.random.default_rng(7)
    close = pd.Series(100 + rng.normal(0, 2, n).cumsum())
    high, low = close + 1.5, close - 1.5
    result = ind.atr(high, low, close)
    assert result.iloc[:13].isna().all()
    assert (result.dropna() > 0).all()


def test_bollinger_bands_ordered_and_pct_b_bounded():
    rng = np.random.default_rng(3)
    close = pd.Series(100 + rng.normal(0, 2, 100).cumsum())
    bb = ind.bollinger(close).dropna()
    assert (bb["bb_upper"] > bb["bb_mid"]).all()
    assert (bb["bb_mid"] > bb["bb_lower"]).all()
    # %B is 0 at the lower band and 1 at the upper by construction.
    recomputed = (close.loc[bb.index] - bb["bb_lower"]) / (bb["bb_upper"] - bb["bb_lower"])
    assert np.allclose(bb["bb_pct_b"], recomputed)


def test_bollinger_width_is_normalized():
    """Width must be scale-free so the §4.2 squeeze percentile is meaningful
    across tickers trading at different price levels."""
    rng = np.random.default_rng(11)
    base = pd.Series(100 + rng.normal(0, 2, 100).cumsum())
    cheap = ind.bollinger(base)["bb_width"].dropna()
    expensive = ind.bollinger(base * 10)["bb_width"].dropna()
    assert np.allclose(cheap.values, expensive.values)


def test_obv_signs_volume_by_direction():
    close = pd.Series([10.0, 11.0, 10.5, 12.0])
    volume = pd.Series([100.0, 200.0, 150.0, 300.0])
    result = ind.obv(close, volume)
    assert result.tolist() == [0.0, 200.0, 50.0, 350.0]


def test_adx_stays_in_range_and_detects_trend():
    n = 120
    # A clean monotonic uptrend must register as trending, not chop.
    close = pd.Series(np.linspace(50, 150, n))
    result = ind.adx(close + 1, close - 1, close).dropna()
    assert (result["adx_14"].between(0, 100)).all()
    assert result["adx_14"].iloc[-1] > T.ADX_TREND_THRESHOLD
    assert result["di_plus"].iloc[-1] > result["di_minus"].iloc[-1]


def test_adx_flags_chop_as_low():
    """An oscillating series must fall below the chop threshold — this is the
    filter §4.1 relies on to suppress whipsaw crossovers."""
    n = 200
    close = pd.Series(100 + np.sin(np.arange(n) * 0.6) * 3)
    result = ind.adx(close + 0.5, close - 0.5, close).dropna()
    assert result["adx_14"].iloc[-1] < T.ADX_TREND_THRESHOLD


def test_classify_regime_returns_none_during_warmup():
    close = pd.Series([100.0, 101.0, 102.0])
    sma200 = pd.Series([np.nan, np.nan, 99.0])
    adx14 = pd.Series([np.nan, 25.0, 25.0])
    regime = ind.classify_regime(close, sma200, adx14)
    assert regime.iloc[0] is np.nan or pd.isna(regime.iloc[0])
    assert pd.isna(regime.iloc[1])
    assert regime.iloc[2] == T.REGIME_BULL


def test_classify_regime_bull_bear_chop():
    close = pd.Series([110.0, 90.0, 110.0])
    sma200 = pd.Series([100.0, 100.0, 100.0])
    adx14 = pd.Series([25.0, 25.0, 10.0])
    regime = ind.classify_regime(close, sma200, adx14)
    assert regime.tolist() == [T.REGIME_BULL, T.REGIME_BEAR, T.REGIME_CHOP]


# ---------------------------------------------------------------------------
# The split-adjustment guarantee — the defect §3 calls out explicitly
# ---------------------------------------------------------------------------

def _synthetic_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + rng.normal(0, 1.5, n).cumsum()
    idx = pd.date_range("2022-01-03", periods=n, freq="B")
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


def test_compute_all_populates_every_schema_column():
    out = ind.compute_all(_synthetic_ohlcv())
    for col in ind.INDICATOR_COLUMNS:
        assert col in out.columns, f"missing indicator column: {col}"
    # After the 250-bar warm-up (§3.1) the slow indicators must be live.
    assert out["sma_200"].iloc[-1] == out["sma_200"].iloc[-1]  # not NaN
    assert out["adx_14"].iloc[-1] == out["adx_14"].iloc[-1]


def test_split_does_not_fabricate_a_crash():
    """The headline data-integrity requirement in §3.

    A 2:1 split halves raw close but leaves adj_close continuous. Indicators
    must follow adj_close, so no signal-sized discontinuity appears.
    """
    df = _synthetic_ohlcv()
    split_at = 200

    # Raw prices before the split are double; adj_close is the continuous series.
    df.loc[df.index[:split_at], ["open", "high", "low", "close"]] *= 2.0

    out = ind.compute_all(df)
    sma20 = out["sma_20"].dropna()
    pct_change = sma20.pct_change().abs()

    # No single-bar jump anywhere near the ~50% a mishandled split produces.
    assert pct_change.max() < 0.10, (
        f"split leaked into indicators: max SMA20 jump {pct_change.max():.1%}"
    )


def test_compute_all_is_deterministic():
    df = _synthetic_ohlcv()
    a = ind.compute_all(df)
    b = ind.compute_all(df)
    pd.testing.assert_frame_equal(a, b)


def test_compute_all_handles_empty_frame():
    empty = _synthetic_ohlcv().iloc[:0]
    assert ind.compute_all(empty).empty
