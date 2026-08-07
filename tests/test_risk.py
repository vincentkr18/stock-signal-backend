"""§4.4 risk framing tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.config import thresholds as T
from app.services import risk


def test_stop_and_target_use_atr_multiples():
    f = risk.frame_risk(price=100.0, atr=2.0)
    assert f.stop == pytest.approx(96.0)    # 100 - 2*2
    assert f.target == pytest.approx(106.0)  # 100 + 3*2


def test_risk_reward_is_15_by_construction():
    f = risk.frame_risk(price=100.0, atr=2.0)
    assert (f.target - f.price) / (f.price - f.stop) == pytest.approx(1.5)
    assert f.risk_reward == pytest.approx(T.MIN_RISK_REWARD)


def test_missing_atr_yields_no_framing_rather_than_a_guess():
    """A fabricated stop is worse than a missing one — it looks actionable."""
    f = risk.frame_risk(price=100.0, atr=None)
    assert f.stop is None and f.target is None and f.risk_reward is None


def test_zero_atr_is_rejected():
    assert risk.frame_risk(price=100.0, atr=0.0).stop is None


def test_position_size_risks_the_configured_fraction():
    """§4.4's most useful safety number: it converts a signal into an amount
    you can actually lose."""
    f = risk.frame_risk(price=100.0, atr=2.0, portfolio_value=100_000.0,
                        account_risk_pct=0.01)
    # Risking 1% of 100k = $1000, over a $4 stop distance = 250 shares.
    assert f.position_size_shares == pytest.approx(250.0)
    loss_if_stopped = f.position_size_shares * (f.price - f.stop)
    assert loss_if_stopped == pytest.approx(1000.0)


def test_position_size_omitted_without_portfolio_value():
    assert risk.frame_risk(100.0, 2.0).position_size_shares is None


def test_atr_pct_is_relative_to_price():
    assert risk.frame_risk(price=100.0, atr=2.5).atr_pct == pytest.approx(2.5)


def test_max_drawdown_finds_worst_peak_to_trough():
    s = pd.Series([100.0, 120.0, 60.0, 80.0])
    assert risk.max_drawdown(s) == pytest.approx(-0.5)  # 120 -> 60


def test_max_drawdown_of_monotonic_rise_is_zero():
    assert risk.max_drawdown(pd.Series([1.0, 2.0, 3.0])) == pytest.approx(0.0)


def test_max_drawdown_needs_data():
    assert risk.max_drawdown(pd.Series([], dtype=float)) is None


def test_volatility_percentile_is_bounded_and_relative():
    s = pd.Series(np.linspace(1, 100, 100))
    # Current value is the series maximum -> 100th percentile.
    assert risk.volatility_percentile(s) == pytest.approx(100.0)


def test_annualized_volatility_scales_daily_stdev():
    rng = np.random.default_rng(0)
    s = pd.Series(100 * np.exp(rng.normal(0, 0.01, 300).cumsum()))
    vol = risk.annualized_volatility(s)
    assert vol is not None and 0.05 < vol < 0.5


def test_trailing_stop_uses_highest_close_since_buy():
    s = pd.Series([100.0, 110.0, 105.0])
    assert risk.trailing_stop(s, atr=2.0) == pytest.approx(106.0)  # 110 - 4


def test_relative_strength_is_excess_return():
    asset = pd.Series(np.linspace(100, 120, 100))       # +20%
    bench = pd.Series(np.linspace(100, 110, 100))       # +10%
    rs = risk.relative_strength(asset, bench, periods=63)
    assert rs is not None and rs > 0


def test_relative_strength_negative_when_lagging():
    asset = pd.Series(np.linspace(100, 105, 100))
    bench = pd.Series(np.linspace(100, 130, 100))
    assert risk.relative_strength(asset, bench, periods=63) < 0


def test_period_return_needs_enough_history():
    assert risk.period_return(pd.Series([100.0, 101.0]), periods=63) is None
