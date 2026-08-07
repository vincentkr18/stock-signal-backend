"""Config invariants.

The §4.3 confidence formula normalizes against the maximum reachable weight,
which is only meaningful if each side's weights sum to 1.0. That is an
invariant of the scoring math, not a style preference — so it is asserted here
rather than trusted to survive future tuning.
"""

from __future__ import annotations

import pytest

from app.config import thresholds as T


def test_buy_weights_sum_to_one():
    assert sum(T.BUY_WEIGHTS.values()) == pytest.approx(1.0)


def test_sell_weights_sum_to_one():
    assert sum(T.SELL_WEIGHTS.values()) == pytest.approx(1.0)


def test_recommendation_weights_sum_to_one():
    assert sum(T.RECOMMENDATION_WEIGHTS.values()) == pytest.approx(1.0)


def test_every_rule_has_a_declared_dimension():
    """The §4.3 diversity multiplier is undefined for a rule with no dimension."""
    for rule in {**T.BUY_WEIGHTS, **T.SELL_WEIGHTS}:
        assert rule in T.RULE_DIMENSIONS, f"{rule} has no dimension"


def test_chop_eligible_rules_are_real_rules():
    all_rules = set(T.BUY_WEIGHTS) | set(T.SELL_WEIGHTS)
    assert T.CHOP_ELIGIBLE_RULES <= all_rules


def test_chop_excludes_crossover_rules():
    """§4.1: crossover systems fail specifically in chop, so they must not be
    eligible there."""
    for rule in ("sma_cross", "macd_cross", "sma_cross_down", "macd_cross_down"):
        assert rule not in T.CHOP_ELIGIBLE_RULES


def test_warmup_covers_slowest_indicator():
    """§3.1: SMA200 needs 200 bars, ADX(14) roughly 2x its period on top."""
    assert T.WARMUP_BARS >= max(T.SMA_PERIODS) + 2 * T.ADX_PERIOD


def test_risk_reward_is_achievable_from_atr_multiples():
    """§4.4 asks for R/R >= 1.5 using a 2x ATR stop and 3x ATR target."""
    assert T.TARGET_ATR_MULTIPLE / T.STOP_ATR_MULTIPLE >= T.MIN_RISK_REWARD


def test_all_ranges_map_to_positive_windows():
    for name in T.VALID_RANGES:
        assert T.RANGE_TO_DAYS[name] > 0


def test_threshold_set_snapshot_is_isolated():
    """§13 sweeps must not leak state between runs."""
    a = T.ThresholdSet()
    b = T.ThresholdSet()
    a.buy_weights["sma_cross"] = 0.99
    assert b.buy_weights["sma_cross"] == T.BUY_WEIGHTS["sma_cross"]
    assert T.BUY_WEIGHTS["sma_cross"] != 0.99
