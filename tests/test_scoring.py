"""§4.3 confidence scoring tests.

These encode the corrections that motivated the §4 rewrite. If any of them
regress, the engine is back to the original spec's failure mode: counting one
piece of evidence three times and printing a high-confidence badge for it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.config import thresholds as T
from app.services import scoring
from app.services.scoring import Component


def bar(**overrides) -> pd.Series:
    """A neutral bar; override only the fields a test cares about."""
    base = {
        "adj_close": 100.0, "close": 100.0, "high": 101.0, "low": 99.0,
        "volume": 1_000_000.0,
        "sma_20": 100.0, "sma_50": 100.0, "sma_200": 100.0,
        "ema_12": 100.0, "ema_26": 100.0,
        "rsi_14": 50.0, "macd": 0.0, "macd_signal": 0.0, "macd_hist": 0.0,
        "stoch_k": 50.0, "stoch_d": 50.0,
        "atr_14": 2.0,
        "bb_upper": 104.0, "bb_mid": 100.0, "bb_lower": 96.0,
        "bb_width": 0.08, "bb_pct_b": 0.5,
        "obv": 1000.0, "volume_sma_20": 1_000_000.0, "rel_volume": 1.0,
        "adx_14": 25.0, "di_plus": 25.0, "di_minus": 20.0,
        "regime": T.REGIME_BULL,
        "obv_rising": False, "obv_falling": False,
        "bb_squeezed": False, "price_making_highs": False,
        "trailing_high": 105.0,
    }
    base.update(overrides)
    return pd.Series(base)


# ---------------------------------------------------------------------------
# Regime gating (§4.1)
# ---------------------------------------------------------------------------

def test_chop_suppresses_crossover_rules():
    """§4.1: crossover systems fail specifically in chop."""
    eligible = scoring.eligible_rules(T.REGIME_CHOP, "BUY")
    assert "sma_cross" not in eligible
    assert "macd_cross" not in eligible
    assert "rsi_recovery" in eligible


def test_bull_regime_allows_all_rules():
    assert set(scoring.eligible_rules(T.REGIME_BULL, "BUY")) == set(T.BUY_WEIGHTS)


def test_unknown_regime_permits_nothing():
    """Warm-up bars must not fire rules (§3.1)."""
    assert scoring.eligible_rules(None, "BUY") == {}
    assert scoring.eligible_rules(np.nan, "BUY") == {}


def test_chop_denominator_is_035_not_one():
    """The specific number §4.3 calls out. Normalizing against 1.0 in chop
    would make every chop signal look artificially weak."""
    eligible = scoring.eligible_rules(T.REGIME_CHOP, "BUY")
    assert sum(T.BUY_WEIGHTS[r] for r in eligible) == pytest.approx(0.35)


# ---------------------------------------------------------------------------
# The core scoring corrections (§4.3)
# ---------------------------------------------------------------------------

def test_opposing_evidence_reduces_confidence():
    """Correction 1: the original formula only counted rules that agreed, so
    it could not express 'MACD says buy but OBV shows distribution'."""
    prev = bar(sma_20=99.0, sma_50=100.0)
    # BUY: golden cross. Also a bearish divergence firing against it.
    cur_clean = bar(sma_20=101.0, sma_50=100.0, adj_close=101.0)
    cur_conflicted = bar(
        sma_20=101.0, sma_50=100.0, adj_close=101.0,
        price_making_highs=True, obv_falling=True,
    )

    clean = scoring.score(prev, cur_clean, T.REGIME_BULL, "BUY")
    conflicted = scoring.score(prev, cur_conflicted, T.REGIME_BULL, "BUY")

    assert conflicted.opposing > 0
    assert conflicted.confidence < clean.confidence


def test_net_never_goes_negative():
    result = scoring.ScoreResult("BUY", 0.0, raw=0.1, opposing=1.0, net=0.0,
                                 denominator=1.0)
    assert result.net >= 0


def test_single_dimension_is_penalized():
    """Correction 2: this is what stops correlated indicators from inflating
    the score — the whole point of §4.0."""
    prev = bar(sma_20=99.0, sma_50=100.0)
    # Only trend rules fire: golden cross + price above SMA200.
    cur = bar(sma_20=101.0, sma_50=100.0, adj_close=105.0, sma_200=100.0)
    result = scoring.score(prev, cur, T.REGIME_BULL, "BUY")

    assert result.dimensions == {"trend"}
    expected_unpenalized = 100.0 * result.net / result.denominator
    assert result.confidence < expected_unpenalized


def test_three_dimensions_earn_a_bonus():
    prev = bar(sma_20=99.0, sma_50=100.0, rsi_14=28.0, macd=-1.0, macd_signal=0.0)
    cur = bar(
        sma_20=101.0, sma_50=100.0, adj_close=105.0,   # trend
        rsi_14=35.0,                                    # momentum
        macd=1.0, macd_signal=0.0, macd_hist=0.5,       # momentum
        rel_volume=2.0, obv_rising=True,                # conviction
    )
    result = scoring.score(prev, cur, T.REGIME_BULL, "BUY")
    assert len(result.dimensions) >= T.MULTI_DIMENSION_MIN


def test_confidence_never_exceeds_100():
    """The 1.1x diversity bonus must not push a full-agreement score over 100."""
    prev = bar(sma_20=99.0, sma_50=100.0, rsi_14=28.0, macd=-1.0, macd_signal=0.0,
               stoch_k=10.0, stoch_d=15.0, bb_squeezed=True)
    cur = bar(
        sma_20=101.0, sma_50=100.0, adj_close=110.0, sma_200=100.0,
        rsi_14=35.0, macd=1.0, macd_signal=0.0, macd_hist=0.5,
        stoch_k=18.0, stoch_d=15.0, rel_volume=2.0, obv_rising=True,
        bb_upper=105.0,
    )
    result = scoring.score(prev, cur, T.REGIME_BULL, "BUY")
    assert result.confidence <= 100.0


def test_chop_caps_confidence_at_50():
    """Correction 3: the regime cap applies last."""
    prev = bar(regime=T.REGIME_CHOP, rsi_14=28.0, stoch_k=10.0, stoch_d=15.0,
               bb_squeezed=True)
    cur = bar(regime=T.REGIME_CHOP, rsi_14=35.0, stoch_k=18.0, stoch_d=15.0,
              adj_close=110.0, bb_upper=105.0)
    result = scoring.score(prev, cur, T.REGIME_CHOP, "BUY")
    assert result.confidence <= T.CONFIDENCE_CAP_CHOP


def test_bear_regime_caps_buy_at_60():
    prev = bar(regime=T.REGIME_BEAR, sma_20=99.0, sma_50=100.0, rsi_14=28.0,
               macd=-1.0, macd_signal=0.0)
    cur = bar(
        regime=T.REGIME_BEAR, sma_20=101.0, sma_50=100.0, adj_close=105.0,
        sma_200=100.0, rsi_14=35.0, macd=1.0, macd_signal=0.0, macd_hist=0.5,
        rel_volume=2.0, obv_rising=True,
    )
    result = scoring.score(prev, cur, T.REGIME_BEAR, "BUY")
    assert result.confidence <= T.CONFIDENCE_CAP_BEAR_BUY


def test_bear_regime_does_not_cap_sell():
    """§4.1: SELL rules run at full weight in a bear regime."""
    prev = bar(regime=T.REGIME_BEAR, adj_close=101.0, sma_200=100.0)
    cur = bar(regime=T.REGIME_BEAR, adj_close=99.0, sma_200=100.0)
    result = scoring.score(prev, cur, T.REGIME_BEAR, "SELL")
    assert not result.capped_by_regime


# ---------------------------------------------------------------------------
# NULL handling — §4.3 requires exclusion, not a zero
# ---------------------------------------------------------------------------

def test_null_inputs_leave_the_denominator():
    """A rule that COULDN'T be checked is not a rule that disagreed."""
    prev = bar(sma_200=np.nan, sma_20=99.0, sma_50=100.0)
    cur = bar(sma_200=np.nan, sma_20=101.0, sma_50=100.0)
    result = scoring.score(prev, cur, T.REGIME_BULL, "BUY")

    assert "trend_regime" not in {c.rule for c in result.components}
    assert result.denominator < 1.0


def test_all_null_yields_zero_confidence_not_a_crash():
    empty = bar(**{k: np.nan for k in
                   ("sma_20", "sma_50", "sma_200", "rsi_14", "macd",
                    "macd_signal", "macd_hist", "stoch_k", "stoch_d",
                    "rel_volume", "bb_upper", "adj_close")})
    result = scoring.score(empty, empty, T.REGIME_BULL, "BUY")
    assert result.confidence == 0.0


# ---------------------------------------------------------------------------
# Bands and explainability (§4.3, §3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "confidence,expected",
    [(90.0, "HIGH"), (75.0, "HIGH"), (74.9, "MEDIUM"), (50.0, "MEDIUM"),
     (49.9, "LOW"), (0.0, "LOW")],
)
def test_confidence_bands(confidence, expected):
    result = scoring.ScoreResult("BUY", confidence, 0, 0, 0, 1.0)
    assert result.band == expected


def test_components_capture_fired_and_unfired():
    """§3: signals.components must explain WHY a confidence is what it is."""
    prev = bar(sma_20=99.0, sma_50=100.0)
    cur = bar(sma_20=101.0, sma_50=100.0, adj_close=105.0)
    result = scoring.score(prev, cur, T.REGIME_BULL, "BUY")

    assert any(c.value == 1 for c in result.components)
    assert any(c.value == 0 for c in result.components)
    assert all("dimension" in c.as_dict() for c in result.components)


def test_reason_string_names_the_fired_rules():
    prev = bar(sma_20=99.0, sma_50=100.0)
    cur = bar(sma_20=101.0, sma_50=100.0, adj_close=105.0)
    reason = scoring.build_reason(scoring.score(prev, cur, T.REGIME_BULL, "BUY"))
    assert "SMA20" in reason
