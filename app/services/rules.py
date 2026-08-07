"""The §4.2 trigger rules.

Each rule is a pure function of one bar plus its predecessor, returning True
(fired), False (didn't), or **None (couldn't be evaluated)**.

The three-state return is load-bearing, not fussiness. §4.3 requires rules whose
inputs are NULL to be excluded from the confidence denominator entirely — a rule
that *couldn't* be checked is not the same as a rule that checked and disagreed.
Collapsing None into False would silently deflate confidence during the 250-bar
warm-up (§3.1) instead of correctly reporting "not enough history yet".
"""

from __future__ import annotations

from typing import Callable, Optional

import pandas as pd

from app.config import thresholds as T

# A rule sees (previous_bar, current_bar) and returns fired / not / unknown.
Rule = Callable[[pd.Series, pd.Series], Optional[bool]]


def _missing(*values) -> bool:
    """True if any input is absent — the rule is then unevaluable."""
    return any(v is None or pd.isna(v) for v in values)


def _crossed_above(prev_a, prev_b, cur_a, cur_b) -> Optional[bool]:
    """A crosses above B between the two bars."""
    if _missing(prev_a, prev_b, cur_a, cur_b):
        return None
    return bool(prev_a <= prev_b and cur_a > cur_b)


def _crossed_below(prev_a, prev_b, cur_a, cur_b) -> Optional[bool]:
    if _missing(prev_a, prev_b, cur_a, cur_b):
        return None
    return bool(prev_a >= prev_b and cur_a < cur_b)


# ---------------------------------------------------------------------------
# BUY rules (§4.2)
# ---------------------------------------------------------------------------

def sma_cross(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """SMA20 crosses above SMA50 (golden cross)."""
    return _crossed_above(prev["sma_20"], prev["sma_50"], cur["sma_20"], cur["sma_50"])


def trend_regime(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """Close above SMA200 — a state, not a crossing."""
    if _missing(cur["adj_close"], cur["sma_200"]):
        return None
    return bool(cur["adj_close"] > cur["sma_200"])


def macd_cross(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """MACD crosses above signal AND the histogram is turning positive."""
    crossed = _crossed_above(
        prev["macd"], prev["macd_signal"], cur["macd"], cur["macd_signal"]
    )
    if crossed is None or _missing(cur["macd_hist"]):
        return None
    return bool(crossed and cur["macd_hist"] > 0)


def rsi_recovery(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """RSI crosses back above 30 from oversold — recovery, not mere weakness."""
    if _missing(prev["rsi_14"], cur["rsi_14"]):
        return None
    return bool(prev["rsi_14"] <= T.RSI_OVERSOLD < cur["rsi_14"])


def stoch_cross(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """Stochastic %K crosses above %D while both are still oversold."""
    crossed = _crossed_above(
        prev["stoch_k"], prev["stoch_d"], cur["stoch_k"], cur["stoch_d"]
    )
    if crossed is None:
        return None
    return bool(
        crossed
        and cur["stoch_k"] < T.STOCH_OVERSOLD
        and cur["stoch_d"] < T.STOCH_OVERSOLD
    )


def volume_confirm(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """Relative volume > 1.5x and OBV rising — is anyone actually trading this?

    The OBV slope needs a lookback the two-bar signature can't carry, so the
    engine precomputes `obv_rising` (§4.2's "OBV rising over 10 bars").
    """
    if _missing(cur["rel_volume"]) or "obv_rising" not in cur or _missing(cur["obv_rising"]):
        return None
    return bool(cur["rel_volume"] > T.REL_VOLUME_CONFIRM and cur["obv_rising"])


def bb_squeeze_break(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """Close breaks above the upper band after a volatility squeeze.

    `bb_squeezed` (width in its bottom 20th percentile) is precomputed by the
    engine — a percentile is a property of the series, not of one bar.
    """
    if _missing(cur["adj_close"], cur["bb_upper"]) or "bb_squeezed" not in cur:
        return None
    if _missing(prev["bb_squeezed"]):
        return None
    # Squeeze must precede the break, hence prev.
    return bool(prev["bb_squeezed"] and cur["adj_close"] > cur["bb_upper"])


# ---------------------------------------------------------------------------
# SELL rules (§4.2)
# ---------------------------------------------------------------------------

def sma_cross_down(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """SMA20 crosses below SMA50 (death cross)."""
    return _crossed_below(prev["sma_20"], prev["sma_50"], cur["sma_20"], cur["sma_50"])


def trend_break(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """Close crosses below SMA200 — a crossing, unlike its BUY counterpart."""
    return _crossed_below(
        prev["adj_close"], prev["sma_200"], cur["adj_close"], cur["sma_200"]
    )


def macd_cross_down(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    return _crossed_below(
        prev["macd"], prev["macd_signal"], cur["macd"], cur["macd_signal"]
    )


def rsi_reversal(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """RSI was overbought and is now turning down."""
    if _missing(prev["rsi_14"], cur["rsi_14"]):
        return None
    return bool(prev["rsi_14"] > T.RSI_OVERBOUGHT and cur["rsi_14"] < prev["rsi_14"])


def stoch_reversal(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """Stochastic %K crosses below %D while both are overbought."""
    crossed = _crossed_below(
        prev["stoch_k"], prev["stoch_d"], cur["stoch_k"], cur["stoch_d"]
    )
    if crossed is None:
        return None
    return bool(
        crossed
        and cur["stoch_k"] > T.STOCH_OVERBOUGHT
        and cur["stoch_d"] > T.STOCH_OVERBOUGHT
    )


def distribution(prev: pd.Series, cur: pd.Series) -> Optional[bool]:
    """Bearish divergence: price making highs while OBV falls.

    Both legs are precomputed by the engine over a lookback window.
    """
    if "price_making_highs" not in cur or "obv_falling" not in cur:
        return None
    if _missing(cur["price_making_highs"], cur["obv_falling"]):
        return None
    return bool(cur["price_making_highs"] and cur["obv_falling"])


# ---------------------------------------------------------------------------
# Registries — the single source of truth pairing rules with their weights
# ---------------------------------------------------------------------------

BUY_RULES: dict[str, Rule] = {
    "sma_cross": sma_cross,
    "trend_regime": trend_regime,
    "macd_cross": macd_cross,
    "rsi_recovery": rsi_recovery,
    "stoch_cross": stoch_cross,
    "volume_confirm": volume_confirm,
    "bb_squeeze_break": bb_squeeze_break,
}

SELL_RULES: dict[str, Rule] = {
    "sma_cross_down": sma_cross_down,
    "trend_break": trend_break,
    "macd_cross_down": macd_cross_down,
    "rsi_reversal": rsi_reversal,
    "stoch_reversal": stoch_reversal,
    "distribution": distribution,
}

# Human-readable reason strings (§3: signals.reason)
RULE_DESCRIPTIONS: dict[str, str] = {
    "sma_cross": "SMA20 crossed above SMA50",
    "trend_regime": "Price above SMA200 (uptrend)",
    "macd_cross": "MACD crossed above signal, histogram positive",
    "rsi_recovery": "RSI recovered above 30 from oversold",
    "stoch_cross": "Stochastic %K crossed above %D while oversold",
    "volume_confirm": "Volume above 1.5x average with OBV rising",
    "bb_squeeze_break": "Broke above upper Bollinger band after squeeze",
    "sma_cross_down": "SMA20 crossed below SMA50 (death cross)",
    "trend_break": "Price broke below SMA200",
    "macd_cross_down": "MACD crossed below signal",
    "rsi_reversal": "RSI turned down from overbought",
    "stoch_reversal": "Stochastic %K crossed below %D while overbought",
    "distribution": "Price making highs while OBV falls (distribution)",
}
