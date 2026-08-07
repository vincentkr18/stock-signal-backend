"""Risk metrics — the §4.4 framing that converts a signal into an amount you
can actually lose.

Kept separate from indicators.py because these are point-in-time summaries of a
series rather than per-bar indicator columns, and because the holdings tracker
(§4.6) and the watchlist (§4.7) both need them without recomputing indicators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from app.config import thresholds as T


@dataclass
class RiskFraming:
    """§4.4: stop, target, R/R and position size for a prospective entry."""

    price: float
    atr: Optional[float]
    stop: Optional[float]
    target: Optional[float]
    risk_reward: Optional[float]
    atr_pct: Optional[float]
    position_size_shares: Optional[float] = None


def frame_risk(
    price: float,
    atr: Optional[float],
    portfolio_value: Optional[float] = None,
    account_risk_pct: float = T.ACCOUNT_RISK_PCT,
) -> RiskFraming:
    """Compute the §4.4 risk block for a BUY at `price`.

    Returns a framing with None fields rather than guessed ones when ATR is
    unavailable (warm-up bars) — a fabricated stop is worse than a missing one,
    because it looks actionable.
    """
    if atr is None or pd.isna(atr) or atr <= 0 or price is None or price <= 0:
        return RiskFraming(price=price, atr=None, stop=None, target=None,
                           risk_reward=None, atr_pct=None)

    stop = price - T.STOP_ATR_MULTIPLE * atr
    target = price + T.TARGET_ATR_MULTIPLE * atr

    position = None
    if portfolio_value and portfolio_value > 0:
        risk_per_share = T.STOP_ATR_MULTIPLE * atr
        position = (account_risk_pct * portfolio_value) / risk_per_share

    return RiskFraming(
        price=price,
        atr=atr,
        stop=stop,
        target=target,
        # 3*ATR up over 2*ATR down = 1.5 by construction (§4.4).
        risk_reward=T.TARGET_ATR_MULTIPLE / T.STOP_ATR_MULTIPLE,
        atr_pct=100.0 * atr / price,
        position_size_shares=position,
    )


def max_drawdown(close: pd.Series) -> Optional[float]:
    """Largest peak-to-trough decline, as a negative fraction.

    This is 'what you'd actually have had to sit through' (§13) — the number
    that decides whether a strategy is holdable, not just profitable.
    """
    s = close.dropna()
    if len(s) < 2:
        return None
    running_peak = s.cummax()
    return float((s / running_peak - 1.0).min())


def volatility_percentile(atr_pct: pd.Series, lookback: int = 252) -> Optional[float]:
    """Where current ATR% sits within its own trailing distribution (0-100).

    Self-relative by design: a 3% ATR is calm for one ticker and extreme for
    another, so an absolute threshold would be meaningless across the universe.
    """
    s = atr_pct.dropna()
    if len(s) < 2:
        return None
    window = s.tail(lookback)
    current = window.iloc[-1]
    return float(100.0 * (window <= current).sum() / len(window))


def annualized_volatility(close: pd.Series, lookback: int = 252) -> Optional[float]:
    """Stdev of daily log returns, annualized. Used for the §4.8 vol-adjusted return."""
    s = close.dropna()
    if len(s) < 20:
        return None
    returns = np.log(s / s.shift(1)).dropna().tail(lookback)
    if len(returns) < 2:
        return None
    return float(returns.std(ddof=1) * np.sqrt(252))


def trailing_stop(
    closes_since_buy: pd.Series, atr: Optional[float]
) -> Optional[float]:
    """§4.6 trailing stop: highest close since buy, less 2*ATR.

    Ratchets up only — the caller persists the prior value and takes the max,
    since a stop that can fall isn't a stop.
    """
    s = closes_since_buy.dropna()
    if s.empty or atr is None or pd.isna(atr) or atr <= 0:
        return None
    return float(s.max() - T.STOP_ATR_MULTIPLE * atr)


def relative_strength(
    close: pd.Series, benchmark_close: pd.Series, periods: int = 63
) -> Optional[float]:
    """Return over the window minus the benchmark's, i.e. excess return (§4.8).

    Indexes are aligned before comparison so a ticker with a different trading
    history doesn't silently compare mismatched dates.
    """
    aligned = pd.concat([close, benchmark_close], axis=1, join="inner").dropna()
    if len(aligned) < periods + 1:
        return None
    window = aligned.tail(periods + 1)
    asset_ret = window.iloc[-1, 0] / window.iloc[0, 0] - 1.0
    bench_ret = window.iloc[-1, 1] / window.iloc[0, 1] - 1.0
    return float(asset_ret - bench_ret)


def period_return(close: pd.Series, periods: int) -> Optional[float]:
    """Simple return over the trailing N bars."""
    s = close.dropna()
    if len(s) < periods + 1:
        return None
    return float(s.iloc[-1] / s.iloc[-periods - 1] - 1.0)
