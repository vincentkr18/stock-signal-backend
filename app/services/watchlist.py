"""§4.7 watchlist — "can I buy now?"

Outputs one of four verdicts, and when the answer is WAIT it **names the
specific blocker**. §4.7 is explicit about this: "RSI 78, overbought" or
"ADX 14, no trend", not a bare WAIT. A verdict without a reason is unactionable
— the user can't tell whether to check back tomorrow or forget the idea.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from app.config import thresholds as T
from app.services import risk, safety_gate, scoring, signal_engine

VERDICT_BUY_NOW = "BUY NOW"
VERDICT_NEAR_TARGET = "NEAR TARGET"
VERDICT_WAIT = "WAIT"
VERDICT_AVOID = "AVOID"

# §4.7: "within 3% of the user's target_price"
NEAR_TARGET_PCT = 3.0

# §4.7: "composite BUY confidence >= 60"
BUY_NOW_MIN_CONFIDENCE = 60.0

# How far below SMA200 counts as a real downtrend rather than noise around the
# line. Not specified in §4.7 — without it, a ticker drifting sideways across
# its own 200-day average gets AVOID on any bar that closes a hair below it.
MEANINGFULLY_BELOW_SMA200_PCT = 2.0


@dataclass
class WatchlistStatus:
    id: int
    symbol: str
    target_price: Optional[float] = None
    notes: Optional[str] = None

    current_price: Optional[float] = None
    verdict: str = VERDICT_WAIT
    blocker: Optional[str] = None
    distance_to_target_pct: Optional[float] = None

    buy_confidence: Optional[float] = None
    regime: Optional[str] = None
    rsi_14: Optional[float] = None
    stoch_k: Optional[float] = None
    bb_pct_b: Optional[float] = None
    adx_14: Optional[float] = None
    atr_14: Optional[float] = None

    # §4.4 framing, so the card can show what a buy would actually risk
    suggested_stop: Optional[float] = None
    suggested_target: Optional[float] = None

    price_vs_sma20: Optional[float] = None
    price_vs_sma50: Optional[float] = None
    price_vs_sma200: Optional[float] = None

    # §4.5 gate + §4.4 event risk
    passed_safety_gate: Optional[bool] = None
    failed_gate_reason: Optional[str] = None
    earnings_blackout: bool = False
    earnings_reason: Optional[str] = None

    warnings: list[str] = field(default_factory=list)


def _pct_above(price: float, level) -> Optional[float]:
    if level is None or pd.isna(level) or level == 0:
        return None
    return round(100.0 * (price - level) / level, 2)


def _identify_blocker(bar: pd.Series, confidence: Optional[float]) -> str:
    """Name the single most relevant thing standing in the way (§4.7).

    Ordered by how decisive each condition is: no trend beats overbought,
    because in chop the entry signal itself is unreliable.
    """
    adx = bar.get("adx_14")
    rsi = bar.get("rsi_14")
    stoch_k = bar.get("stoch_k")
    pct_b = bar.get("bb_pct_b")
    close = bar.get("adj_close")
    sma_200 = bar.get("sma_200")
    regime = bar.get("regime")

    if adx is not None and not pd.isna(adx) and adx < T.ADX_TREND_THRESHOLD:
        return f"ADX {adx:.0f}, no trend (chop)"

    if rsi is not None and not pd.isna(rsi) and rsi > T.RSI_OVERBOUGHT:
        return f"RSI {rsi:.0f}, overbought"

    if stoch_k is not None and not pd.isna(stoch_k) and stoch_k > T.STOCH_OVERBOUGHT:
        return f"Stochastic {stoch_k:.0f}, overbought"

    if pct_b is not None and not pd.isna(pct_b) and pct_b > 1.0:
        return "Price above upper Bollinger band, overextended"

    if (
        close is not None and sma_200 is not None
        and not pd.isna(close) and not pd.isna(sma_200) and sma_200 > 0
        and close < sma_200
    ):
        gap = 100.0 * (sma_200 - close) / sma_200
        return f"Price {gap:.1f}% below SMA200, downtrend"

    if regime is not None and not pd.isna(regime) and regime == T.REGIME_BEAR:
        return "Bear regime, counter-trend entry"

    if confidence is not None:
        return f"BUY confidence {confidence:.0f}, below the {BUY_NOW_MIN_CONFIDENCE:.0f} needed"

    return "No entry trigger yet"


def evaluate_watchlist_entry(
    row: sqlite3.Row,
    price_frame: pd.DataFrame,
    symbol: str,
    metrics: Optional[dict] = None,
    sector: Optional[str] = None,
) -> WatchlistStatus:
    """Produce the §4.7 verdict for one watchlist row.

    `metrics` drives the §4.5 half of AVOID. Passing None means the gate cannot
    be evaluated, which is reported as a warning rather than treated as a pass —
    a technically-perfect entry on an unvetted balance sheet is exactly what
    §4.5 exists to stop.
    """
    status = WatchlistStatus(
        id=row["id"],
        symbol=symbol,
        target_price=float(row["target_price"]) if row["target_price"] is not None else None,
        notes=row["notes"],
    )

    if price_frame.empty or len(price_frame) < 2:
        status.verdict = VERDICT_WAIT
        status.blocker = "No price history; refresh this ticker"
        status.warnings.append("No stored prices")
        return status

    prev, last = price_frame.iloc[-2], price_frame.iloc[-1]
    price = last.get("adj_close")
    if price is None or pd.isna(price):
        status.verdict = VERDICT_WAIT
        status.blocker = "Latest bar has no close"
        return status

    price = float(price)
    status.current_price = price
    status.regime = None if pd.isna(last.get("regime")) else last.get("regime")

    for field_name in ("rsi_14", "stoch_k", "bb_pct_b", "adx_14", "atr_14"):
        value = last.get(field_name)
        setattr(status, field_name, None if pd.isna(value) else float(value))

    status.price_vs_sma20 = _pct_above(price, last.get("sma_20"))
    status.price_vs_sma50 = _pct_above(price, last.get("sma_50"))
    status.price_vs_sma200 = _pct_above(price, last.get("sma_200"))

    if status.target_price:
        status.distance_to_target_pct = round(
            100.0 * (price - status.target_price) / status.target_price, 2
        )

    framing = risk.frame_risk(price, status.atr_14)
    status.suggested_stop = framing.stop
    status.suggested_target = framing.target

    buy_score = scoring.score(prev, last, status.regime, "BUY")
    status.buy_confidence = buy_score.confidence

    # §4.5 gate — the other half of AVOID (§4.7).
    gate = safety_gate.evaluate(metrics, sector=sector, price=price)
    status.passed_safety_gate = gate.passed
    status.failed_gate_reason = gate.all_failure_reasons or None
    if metrics is None:
        status.warnings.append(
            "No fundamental data: §4.5 safety gate not evaluated"
        )

    # §4.4 earnings blackout: a gap invalidates every technical stop.
    blackout, blackout_reason = safety_gate.in_earnings_blackout(metrics)
    status.earnings_blackout = blackout
    status.earnings_reason = blackout_reason

    status.verdict, status.blocker = _decide(
        status, last, buy_score.confidence, gate, blackout_reason
    )
    return status


def _decide(
    status: WatchlistStatus,
    bar: pd.Series,
    confidence: float,
    gate: Optional["safety_gate.GateResult"] = None,
    blackout_reason: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Apply the §4.7 verdict ladder, most disqualifying condition first."""
    price = status.current_price
    close = bar.get("adj_close")
    sma_200 = bar.get("sma_200")

    # AVOID on a failed §4.5 gate, ahead of any technical read: eligibility is
    # decided by fundamentals, ranking by technicals. Only assert this when the
    # gate was actually evaluable — an absent metrics row is a data gap, not a
    # verdict about the company.
    if gate is not None and not gate.passed and not gate.has_unknowns:
        return VERDICT_AVOID, f"Fails safety gate: {gate.all_failure_reasons}"

    # AVOID: bear regime with price below SMA200 (§4.7). The §4.5 fundamental
    # gate also belongs here, but `metrics` is not populated yet — flagged
    # rather than silently skipped.
    #
    # The magnitude check matters: a close 0.2% under a flat SMA200 is noise
    # around the line, not a downtrend, and calling it AVOID would blacklist
    # every ticker that drifts sideways across its own moving average.
    below_200_pct = None
    if (
        sma_200 is not None and not pd.isna(sma_200) and sma_200 > 0
        and close is not None and not pd.isna(close)
    ):
        below_200_pct = 100.0 * (sma_200 - close) / sma_200

    if (
        status.regime == T.REGIME_BEAR
        and below_200_pct is not None
        and below_200_pct >= MEANINGFULLY_BELOW_SMA200_PCT
    ):
        return VERDICT_AVOID, (
            f"Bear regime, price {below_200_pct:.1f}% below SMA200"
        )

    # BUY NOW: bull regime, confidence >= 60, price within 1xATR of entry.
    if status.regime == T.REGIME_BULL and confidence >= BUY_NOW_MIN_CONFIDENCE:
        # §4.4: an earnings gap opens through any technical stop, so a 2xATR
        # stop offers no protection. Downgrade rather than fire the BUY.
        if blackout_reason:
            return VERDICT_WAIT, blackout_reason
        if _within_one_atr_of_entry(status, bar):
            return VERDICT_BUY_NOW, None
        return VERDICT_WAIT, "Extended more than 1xATR above entry; wait for a pullback"

    # NEAR TARGET: within 3% of the user's target price.
    if (
        status.target_price is not None
        and status.distance_to_target_pct is not None
        and abs(status.distance_to_target_pct) <= NEAR_TARGET_PCT
    ):
        return VERDICT_NEAR_TARGET, None

    return VERDICT_WAIT, _identify_blocker(bar, confidence)


def _within_one_atr_of_entry(status: WatchlistStatus, bar: pd.Series) -> bool:
    """§4.7: "price within 1xATR of a valid entry".

    Entry reference is SMA20 — the nearest dynamic support in an uptrend.
    Buying far above it means chasing, and the ATR-based stop would sit
    correspondingly far below.
    """
    atr = status.atr_14
    sma_20 = bar.get("sma_20")
    price = status.current_price

    if atr is None or atr <= 0 or sma_20 is None or pd.isna(sma_20) or price is None:
        # Can't verify extension; don't block on a missing input.
        return True
    return bool(price - float(sma_20) <= atr)


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------

def list_watchlist(conn: sqlite3.Connection) -> list[WatchlistStatus]:
    from app.services import fundamentals

    rows = conn.execute(
        """SELECT w.*, t.symbol, t.sector
             FROM watchlist w
             JOIN tickers t ON t.id = w.ticker_id
            ORDER BY w.added_at DESC"""
    ).fetchall()

    frames: dict[int, pd.DataFrame] = {}
    out = []
    for row in rows:
        ticker_id = row["ticker_id"]
        if ticker_id not in frames:
            frames[ticker_id] = signal_engine.load_price_frame(conn, ticker_id)
        out.append(
            evaluate_watchlist_entry(
                row,
                frames[ticker_id],
                row["symbol"],
                metrics=fundamentals.get_metrics(conn, ticker_id),
                sector=row["sector"],
            )
        )
    return out
