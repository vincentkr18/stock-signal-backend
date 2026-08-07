"""§4.6 holdings tracker — "I bought at X, tell me when to sell".

The design point §4.6 insists on: **drive the action off a trailing ATR stop,
not raw P/L**, so winners are allowed to run. A rule like "sell at +20%" caps
your upside at exactly the moment a position is working; a trailing stop exits
only when the move actually reverses.

The trailing stop ratchets. `max(highest_close_since_buy) - 2*ATR`, recomputed
daily and **never moved down** — a stop that can fall isn't a stop, it's a
rationalization that follows the price into a loss.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from app.config import thresholds as T
from app.services import risk, signal_engine


@dataclass
class HoldingStatus:
    """Everything the Dashboard's holdings card needs (§6)."""

    id: int
    symbol: str
    buy_date: str
    buy_price: float
    shares: float
    is_closed: bool = False

    current_price: Optional[float] = None
    market_value: Optional[float] = None
    cost_basis: Optional[float] = None
    unrealized_pl: Optional[float] = None
    unrealized_pl_pct: Optional[float] = None

    # §4.6 risk state
    trailing_stop: Optional[float] = None
    distance_to_stop_pct: Optional[float] = None
    stop_breached: bool = False
    highest_close_since_buy: Optional[float] = None
    atr_14: Optional[float] = None

    # Dead-money flag: no +1xATR progress in 30 trading days. Surface, never
    # auto-sell (§4.6).
    time_stop: bool = False
    days_held: Optional[int] = None

    # Current technical read, paired with P/L for context
    signal: str = "HOLD"
    signal_confidence: Optional[float] = None
    signal_reason: Optional[str] = None
    regime: Optional[str] = None

    # The §4.6 framing sentence: a SELL at +12% and a SELL at -3% are different
    # events and must not read identically.
    context: str = ""
    warnings: list[str] = field(default_factory=list)


def compute_trailing_stop(
    closes_since_buy: pd.Series, atr: Optional[float]
) -> tuple[Optional[float], Optional[float]]:
    """Return (trailing_stop, highest_close). Ratcheting is inherent.

    Because the stop is derived from the running maximum of closes, it can only
    rise as long as ATR is stable — the max never decreases. ATR itself can
    fall, which would nudge the stop up, never down relative to the peak.
    """
    s = closes_since_buy.dropna()
    if s.empty:
        return None, None
    highest = float(s.max())
    if atr is None or pd.isna(atr) or atr <= 0:
        return None, highest
    return highest - T.STOP_ATR_MULTIPLE * atr, highest


def check_time_stop(
    closes_since_buy: pd.Series, buy_price: float, atr: Optional[float]
) -> bool:
    """§4.6 dead-money flag: no +1xATR progress after 30 trading days."""
    if atr is None or pd.isna(atr) or atr <= 0:
        return False
    if len(closes_since_buy) < T.TIME_STOP_BARS:
        return False
    target = buy_price + atr
    return bool(closes_since_buy.max() < target)


def _build_context(
    pl_pct: Optional[float], signal: str, trailing_stop: Optional[float],
    stop_breached: bool,
) -> str:
    """The §4.6 sentence pairing P/L with the signal.

    "SELL fired, you're up 12.4%, trailing stop at $X" reads very differently
    from "SELL fired but you're down 3% - this is a loss-cut not a
    profit-take." Same signal, different decision.
    """
    if pl_pct is None:
        return "No price data yet."

    direction = "up" if pl_pct >= 0 else "down"
    magnitude = f"{abs(pl_pct):.1f}%"

    if stop_breached:
        kind = "profit-take" if pl_pct > 0 else "loss-cut"
        return (
            f"Trailing stop breached, you're {direction} {magnitude} - "
            f"this is a {kind}."
        )
    if signal == "SELL":
        stop_text = f", trailing stop at {trailing_stop:.2f}" if trailing_stop else ""
        kind = "profit-take" if pl_pct > 0 else "loss-cut"
        return f"SELL fired, you're {direction} {magnitude}{stop_text} - a {kind}."
    if signal == "BUY":
        return f"Still constructive; you're {direction} {magnitude}."
    return f"Holding, you're {direction} {magnitude}."


def evaluate_holding(
    row: sqlite3.Row,
    price_frame: pd.DataFrame,
    symbol: str,
    features: Optional[pd.DataFrame] = None,
) -> HoldingStatus:
    """Compute live status for one holding from its ticker's price history.

    `features` is an optional precomputed prepare_features() frame, so callers
    evaluating several holdings on one ticker pay for it once.
    """
    status = HoldingStatus(
        id=row["id"],
        symbol=symbol,
        buy_date=str(row["buy_date"]),
        buy_price=float(row["buy_price"]),
        shares=float(row["shares"]),
        is_closed=bool(row["is_closed"]),
    )
    status.cost_basis = status.buy_price * status.shares

    # A closed position is a historical record, not a live risk.
    if status.is_closed:
        if row["sell_price"] is not None:
            sell = float(row["sell_price"])
            status.current_price = sell
            status.market_value = sell * status.shares
            status.unrealized_pl = (sell - status.buy_price) * status.shares
            status.unrealized_pl_pct = 100.0 * (sell - status.buy_price) / status.buy_price
            status.context = f"Closed at {sell:.2f} ({status.unrealized_pl_pct:+.1f}%)."
        return status

    if price_frame.empty:
        status.warnings.append("No price history for this ticker; refresh it")
        return status

    since = price_frame[price_frame.index >= pd.Timestamp(status.buy_date)]
    if since.empty:
        # Buy date is in the future or beyond stored history.
        status.warnings.append(
            "No bars on or after the buy date; check the date or refresh prices"
        )
        return status

    last = since.iloc[-1]
    price = last.get("adj_close")
    if price is None or pd.isna(price):
        status.warnings.append("Latest bar has no close")
        return status

    price = float(price)
    status.current_price = price
    status.market_value = price * status.shares
    status.unrealized_pl = (price - status.buy_price) * status.shares
    status.unrealized_pl_pct = 100.0 * (price - status.buy_price) / status.buy_price
    status.days_held = (pd.Timestamp(since.index[-1]) - pd.Timestamp(status.buy_date)).days

    atr = last.get("atr_14")
    atr = None if pd.isna(atr) else float(atr)
    status.atr_14 = atr

    stop, highest = compute_trailing_stop(since["adj_close"], atr)
    status.trailing_stop = stop
    status.highest_close_since_buy = highest

    if stop is not None:
        status.stop_breached = bool(price < stop)
        status.distance_to_stop_pct = 100.0 * (price - stop) / price
    else:
        status.warnings.append("ATR unavailable; no trailing stop computed")

    status.time_stop = check_time_stop(since["adj_close"], status.buy_price, atr)
    if status.time_stop:
        status.warnings.append(
            f"Dead money: no +1xATR progress in {T.TIME_STOP_BARS}+ bars "
            "(surfaced, not auto-sold)"
        )

    status.regime = None if pd.isna(last.get("regime")) else last.get("regime")

    # Latest technical read, with the holding's buy_price wired into the
    # override check - the first time §4.2's stop-loss breach rule can fire.
    status.signal, status.signal_confidence, status.signal_reason = _latest_signal(
        price_frame, status.buy_price, features=features
    )
    if status.stop_breached and status.signal != "SELL":
        # The trailing stop is a hard exit regardless of what the rules say.
        status.signal = "SELL"
        status.signal_confidence = 100.0
        status.signal_reason = (
            f"Trailing stop breached: {price:.2f} below {stop:.2f}"
        )

    status.context = _build_context(
        status.unrealized_pl_pct, status.signal, status.trailing_stop,
        status.stop_breached,
    )
    return status


def _latest_signal(
    price_frame: pd.DataFrame,
    buy_price: float,
    features: Optional[pd.DataFrame] = None,
) -> tuple[str, Optional[float], Optional[str]]:
    """Most recent signal on the final bar, or HOLD.

    Only a signal on the *last* bar is actionable now; an older one has already
    been acted on or has expired.
    """
    if len(price_frame) < 2:
        return "HOLD", None, None

    # Scores the final bar only. Generating every historical signal to read the
    # last one made this endpoint take ~22s per request against real history.
    latest = signal_engine.latest_signal(
        price_frame, buy_price=buy_price, features=features
    )
    if latest is None:
        return "HOLD", None, None
    return latest.signal_type, latest.confidence, latest.reason


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------

def list_holdings(
    conn: sqlite3.Connection, include_closed: bool = True
) -> list[HoldingStatus]:
    """All holdings with live P/L and risk state."""
    sql = """
        SELECT h.*, t.symbol
          FROM holdings h
          JOIN tickers t ON t.id = h.ticker_id
    """
    if not include_closed:
        sql += " WHERE h.is_closed = 0"
    sql += " ORDER BY h.buy_date DESC"

    rows = conn.execute(sql).fetchall()

    # Frame + features come from the process-wide TTL cache, so repeat requests
    # skip the expanding-percentile computation entirely. The local dicts still
    # matter: several holdings can share one symbol within a single call.
    frames: dict[int, pd.DataFrame] = {}
    features: dict[int, Optional[pd.DataFrame]] = {}
    out = []
    for row in rows:
        ticker_id = row["ticker_id"]
        if ticker_id not in frames:
            frame, feats = signal_engine.load_frame_and_features(conn, ticker_id)
            frames[ticker_id] = frame
            features[ticker_id] = feats
        out.append(
            evaluate_holding(
                row, frames[ticker_id], row["symbol"], features=features[ticker_id]
            )
        )
    return out


def portfolio_totals(holdings: list[HoldingStatus]) -> dict:
    """Aggregate open positions — the inputs §4.9 needs."""
    open_positions = [h for h in holdings if not h.is_closed and h.market_value]

    total_value = sum(h.market_value for h in open_positions)
    total_cost = sum(h.cost_basis for h in open_positions if h.cost_basis)

    # §4.9: "if every stop hits tomorrow, what do I lose?"
    # Breached positions count at full value — see the note in
    # portfolio_risk.compute(). Excluding them makes this read near-zero during
    # a broad pullback, which is exactly when it should read high.
    capital_at_risk = 0.0
    for h in open_positions:
        if h.trailing_stop is None or h.current_price is None:
            continue
        if h.stop_breached or h.current_price <= h.trailing_stop:
            capital_at_risk += h.market_value
        else:
            capital_at_risk += h.shares * (h.current_price - h.trailing_stop)

    return {
        "open_positions": len(open_positions),
        "portfolio_value": round(total_value, 2),
        "cost_basis": round(total_cost, 2),
        "unrealized_pl": round(total_value - total_cost, 2) if total_cost else 0.0,
        "unrealized_pl_pct": (
            round(100.0 * (total_value - total_cost) / total_cost, 2)
            if total_cost else None
        ),
        "total_capital_at_risk": round(capital_at_risk, 2),
        "capital_at_risk_pct": (
            round(100.0 * capital_at_risk / total_value, 2) if total_value else None
        ),
        "positions_at_stop": sum(1 for h in open_positions if h.stop_breached),
        "positions_dead_money": sum(1 for h in open_positions if h.time_stop),
    }
