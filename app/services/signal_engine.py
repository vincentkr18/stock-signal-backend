"""Signal generation — orchestrates §4.1 regime gating, §4.2 rules, §4.3
scoring and §4.4 risk framing across a price series.

Lookahead discipline (§13): every derived feature here is computed with a
*trailing* window. `rolling()` in pandas is trailing by default, and the two
percentile/extreme features that could easily reach forward use `.expanding()`
or explicit `.shift()`. This module is what the backtest replays, so a
lookahead bug here would flatter every result in §13.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from app.config import thresholds as T
from app.services import cache, risk, scoring
from app.services.scoring import ScoreResult

logger = logging.getLogger(__name__)

# Minimum confidence for a signal to be recorded at all. Below this the rules
# that fired are noise rather than a call.
MIN_SIGNAL_CONFIDENCE = 30.0


@dataclass
class Signal:
    date: str
    signal_type: str
    price: float
    reason: str
    components: list[dict]
    confidence: float
    regime: Optional[str]
    atr_at_signal: Optional[float]
    suggested_stop: Optional[float]
    suggested_target: Optional[float]
    band: str = "LOW"
    is_override: bool = False


# ---------------------------------------------------------------------------
# Derived features that need a window wider than the two bars a rule sees
# ---------------------------------------------------------------------------

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the multi-bar features §4.2 rules depend on.

    All windows are trailing. `bb_squeezed` uses an expanding percentile rank so
    that at bar t it reflects only history up to t — a full-series
    `quantile(0.20)` would leak the future into every early bar, which is the
    lookahead bug §13 calls the most common and most flattering.
    """
    out = df.copy()

    # OBV slope over the lookback (§4.2 "OBV rising over 10 bars").
    obv_change = out["obv"] - out["obv"].shift(T.OBV_SLOPE_LOOKBACK)
    out["obv_rising"] = np.where(obv_change.isna(), np.nan, obv_change > 0)
    out["obv_falling"] = np.where(obv_change.isna(), np.nan, obv_change < 0)

    # Bollinger squeeze: width in its own bottom 20th percentile, judged only
    # against history available at that bar.
    width = out["bb_width"]
    pct_rank = width.expanding(min_periods=T.BB_PERIOD).apply(
        lambda w: (w <= w[-1]).mean(), raw=True
    )
    out["bb_squeezed"] = np.where(
        pct_rank.isna(), np.nan, pct_rank <= T.BB_SQUEEZE_PERCENTILE
    )

    # Price making highs: at/near the trailing 20-bar maximum (§4.2 divergence).
    rolling_max = out["adj_close"].rolling(T.TRAILING_HIGH_LOOKBACK, min_periods=T.TRAILING_HIGH_LOOKBACK).max()
    out["price_making_highs"] = np.where(
        rolling_max.isna(), np.nan, out["adj_close"] >= rolling_max * 0.99
    )

    # Trailing high for the §4.2 bear-market drawdown override.
    out["trailing_high"] = rolling_max

    return out


# ---------------------------------------------------------------------------
# Hard SELL overrides (§4.2) — risk control, not prediction
# ---------------------------------------------------------------------------

def check_sell_overrides(
    cur: pd.Series, buy_price: Optional[float] = None
) -> Optional[str]:
    """Return an override reason, or None.

    These fire at confidence 100 regardless of the composite because they are
    risk control: the position has already gone wrong.
    """
    close = cur.get("adj_close")
    atr = cur.get("atr_14")

    # Stop-loss breach on an open holding.
    if buy_price is not None and not pd.isna(atr) and not pd.isna(close):
        stop = buy_price - T.STOP_ATR_MULTIPLE * atr
        if close < stop:
            return f"Stop-loss breach: close {close:.2f} below stop {stop:.2f}"

    # >8% below the trailing 20-day high while in a bear regime.
    trailing_high = cur.get("trailing_high")
    if (
        cur.get("regime") == T.REGIME_BEAR
        and not pd.isna(trailing_high)
        and not pd.isna(close)
        and trailing_high > 0
    ):
        drop = (trailing_high - close) / trailing_high
        if drop > T.BEAR_DRAWDOWN_TRIGGER:
            return (
                f"Down {drop:.1%} from 20-day high in bear regime "
                f"(threshold {T.BEAR_DRAWDOWN_TRIGGER:.0%})"
            )
    return None


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _build_signal(
    date: pd.Timestamp, cur: pd.Series, result: ScoreResult
) -> Signal:
    price = float(cur["adj_close"])
    atr = cur.get("atr_14")
    atr = None if pd.isna(atr) else float(atr)

    framing = risk.frame_risk(price, atr) if result.direction == "BUY" else None

    return Signal(
        date=date.strftime("%Y-%m-%d"),
        signal_type=result.direction,
        price=price,
        reason=scoring.build_reason(result),
        components=[c.as_dict() for c in result.components],
        confidence=result.confidence,
        regime=None if pd.isna(cur.get("regime")) else cur.get("regime"),
        atr_at_signal=atr,
        suggested_stop=framing.stop if framing else None,
        suggested_target=framing.target if framing else None,
        band=result.band,
    )


def generate_signals(
    df: pd.DataFrame,
    min_confidence: float = MIN_SIGNAL_CONFIDENCE,
    buy_price: Optional[float] = None,
) -> list[Signal]:
    """Generate signals across a price+indicator frame.

    `df` must carry the columns written by indicators.compute_all(). Returns at
    most one signal per bar per direction; when both directions clear the
    threshold on the same bar, the stronger one wins — emitting both would be
    incoherent advice.
    """
    if df.empty or len(df) < 2:
        return []

    features = prepare_features(df)
    signals: list[Signal] = []
    override_active = False

    for i in range(1, len(features)):
        prev = features.iloc[i - 1]
        cur = features.iloc[i]
        date = features.index[i]

        if pd.isna(cur.get("adj_close")):
            continue

        regime = cur.get("regime")
        regime = None if pd.isna(regime) else regime

        # Hard overrides bypass scoring entirely (§4.2).
        override = check_sell_overrides(cur, buy_price=buy_price)

        # A breach is one EVENT, not a daily state (§4.6: "breach = hard SELL").
        # A sustained downtrend keeps the condition true for weeks; emitting it
        # on every bar would report one exit as dozens of signals and swamp the
        # composite rules that should speak once the position is already out.
        if override and override_active:
            continue
        override_active = bool(override)

        if override:
            atr = cur.get("atr_14")
            signals.append(
                Signal(
                    date=date.strftime("%Y-%m-%d"),
                    signal_type="SELL",
                    price=float(cur["adj_close"]),
                    reason=override,
                    components=[{"rule": "hard_override", "direction": "SELL",
                                 "weight": 1.0, "value": 1, "dimension": "risk"}],
                    confidence=100.0,
                    regime=regime,
                    atr_at_signal=None if pd.isna(atr) else float(atr),
                    suggested_stop=None,
                    suggested_target=None,
                    band="HIGH",
                    is_override=True,
                )
            )
            continue

        buy = scoring.score(prev, cur, regime, "BUY")
        sell = scoring.score(prev, cur, regime, "SELL")

        candidates = [r for r in (buy, sell) if r.fired and r.confidence >= min_confidence]
        if not candidates:
            continue

        best = max(candidates, key=lambda r: r.confidence)
        signals.append(_build_signal(date, cur, best))

    return signals


def latest_signal(
    df: pd.DataFrame,
    min_confidence: float = MIN_SIGNAL_CONFIDENCE,
    buy_price: Optional[float] = None,
    features: Optional[pd.DataFrame] = None,
) -> Optional[Signal]:
    """The signal on the final bar only, or None.

    Same result as `generate_signals(...)[-1]` filtered to the last bar, but it
    scores one bar instead of every bar in history. That matters: the holdings
    dashboard only ever asks "what is the call *today*", and running the full
    loop made `/api/holdings` take 22s and `/api/portfolio/risk` 28s once real
    history was loaded (~11.5k bars per ticker). Nearly all of it was pandas
    `.iloc` row access repeated tens of thousands of times to produce one answer.

    Features are still computed over the **whole** frame. They have to be:
    `bb_squeezed` is an expanding percentile rank, so truncating the input
    changes its value and would silently alter the signal. The saving comes
    from not scoring bars whose result is discarded, not from seeing less data.

    One deliberate behavioural difference: `generate_signals` suppresses a
    repeated hard override so a multi-week breach reports once rather than
    daily. That dedup is a property of a *sequence*, and a single bar has no
    sequence. Here a live breach reports every day it holds — which is correct
    for a dashboard, where the question is "is my stop breached right now",
    not "was this the first day it broke".
    """
    if df.empty or len(df) < 2:
        return None

    # `features` lets a caller with several holdings on one ticker reuse a
    # single prepare_features() result. It is O(n) in history and dominates
    # this function, so recomputing it per holding is pure waste.
    if features is None:
        features = prepare_features(df)
    if len(features) < 2:
        return None

    cur = features.iloc[-1]
    prev = features.iloc[-2]
    date = features.index[-1]

    if pd.isna(cur.get("adj_close")):
        return None

    regime = cur.get("regime")
    regime = None if pd.isna(regime) else regime

    override = check_sell_overrides(cur, buy_price=buy_price)
    if override:
        atr = cur.get("atr_14")
        return Signal(
            date=date.strftime("%Y-%m-%d"),
            signal_type="SELL",
            price=float(cur["adj_close"]),
            reason=override,
            components=[{"rule": "hard_override", "direction": "SELL",
                         "weight": 1.0, "value": 1, "dimension": "risk"}],
            confidence=100.0,
            regime=regime,
            atr_at_signal=None if pd.isna(atr) else float(atr),
            suggested_stop=None,
            suggested_target=None,
            band="HIGH",
            is_override=True,
        )

    buy = scoring.score(prev, cur, regime, "BUY")
    sell = scoring.score(prev, cur, regime, "SELL")
    candidates = [r for r in (buy, sell) if r.fired and r.confidence >= min_confidence]
    if not candidates:
        return None

    return _build_signal(date, cur, max(candidates, key=lambda r: r.confidence))


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

_SIGNAL_UPSERT = """
INSERT INTO signals
    (ticker_id, date, signal_type, price, reason, components, confidence,
     regime, atr_at_signal, suggested_stop, suggested_target)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(ticker_id, date, signal_type) DO UPDATE SET
    price = excluded.price,
    reason = excluded.reason,
    components = excluded.components,
    confidence = excluded.confidence,
    regime = excluded.regime,
    atr_at_signal = excluded.atr_at_signal,
    suggested_stop = excluded.suggested_stop,
    suggested_target = excluded.suggested_target
"""


def store_signals(
    conn: sqlite3.Connection, ticker_id: int, signals: list[Signal]
) -> int:
    """UPSERT signals. Idempotent per §3 — regenerating must not duplicate."""
    if not signals:
        return 0
    conn.executemany(
        _SIGNAL_UPSERT,
        [
            (
                ticker_id, s.date, s.signal_type, s.price, s.reason,
                json.dumps(s.components), s.confidence, s.regime,
                s.atr_at_signal, s.suggested_stop, s.suggested_target,
            )
            for s in signals
        ],
    )
    return len(signals)


def load_price_frame(conn: sqlite3.Connection, ticker_id: int) -> pd.DataFrame:
    """Read a ticker's full stored history as an indicator frame."""
    df = pd.read_sql_query(
        "SELECT * FROM price_history WHERE ticker_id = ? ORDER BY date",
        conn,
        params=(ticker_id,),
        parse_dates=["date"],
    )
    return df.set_index("date") if not df.empty else df


def load_frame_and_features(
    conn: sqlite3.Connection, ticker_id: int
) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Cached (price_frame, features) for a ticker.

    Both are pure functions of stored price rows, so they stay valid until
    prices change — which `cache.bump_version()` detects at the point of write.
    This is the hot path: prepare_features() runs an expanding percentile over
    full history, and it dominated /api/holdings and /api/portfolio/risk.

    The returned frames are **shared**, so callers must treat them as
    read-only. Every current caller only reads (`.iloc`, comparisons, slicing
    into new objects); none mutates in place.
    """
    def compute() -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        frame = load_price_frame(conn, ticker_id)
        features = prepare_features(frame) if len(frame) >= 2 else None
        return frame, features

    return cache.get_or_compute(f"frame_features:{ticker_id}", compute)


def regenerate_for_ticker(conn: sqlite3.Connection, ticker_id: int) -> int:
    """Recompute all signals for one ticker from stored prices."""
    df = load_price_frame(conn, ticker_id)
    if df.empty:
        return 0
    return store_signals(conn, ticker_id, generate_signals(df))


# ---------------------------------------------------------------------------
# Performance summary (§5 /performance-summary)
# ---------------------------------------------------------------------------

def performance_summary(conn: sqlite3.Connection, ticker_id: int) -> dict:
    """Pair BUYs with their following SELLs and summarize outcomes.

    Win rate is broken out by regime because that is the number that reveals
    whether the engine works generally or only in bull markets (§4.1, §13).
    """
    rows = conn.execute(
        """SELECT date, signal_type, price, confidence, regime
             FROM signals WHERE ticker_id = ? ORDER BY date ASC""",
        (ticker_id,),
    ).fetchall()

    trades: list[dict] = []
    open_buy: Optional[dict] = None

    for r in rows:
        if r["signal_type"] == "BUY" and open_buy is None:
            open_buy = dict(r)
        elif r["signal_type"] == "SELL" and open_buy is not None:
            entry, exit_ = open_buy["price"], r["price"]
            if entry and entry > 0:
                trades.append(
                    {
                        "buy_date": open_buy["date"],
                        "sell_date": r["date"],
                        "buy_price": entry,
                        "sell_price": exit_,
                        "return_pct": 100.0 * (exit_ - entry) / entry,
                        # Attribute the trade to the regime it was ENTERED in —
                        # that is the decision being evaluated.
                        "regime": open_buy["regime"],
                        "holding_days": (
                            pd.Timestamp(r["date"]) - pd.Timestamp(open_buy["date"])
                        ).days,
                    }
                )
            open_buy = None

    wins = [t for t in trades if t["return_pct"] > 0]
    losses = [t for t in trades if t["return_pct"] <= 0]

    by_regime: dict[str, dict] = {}
    for regime in {t["regime"] for t in trades if t["regime"]}:
        subset = [t for t in trades if t["regime"] == regime]
        regime_wins = [t for t in subset if t["return_pct"] > 0]
        by_regime[regime] = {
            "trades": len(subset),
            "wins": len(regime_wins),
            "win_rate": round(100.0 * len(regime_wins) / len(subset), 1) if subset else 0.0,
            "avg_return_pct": round(float(np.mean([t["return_pct"] for t in subset])), 2),
        }

    counts = conn.execute(
        """SELECT signal_type, COUNT(*) AS n FROM signals
            WHERE ticker_id = ? GROUP BY signal_type""",
        (ticker_id,),
    ).fetchall()
    signal_counts = {r["signal_type"]: r["n"] for r in counts}

    return {
        "buy_signals": signal_counts.get("BUY", 0),
        "sell_signals": signal_counts.get("SELL", 0),
        "closed_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(100.0 * len(wins) / len(trades), 1) if trades else None,
        "total_return_pct": round(float(sum(t["return_pct"] for t in trades)), 2) if trades else 0.0,
        "avg_win_pct": round(float(np.mean([t["return_pct"] for t in wins])), 2) if wins else None,
        "avg_loss_pct": round(float(np.mean([t["return_pct"] for t in losses])), 2) if losses else None,
        "avg_holding_days": round(float(np.mean([t["holding_days"] for t in trades])), 1) if trades else None,
        "by_regime": by_regime,
        # §13: a handful of trades is not statistical evidence of anything.
        "sample_warning": (
            "Fewer than 20 closed trades - not a statistically meaningful sample"
            if len(trades) < 20 else None
        ),
        "trades": trades,
    }
