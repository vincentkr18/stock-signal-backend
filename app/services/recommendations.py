"""§4.8 recommendations — filter, then rank.

Two stages, and the order matters: the §4.5 safety gate decides *eligibility*,
the composite score decides *ranking*. A high technical score cannot rescue a
company that fails the gate.

Scoring uses **percentile ranks within the surviving universe**, not raw values.
§4.8 is explicit about why: raw returns and RSI are not on comparable scales, so
averaging them directly would let whichever component happens to have the widest
numeric range dominate the composite.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from app.config import thresholds as T
from app.services import fundamentals, risk, safety_gate, signal_engine

logger = logging.getLogger(__name__)

# §4.8: "Surface the top 10-20"
DEFAULT_LIMIT = 20

# Trading-day windows
BARS_1M, BARS_3M, BARS_1Y = 21, 63, 252

# Within the return-blend component: 20/40/40, recent weighted but not only recent.
RETURN_BLEND_WEIGHTS = {"1m": 0.20, "3m": 0.40, "1y": 0.40}


@dataclass
class Candidate:
    symbol: str
    name: Optional[str] = None
    sector: Optional[str] = None

    return_1m: Optional[float] = None
    return_3m: Optional[float] = None
    return_1y: Optional[float] = None
    rs_vs_spy: Optional[float] = None
    technical_score: Optional[float] = None
    volume_score: Optional[float] = None
    volatility_adj_return: Optional[float] = None
    max_drawdown_1y: Optional[float] = None

    score: Optional[float] = None
    reason: Optional[str] = None

    passed_safety_gate: bool = True
    failed_gate_reason: Optional[str] = None
    gate_unknown: bool = False
    # True when the ONLY reason for exclusion is absent data, not company
    # quality. ~half of live exclusions are yfinance not reporting a field.
    excluded_for_missing_data: bool = False

    # Populated during ranking so the UI can explain the ordering
    percentiles: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Raw component measurement
# ---------------------------------------------------------------------------

def _technical_health(last: pd.Series) -> Optional[float]:
    """§4.8: above SMA50 & SMA200, RSI 40-65, MACD positive, ADX > 20.

    Four equally-weighted conditions, scored 0..1. RSI is deliberately banded
    rather than "higher is better" — an RSI of 85 is overbought, not healthy,
    which a monotonic score would reward.
    """
    close = last.get("adj_close")
    if close is None or pd.isna(close):
        return None

    conditions, available = 0.0, 0

    for level in ("sma_50", "sma_200"):
        value = last.get(level)
        if value is not None and not pd.isna(value):
            available += 1
            conditions += 1.0 if close > value else 0.0

    rsi = last.get("rsi_14")
    if rsi is not None and not pd.isna(rsi):
        available += 1
        conditions += 1.0 if 40.0 <= rsi <= 65.0 else 0.0

    macd_hist = last.get("macd_hist")
    if macd_hist is not None and not pd.isna(macd_hist):
        available += 1
        conditions += 1.0 if macd_hist > 0 else 0.0

    adx = last.get("adx_14")
    if adx is not None and not pd.isna(adx):
        available += 1
        conditions += 1.0 if adx > T.ADX_TREND_THRESHOLD else 0.0

    return conditions / available if available else None


def _volume_conviction(df: pd.DataFrame, last: pd.Series) -> Optional[float]:
    """OBV trend plus relative volume, 0..1."""
    score, available = 0.0, 0

    if "obv" in df and len(df) > T.OBV_SLOPE_LOOKBACK:
        recent = df["obv"].dropna()
        if len(recent) > T.OBV_SLOPE_LOOKBACK:
            change = recent.iloc[-1] - recent.iloc[-T.OBV_SLOPE_LOOKBACK - 1]
            available += 1
            score += 1.0 if change > 0 else 0.0

    rel_volume = last.get("rel_volume")
    if rel_volume is not None and not pd.isna(rel_volume):
        available += 1
        # Cap at 1.0: 5x volume is not five times as convincing as 1x, and
        # uncapped it would let one spike dominate the whole component.
        score += min(float(rel_volume) / T.REL_VOLUME_CONFIRM, 1.0)

    return score / available if available else None


def measure(
    symbol: str,
    df: pd.DataFrame,
    benchmark: Optional[pd.DataFrame],
    name: Optional[str] = None,
    sector: Optional[str] = None,
) -> Optional[Candidate]:
    """Compute raw (not yet ranked) components for one symbol."""
    if df.empty or len(df) < BARS_3M:
        return None

    last = df.iloc[-1]
    close = df["adj_close"]

    candidate = Candidate(symbol=symbol, name=name, sector=sector)
    candidate.return_1m = risk.period_return(close, BARS_1M)
    candidate.return_3m = risk.period_return(close, BARS_3M)
    candidate.return_1y = risk.period_return(close, BARS_1Y)

    if benchmark is not None and not benchmark.empty:
        candidate.rs_vs_spy = risk.relative_strength(
            close, benchmark["adj_close"], periods=BARS_3M
        )

    candidate.technical_score = _technical_health(last)
    candidate.volume_score = _volume_conviction(df, last)
    candidate.max_drawdown_1y = risk.max_drawdown(close.tail(BARS_1Y))

    # Volatility-adjusted return: rewards steady climbers over lottery tickets.
    volatility = risk.annualized_volatility(close)
    if candidate.return_1y is not None and volatility and volatility > 0:
        candidate.volatility_adj_return = candidate.return_1y / volatility

    return candidate


def _return_blend(candidate: Candidate) -> Optional[float]:
    """20/40/40 across 1M/3M/1Y, renormalized over whatever is available."""
    parts = {
        "1m": candidate.return_1m,
        "3m": candidate.return_3m,
        "1y": candidate.return_1y,
    }
    available = {k: v for k, v in parts.items() if v is not None}
    if not available:
        return None
    total_weight = sum(RETURN_BLEND_WEIGHTS[k] for k in available)
    return sum(RETURN_BLEND_WEIGHTS[k] * v for k, v in available.items()) / total_weight


# ---------------------------------------------------------------------------
# Ranking (§4.8)
# ---------------------------------------------------------------------------

def _percentile_rank(values: pd.Series) -> pd.Series:
    """Rank to 0..1 within the universe; missing values sit at the median.

    Median rather than 0 for missing: a symbol lacking one component should not
    be pushed to the bottom of the list by an absent measurement, which would
    confuse "no data" with "worst in class".

    Note `rank(pct=True)` maps the lowest value to 1/n, not 0 — so in a
    two-symbol universe the loser would score exactly 0.5 and collide with the
    median fill used for missing data. Rescaling to a true 0..1 keeps "worst
    measured" strictly below "not measured".
    """
    ranked = values.rank(method="average", na_option="keep")
    present = ranked.notna().sum()
    if present <= 1:
        # Nothing to discriminate between; everything is the median.
        return pd.Series(0.5, index=values.index)
    scaled = (ranked - 1.0) / (present - 1.0)
    return scaled.fillna(0.5)


def rank(candidates: list[Candidate]) -> list[Candidate]:
    """Score by percentile rank within the surviving universe (§4.8)."""
    if not candidates:
        return []

    frame = pd.DataFrame(
        {
            "rs_vs_spy": [c.rs_vs_spy for c in candidates],
            "return_blend": [_return_blend(c) for c in candidates],
            "technical_score": [c.technical_score for c in candidates],
            "volume_score": [c.volume_score for c in candidates],
            "volatility_adj_return": [c.volatility_adj_return for c in candidates],
            # Drawdowns are already negative (-0.05 shallow, -0.70 deep), and
            # ranking is "higher is better", so the raw value is ALREADY the
            # resilience measure: -0.05 > -0.70. Negating it — the intuitive
            # move for an "inverse" component — ranks the deepest drawdown best,
            # which is exactly backwards.
            "drawdown_resilience": [c.max_drawdown_1y for c in candidates],
        }
    )

    ranks = {col: _percentile_rank(frame[col]) for col in frame.columns}

    for i, candidate in enumerate(candidates):
        total = 0.0
        percentiles = {}
        for component, weight in T.RECOMMENDATION_WEIGHTS.items():
            value = float(ranks[component].iloc[i])
            percentiles[component] = round(100.0 * value, 1)
            total += weight * value
        candidate.percentiles = percentiles
        candidate.score = round(100.0 * total, 1)
        candidate.reason = _dominant_reason(candidate)

    return sorted(candidates, key=lambda c: c.score or 0.0, reverse=True)


_REASON_TEXT = {
    "rs_vs_spy": "Outperforming SPY over 3 months",
    "return_blend": "Strong returns across 1M/3M/1Y",
    "technical_score": "Healthy technical setup (trend, RSI, MACD, ADX)",
    "volume_score": "Move backed by volume and rising OBV",
    "volatility_adj_return": "Steady climber — good return per unit of volatility",
    "drawdown_resilience": "Shallow drawdowns — has held up under stress",
}


def _dominant_reason(candidate: Candidate) -> str:
    """The single component this symbol ranks highest on (§4.8's one-liner)."""
    if not candidate.percentiles:
        return "No dominant factor"
    component, percentile = max(candidate.percentiles.items(), key=lambda kv: kv[1])
    return f"{_REASON_TEXT.get(component, component)} (top {100 - percentile:.0f}%)"


def apply_sector_cap(
    candidates: list[Candidate], cap: int = T.MAX_PER_SECTOR
) -> list[Candidate]:
    """§4.8: at most 3 per sector, "so the list doesn't turn into seven
    semiconductor names in the same trade".

    Symbols with no sector recorded are never capped — grouping them under a
    None bucket would silently limit unrelated companies to three between them.
    """
    counts: dict[str, int] = {}
    out = []
    for candidate in candidates:
        sector = candidate.sector
        if not sector:
            out.append(candidate)
            continue
        if counts.get(sector, 0) >= cap:
            continue
        counts[sector] = counts.get(sector, 0) + 1
        out.append(candidate)
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generate(
    conn: sqlite3.Connection,
    limit: int = DEFAULT_LIMIT,
    exclude_tracked: bool = True,
) -> tuple[list[Candidate], list[Candidate]]:
    """Build recommendations from the stored universe.

    Returns (recommended, excluded). §4.5: "Show which gate a near-miss failed,
    rather than silently dropping it — a symbol excluded for one reason is more
    informative than an absent row."
    """
    universe = conn.execute(
        "SELECT symbol, name, sector FROM sp500_universe ORDER BY symbol"
    ).fetchall()
    if not universe:
        return [], []

    tracked = set()
    if exclude_tracked:
        tracked = {
            r["symbol"]
            for r in conn.execute(
                "SELECT symbol FROM tickers WHERE is_active = 1 AND is_visible = 1"
            ).fetchall()
        }

    from app.db import database

    bench_id = database.get_ticker_id(conn, T.BENCHMARK_SYMBOL)
    benchmark = (
        signal_engine.load_price_frame(conn, bench_id) if bench_id is not None else None
    )

    eligible: list[Candidate] = []
    excluded: list[Candidate] = []

    for row in universe:
        symbol = row["symbol"]
        if symbol in tracked:
            continue

        ticker_id = database.get_ticker_id(conn, symbol)
        if ticker_id is None:
            continue

        df = signal_engine.load_price_frame(conn, ticker_id)
        if df.empty:
            continue

        candidate = measure(
            symbol, df, benchmark, name=row["name"], sector=row["sector"]
        )
        if candidate is None:
            continue

        metrics = fundamentals.get_metrics(conn, ticker_id)
        price = float(df.iloc[-1]["adj_close"]) if not df.empty else None
        gate = safety_gate.evaluate(metrics, sector=row["sector"], price=price)

        candidate.passed_safety_gate = gate.passed
        candidate.failed_gate_reason = gate.all_failure_reasons or None
        candidate.gate_unknown = gate.has_unknowns
        candidate.excluded_for_missing_data = gate.excluded_only_for_missing_data

        (eligible if gate.passed else excluded).append(candidate)

    ranked = apply_sector_cap(rank(eligible))[:limit]

    # Rank the excluded too, so near-misses can be shown in a sensible order.
    rank(excluded)
    excluded.sort(key=lambda c: c.score or 0.0, reverse=True)

    return ranked, excluded[:limit]


_UPSERT = """
INSERT INTO recommendations
    (symbol, score, return_1m, return_3m, return_1y, rs_vs_spy, technical_score,
     volume_score, volatility_adj_return, max_drawdown_1y, sector,
     passed_safety_gate, failed_gate_reason, reason, generated_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
ON CONFLICT(symbol) DO UPDATE SET
    score = excluded.score, return_1m = excluded.return_1m,
    return_3m = excluded.return_3m, return_1y = excluded.return_1y,
    rs_vs_spy = excluded.rs_vs_spy, technical_score = excluded.technical_score,
    volume_score = excluded.volume_score,
    volatility_adj_return = excluded.volatility_adj_return,
    max_drawdown_1y = excluded.max_drawdown_1y, sector = excluded.sector,
    passed_safety_gate = excluded.passed_safety_gate,
    failed_gate_reason = excluded.failed_gate_reason,
    reason = excluded.reason, generated_at = CURRENT_TIMESTAMP
"""


def store(conn: sqlite3.Connection, candidates: list[Candidate]) -> int:
    """Persist recommendations. Idempotent per §3 — UPSERT, never append."""
    if not candidates:
        return 0
    conn.executemany(
        _UPSERT,
        [
            (
                c.symbol, c.score, c.return_1m, c.return_3m, c.return_1y,
                c.rs_vs_spy, c.technical_score, c.volume_score,
                c.volatility_adj_return, c.max_drawdown_1y, c.sector,
                1 if c.passed_safety_gate else 0, c.failed_gate_reason, c.reason,
            )
            for c in candidates
        ],
    )
    return len(candidates)
