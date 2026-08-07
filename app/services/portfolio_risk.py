"""§4.9 portfolio-level risk — the gap per-ticker signals cannot see.

Every rule elsewhere judges one ticker in isolation. But the §3.1 seed list is
roughly 60% mega-cap tech — NVDA, AVGO, AMD, TSM, SMCI, MSFT, GOOGL, META and
AAPL all fall together in a rate shock. Each per-ticker signal looks fine while
total exposure is one concentrated bet.

Everything here is a **warning, never a block**. §4.9 is explicit: "it's a
personal tool, not a compliance system." Nothing in this module prevents an
action; it only makes the aggregate visible.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from app.config import thresholds as T
from app.services import holdings as holdings_svc
from app.services import signal_engine

logger = logging.getLogger(__name__)

# §4.9: pairwise correlation on 90-day returns
CORRELATION_WINDOW = 90

# Below this, a correlation estimate is too noisy to act on.
MIN_CORRELATION_BARS = 30


@dataclass
class Warning_:
    """A named, human-readable breach. Never a block."""

    kind: str
    message: str
    value: Optional[float] = None
    threshold: Optional[float] = None


@dataclass
class PortfolioRisk:
    portfolio_value: float = 0.0
    open_positions: int = 0

    sector_concentration: dict = field(default_factory=dict)
    largest_sector: Optional[str] = None
    largest_sector_pct: Optional[float] = None

    portfolio_beta: Optional[float] = None
    beta_coverage_pct: Optional[float] = None

    correlation_warnings: list = field(default_factory=list)

    total_capital_at_risk: float = 0.0
    capital_at_risk_pct: Optional[float] = None

    largest_position: Optional[str] = None
    largest_position_pct: Optional[float] = None

    warnings: list[Warning_] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def all_clear(self) -> bool:
        return not self.warnings


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------

def sector_concentration(positions: list[dict], total_value: float) -> dict:
    """Fraction of portfolio value per sector.

    Positions with no sector recorded are grouped under "Unknown" rather than
    dropped — silently excluding them would understate concentration, which is
    the wrong direction for a risk metric to err in.
    """
    if total_value <= 0:
        return {}
    buckets: dict[str, float] = {}
    for p in positions:
        sector = p.get("sector") or "Unknown"
        buckets[sector] = buckets.get(sector, 0.0) + p["market_value"]
    return {k: round(v / total_value, 4) for k, v in sorted(
        buckets.items(), key=lambda kv: kv[1], reverse=True
    )}


def portfolio_beta(positions: list[dict], total_value: float) -> tuple[Optional[float], float]:
    """Position-weighted beta, plus the fraction of value it covers.

    Returns coverage because a beta computed over 40% of the portfolio is a
    very different claim from one covering all of it, and a bare number would
    hide that.
    """
    if total_value <= 0:
        return None, 0.0

    weighted, covered = 0.0, 0.0
    for p in positions:
        beta = p.get("beta")
        if beta is None or pd.isna(beta):
            continue
        weighted += beta * p["market_value"]
        covered += p["market_value"]

    if covered <= 0:
        return None, 0.0
    # Normalize by covered value, not total: otherwise missing betas silently
    # drag the portfolio beta toward zero, reading as "less market risk".
    return round(weighted / covered, 3), round(100.0 * covered / total_value, 1)


def pairwise_correlations(
    returns: dict[str, pd.Series], threshold: float = T.CORRELATION_WARN
) -> list[tuple[str, str, float]]:
    """Flag pairs whose 90-day returns move together above `threshold`.

    §4.9's framing: "NVDA and AMD are effectively one position." Two highly
    correlated holdings are not diversification, they are a doubled bet.
    """
    symbols = sorted(returns)
    flagged: list[tuple[str, str, float]] = []

    for i, a in enumerate(symbols):
        for b in symbols[i + 1:]:
            joined = pd.concat([returns[a], returns[b]], axis=1, join="inner").dropna()
            if len(joined) < MIN_CORRELATION_BARS:
                continue
            corr = joined.iloc[:, 0].corr(joined.iloc[:, 1])
            if corr is not None and not pd.isna(corr) and corr > threshold:
                flagged.append((a, b, round(float(corr), 3)))

    return sorted(flagged, key=lambda x: x[2], reverse=True)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def compute(conn: sqlite3.Connection) -> PortfolioRisk:
    """Build the §4.9 risk snapshot across open holdings."""
    statuses = holdings_svc.list_holdings(conn, include_closed=False)
    open_positions = [
        h for h in statuses
        if not h.is_closed and h.market_value and h.market_value > 0
    ]

    risk = PortfolioRisk(open_positions=len(open_positions))
    if not open_positions:
        risk.notes.append("No open positions")
        return risk

    # Gather per-position metadata in one pass.
    positions: list[dict] = []
    returns: dict[str, pd.Series] = {}

    for h in open_positions:
        row = conn.execute(
            """SELECT t.id, t.sector, m.beta
                 FROM tickers t LEFT JOIN metrics m ON m.ticker_id = t.id
                WHERE t.symbol = ?""",
            (h.symbol,),
        ).fetchone()

        positions.append(
            {
                "symbol": h.symbol,
                "market_value": h.market_value,
                "sector": row["sector"] if row else None,
                "beta": row["beta"] if row else None,
                "shares": h.shares,
                "current_price": h.current_price,
                "trailing_stop": h.trailing_stop,
                "stop_breached": h.stop_breached,
            }
        )

        if row:
            # Only the last ~90 closes are needed, so read those instead of
            # loading full history (11k+ bars per ticker) and discarding it.
            # This is the correlation input, not a signal input — no indicator
            # warm-up is involved, so the short read is exact, not an
            # approximation.
            rows_ = conn.execute(
                """SELECT date, adj_close FROM price_history
                    WHERE ticker_id = ? AND adj_close IS NOT NULL
                    ORDER BY date DESC LIMIT ?""",
                (row["id"], CORRELATION_WINDOW + 1),
            ).fetchall()
            if rows_:
                ordered = list(reversed(rows_))
                # The date index is load-bearing: pairwise_correlations joins
                # on it. A positional index would align two tickers whose
                # histories differ in length by row number instead of by day,
                # correlating Monday against Wednesday.
                series = pd.Series(
                    [r["adj_close"] for r in ordered],
                    index=pd.to_datetime([r["date"] for r in ordered]),
                )
                returns[h.symbol] = series.pct_change().dropna()

    total_value = sum(p["market_value"] for p in positions)
    risk.portfolio_value = round(total_value, 2)

    # --- Sector concentration -------------------------------------------
    risk.sector_concentration = sector_concentration(positions, total_value)
    if risk.sector_concentration:
        sector, pct = next(iter(risk.sector_concentration.items()))
        risk.largest_sector = sector
        risk.largest_sector_pct = round(100.0 * pct, 1)
        if pct > T.SECTOR_CONCENTRATION_WARN:
            risk.warnings.append(Warning_(
                "sector_concentration",
                f"{sector} is {100 * pct:.0f}% of the portfolio "
                f"(warn above {100 * T.SECTOR_CONCENTRATION_WARN:.0f}%) — "
                "these positions will fall together",
                round(100.0 * pct, 1), 100.0 * T.SECTOR_CONCENTRATION_WARN,
            ))

    # --- Portfolio beta --------------------------------------------------
    risk.portfolio_beta, risk.beta_coverage_pct = portfolio_beta(positions, total_value)
    if risk.portfolio_beta is None:
        risk.notes.append("No beta data — refresh fundamentals to enable this")
    elif risk.beta_coverage_pct < 80.0:
        risk.notes.append(
            f"Beta covers only {risk.beta_coverage_pct:.0f}% of portfolio value"
        )

    # --- Pairwise correlation -------------------------------------------
    risk.correlation_warnings = pairwise_correlations(returns)
    for a, b, corr in risk.correlation_warnings:
        risk.warnings.append(Warning_(
            "correlation",
            f"{a} and {b} are {corr:.0%} correlated over {CORRELATION_WINDOW} days "
            "— effectively one position, not two",
            corr, T.CORRELATION_WARN,
        ))

    # --- Capital at risk -------------------------------------------------
    # §4.9: "if every stop hits tomorrow, what do I lose?"
    #
    # Positions already through their stop are counted at their FULL current
    # value, not excluded. Found while running this on a real portfolio: a
    # market-wide pullback puts every holding below `peak - 2*ATR` at once, and
    # excluding them made capital-at-risk read 0.0% on a 2.1-beta portfolio —
    # reporting minimum risk at the exact moment risk was highest, which is the
    # worst possible direction for this metric to fail in.
    #
    # A breached position is not "safe"; it is one whose exit is already
    # triggered and whose remaining downside is unbounded until it is sold.
    at_risk = 0.0
    breached_value = 0.0
    for p in positions:
        if p["current_price"] is None or p["trailing_stop"] is None:
            continue
        if p["stop_breached"] or p["current_price"] <= p["trailing_stop"]:
            breached_value += p["market_value"]
            at_risk += p["market_value"]
        else:
            at_risk += p["shares"] * (p["current_price"] - p["trailing_stop"])

    risk.total_capital_at_risk = round(at_risk, 2)
    risk.capital_at_risk_pct = round(100.0 * at_risk / total_value, 2)
    if at_risk / total_value > T.CAPITAL_AT_RISK_WARN:
        risk.warnings.append(Warning_(
            "capital_at_risk",
            f"{100 * at_risk / total_value:.1f}% of the portfolio is at risk if every "
            f"stop hits (warn above {100 * T.CAPITAL_AT_RISK_WARN:.0f}%)",
            round(100.0 * at_risk / total_value, 2), 100.0 * T.CAPITAL_AT_RISK_WARN,
        ))

    breached = [
        p["symbol"] for p in positions
        if p["trailing_stop"] is not None and p["current_price"] is not None
        and (p["stop_breached"] or p["current_price"] <= p["trailing_stop"])
    ]
    if breached:
        risk.warnings.append(Warning_(
            "stops_breached",
            f"{len(breached)} position(s) already through their trailing stop "
            f"({', '.join(breached)}) — counted at full value in capital at risk",
            float(len(breached)),
        ))
        risk.notes.append(
            f"${breached_value:,.0f} sits in positions whose stop has already "
            "triggered; §4.6 says these are hard SELLs"
        )

    no_stop = [p["symbol"] for p in positions if p["trailing_stop"] is None]
    if no_stop:
        risk.notes.append(
            f"No trailing stop for {', '.join(no_stop)} — excluded from capital at risk"
        )

    # --- Largest position ------------------------------------------------
    largest = max(positions, key=lambda p: p["market_value"])
    largest_pct = largest["market_value"] / total_value
    risk.largest_position = largest["symbol"]
    risk.largest_position_pct = round(100.0 * largest_pct, 1)
    if largest_pct > T.LARGEST_POSITION_WARN:
        risk.warnings.append(Warning_(
            "largest_position",
            f"{largest['symbol']} is {100 * largest_pct:.0f}% of the portfolio "
            f"(warn above {100 * T.LARGEST_POSITION_WARN:.0f}%)",
            round(100.0 * largest_pct, 1), 100.0 * T.LARGEST_POSITION_WARN,
        ))

    return risk


def store(conn: sqlite3.Connection, risk: PortfolioRisk) -> None:
    """Append a snapshot to portfolio_risk.

    Appends rather than UPSERTs: unlike metrics or recommendations, the history
    of how concentration drifted over time is the interesting part.
    """
    conn.execute(
        """INSERT INTO portfolio_risk
               (portfolio_value, total_capital_at_risk, portfolio_beta,
                largest_position_pct, sector_concentration, correlation_warnings)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            risk.portfolio_value,
            risk.total_capital_at_risk,
            risk.portfolio_beta,
            risk.largest_position_pct,
            json.dumps(risk.sector_concentration),
            json.dumps(risk.correlation_warnings),
        ),
    )
