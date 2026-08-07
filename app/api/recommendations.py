"""§4.8 recommendations and §4.5 metrics endpoints."""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query

from app.api.deps import get_db
from app.config import thresholds as T
from app.db import database
from app.models.schemas import (
    GateCheckOut,
    MetricsResponse,
    Recommendation,
    RecommendationsResponse,
)
from app.services import (
    data_fetch,
    fundamentals,
    recommendations as rec_svc,
    safety_gate,
    signal_engine,
    universe as universe_svc,
)

router = APIRouter(prefix="/api", tags=["recommendations"])


@router.get("/tickers/{symbol}/metrics", response_model=MetricsResponse)
def get_metrics(
    symbol: str, conn: sqlite3.Connection = Depends(get_db)
) -> MetricsResponse:
    """Fundamentals plus the §4.5 gate result, check by check.

    Returning each check separately rather than one boolean is what lets the UI
    colour the risk badges by threshold (§6) instead of showing bare numbers.
    """
    symbol = symbol.upper()
    row = conn.execute(
        "SELECT id, type, sector FROM tickers WHERE symbol = ?", (symbol,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Ticker '{symbol}' is not tracked")

    ticker_id = row["id"]
    metrics = fundamentals.get_metrics(conn, ticker_id)
    as_of, stale = data_fetch.get_data_as_of(conn, ticker_id)

    warnings: list[str] = []
    if metrics is None:
        warnings.append(
            "No fundamental data stored; POST /api/tickers/{symbol}/fundamentals"
        )

    price_row = conn.execute(
        "SELECT adj_close FROM price_history WHERE ticker_id = ? ORDER BY date DESC LIMIT 1",
        (ticker_id,),
    ).fetchone()
    price = price_row["adj_close"] if price_row else None

    gate = safety_gate.evaluate(metrics, sector=row["sector"], price=price)
    blackout, blackout_reason = safety_gate.in_earnings_blackout(metrics)
    if blackout_reason:
        warnings.append(blackout_reason)

    # Index pills have no meaningful fundamentals (§3.1, §6).
    if row["type"] == "index":
        warnings.append("Index/ETF: company fundamentals do not apply")

    payload = dict(metrics or {})
    payload.pop("id", None)
    payload.pop("ticker_id", None)

    return MetricsResponse(
        symbol=symbol,
        type=row["type"],
        sector=row["sector"],
        passed_safety_gate=gate.passed if metrics else None,
        gate_checks=[GateCheckOut(**c.__dict__) for c in gate.checks],
        earnings_blackout=blackout,
        warnings=warnings,
        data_as_of=as_of,
        stale=stale,
        **payload,
    )


@router.post("/tickers/{symbol}/fundamentals")
def refresh_fundamentals(
    symbol: str, conn: sqlite3.Connection = Depends(get_db)
) -> dict:
    """Fetch fundamentals for one symbol (network)."""
    result = fundamentals.refresh_fundamentals(conn, symbol)
    return {"symbol": result.symbol, "ok": result.ok, "error": result.error}


@router.get("/recommendations", response_model=RecommendationsResponse)
def get_recommendations(
    limit: int = Query(rec_svc.DEFAULT_LIMIT, ge=1, le=100),
    conn: sqlite3.Connection = Depends(get_db),
) -> RecommendationsResponse:
    """Top S&P 500 picks: safety-gated, percentile-ranked, sector-capped."""
    ranked, _ = rec_svc.generate(conn, limit=limit)
    rec_svc.store(conn, ranked)

    universe_size = conn.execute(
        "SELECT COUNT(*) AS n FROM sp500_universe"
    ).fetchone()["n"]

    notes = [
        f"Ranked by percentile within the eligible universe; capped at "
        f"{T.MAX_PER_SECTOR} per sector (§4.8)",
        "Scores are relative rankings, not predictions (§14)",
    ]
    if universe_size == 0:
        notes.append("Universe is empty — POST /api/universe/seed first")

    as_of, stale = _universe_freshness(conn)
    return RecommendationsResponse(
        count=len(ranked),
        universe_size=universe_size,
        recommendations=[Recommendation(**c.__dict__) for c in ranked],
        notes=notes,
        data_as_of=as_of,
        stale=stale,
    )


@router.get("/recommendations/excluded", response_model=RecommendationsResponse)
def get_excluded(
    limit: int = Query(rec_svc.DEFAULT_LIMIT, ge=1, le=100),
    conn: sqlite3.Connection = Depends(get_db),
) -> RecommendationsResponse:
    """Near-misses and the specific §4.5 gate each failed.

    §4.5: "a symbol excluded for one reason is more informative than an absent
    row."
    """
    _, excluded = rec_svc.generate(conn, limit=limit)
    as_of, stale = _universe_freshness(conn)
    return RecommendationsResponse(
        count=len(excluded),
        universe_size=conn.execute(
            "SELECT COUNT(*) AS n FROM sp500_universe"
        ).fetchone()["n"],
        recommendations=[Recommendation(**c.__dict__) for c in excluded],
        notes=["Each row names the §4.5 gate it failed"],
        data_as_of=as_of,
        stale=stale,
    )


def _universe_freshness(conn: sqlite3.Connection) -> tuple[str | None, bool]:
    row = conn.execute(
        """SELECT MIN(f.last_success_at) AS oldest FROM fetch_status f
             JOIN tickers t ON t.id = f.ticker_id
             JOIN sp500_universe u ON u.symbol = t.symbol"""
    ).fetchone()
    oldest = row["oldest"] if row else None
    return oldest, data_fetch.is_stale(oldest)


@router.post("/universe/seed")
def seed_universe(conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Populate the S&P 500 constituent list."""
    count = universe_svc.seed_universe(conn)
    return {
        "seeded": count,
        "note": (
            "Current constituents only. Universe-level backtests need a "
            "point-in-time list or survivorship bias inflates results (§13)."
        ),
    }


@router.post("/universe/refresh")
def refresh_universe(
    background: BackgroundTasks,
    limit: int = Query(50, ge=1, le=500),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    """Fetch prices + fundamentals for the universe, in the background.

    Capped by `limit` because this is hundreds of sequential network calls;
    yfinance rate-limits, and a 500-symbol refresh takes many minutes.
    """
    symbols = universe_svc.universe_symbols(conn)[:limit]
    if not symbols:
        raise HTTPException(
            status_code=400, detail="Universe is empty — POST /api/universe/seed first"
        )
    background.add_task(_refresh_universe_task, symbols)
    return {"scheduled": len(symbols), "symbols": symbols[:10]}


def _refresh_universe_task(symbols: list[str]) -> None:
    """Sequential refresh; isolates failures so one bad symbol can't abort it."""
    for symbol in symbols:
        try:
            with database.get_conn() as conn:
                result = data_fetch.refresh_symbol(conn, symbol, period="2y")
                if result.ok:
                    ticker_id = database.get_ticker_id(conn, symbol)
                    if ticker_id is not None:
                        signal_engine.regenerate_for_ticker(conn, ticker_id)
                fundamentals.refresh_fundamentals(conn, symbol)
        except Exception:  # noqa: BLE001 - never let one symbol kill the batch
            continue
