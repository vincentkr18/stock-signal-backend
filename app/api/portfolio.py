"""Holdings (§4.6) and watchlist (§4.7) endpoints. Configured with explicit Response class for status_code 204."""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response

from app.api.deps import get_db
from app.db import database
from app.models.schemas import (
    Holding,
    HoldingClose,
    HoldingCreate,
    HoldingsResponse,
    PortfolioRiskResponse,
    WatchlistCreate,
    WatchlistItem,
    WatchlistResponse,
)
from app.services import (
    data_fetch,
    holdings as holdings_svc,
    portfolio_risk,
    signal_engine,
    watchlist as watchlist_svc,
)

router = APIRouter(prefix="/api", tags=["portfolio"])


def _backfill(symbol: str) -> None:
    """Fetch history for a newly referenced symbol, in the background."""
    with database.get_conn() as conn:
        result = data_fetch.refresh_symbol(conn, symbol)
        if result.ok:
            ticker_id = database.get_ticker_id(conn, symbol)
            if ticker_id is not None:
                signal_engine.regenerate_for_ticker(conn, ticker_id)


def _global_freshness(conn: sqlite3.Connection) -> tuple[str | None, bool]:
    """Oldest successful fetch across tracked tickers.

    The dashboard shows one staleness indicator (§6), and it must reflect the
    *worst* ticker — reporting the freshest would hide a symbol that has been
    failing for days.
    """
    row = conn.execute(
        """SELECT MIN(f.last_success_at) AS oldest, COUNT(*) AS n
             FROM fetch_status f
             JOIN tickers t ON t.id = f.ticker_id
            WHERE t.is_active = 1"""
    ).fetchone()
    if not row or not row["n"]:
        return None, True
    oldest = row["oldest"]
    return oldest, data_fetch.is_stale(oldest)


# ---------------------------------------------------------------------------
# Holdings (§4.6)
# ---------------------------------------------------------------------------

@router.get("/holdings", response_model=HoldingsResponse)
def list_holdings(
    include_closed: bool = True, conn: sqlite3.Connection = Depends(get_db)
) -> HoldingsResponse:
    """All holdings with live P/L, trailing stop and current signal."""
    statuses = holdings_svc.list_holdings(conn, include_closed=include_closed)
    as_of, stale = _global_freshness(conn)
    return HoldingsResponse(
        holdings=[Holding(**h.__dict__) for h in statuses],
        totals=holdings_svc.portfolio_totals(statuses),
        data_as_of=as_of,
        stale=stale,
    )


@router.post("/holdings", response_model=Holding, status_code=201)
def add_holding(
    payload: HoldingCreate,
    background: BackgroundTasks,
    conn: sqlite3.Connection = Depends(get_db),
) -> Holding:
    """Track a buy. The ticker is created if it isn't already tracked."""
    existed = database.get_ticker_id(conn, payload.symbol) is not None
    ticker_id = database.ensure_ticker(conn, payload.symbol)

    cursor = conn.execute(
        """INSERT INTO holdings (ticker_id, buy_date, buy_price, shares)
           VALUES (?, ?, ?, ?)""",
        (ticker_id, payload.buy_date, payload.buy_price, payload.shares),
    )
    conn.commit()

    if not existed:
        background.add_task(_backfill, payload.symbol)

    row = conn.execute("SELECT * FROM holdings WHERE id = ?", (cursor.lastrowid,)).fetchone()
    frame = signal_engine.load_price_frame(conn, ticker_id)
    return Holding(**holdings_svc.evaluate_holding(row, frame, payload.symbol).__dict__)


@router.post("/holdings/{holding_id}/close", response_model=Holding)
def close_holding(
    holding_id: int, payload: HoldingClose, conn: sqlite3.Connection = Depends(get_db)
) -> Holding:
    """Record a sale. Kept rather than deleted so the position stays in the
    performance record."""
    row = conn.execute("SELECT * FROM holdings WHERE id = ?", (holding_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Holding {holding_id} not found")
    if row["is_closed"]:
        raise HTTPException(status_code=409, detail=f"Holding {holding_id} is already closed")

    conn.execute(
        "UPDATE holdings SET is_closed = 1, sell_date = ?, sell_price = ? WHERE id = ?",
        (payload.sell_date, payload.sell_price, holding_id),
    )
    conn.commit()

    row = conn.execute(
        """SELECT h.*, t.symbol FROM holdings h
             JOIN tickers t ON t.id = h.ticker_id WHERE h.id = ?""",
        (holding_id,),
    ).fetchone()
    frame = signal_engine.load_price_frame(conn, row["ticker_id"])
    return Holding(**holdings_svc.evaluate_holding(row, frame, row["symbol"]).__dict__)


@router.delete("/holdings/{holding_id}", status_code=204, response_class=Response, response_model=None)
def delete_holding(holding_id: int, conn: sqlite3.Connection = Depends(get_db)) -> None:
    cursor = conn.execute("DELETE FROM holdings WHERE id = ?", (holding_id,))
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail=f"Holding {holding_id} not found")
    return None


# ---------------------------------------------------------------------------
# Watchlist (§4.7)
# ---------------------------------------------------------------------------

@router.get("/watchlist", response_model=WatchlistResponse)
def list_watchlist(conn: sqlite3.Connection = Depends(get_db)) -> WatchlistResponse:
    """Each entry with its "can I buy now?" verdict and named blocker."""
    items = watchlist_svc.list_watchlist(conn)
    as_of, stale = _global_freshness(conn)
    return WatchlistResponse(
        items=[WatchlistItem(**i.__dict__) for i in items],
        data_as_of=as_of,
        stale=stale,
    )


@router.post("/watchlist", response_model=WatchlistItem, status_code=201)
def add_watchlist(
    payload: WatchlistCreate,
    background: BackgroundTasks,
    conn: sqlite3.Connection = Depends(get_db),
) -> WatchlistItem:
    existed = database.get_ticker_id(conn, payload.symbol) is not None
    ticker_id = database.ensure_ticker(conn, payload.symbol)

    duplicate = conn.execute(
        "SELECT id FROM watchlist WHERE ticker_id = ?", (ticker_id,)
    ).fetchone()
    if duplicate:
        raise HTTPException(
            status_code=409, detail=f"{payload.symbol} is already on the watchlist"
        )

    cursor = conn.execute(
        "INSERT INTO watchlist (ticker_id, target_price, notes) VALUES (?, ?, ?)",
        (ticker_id, payload.target_price, payload.notes),
    )
    conn.commit()

    if not existed:
        background.add_task(_backfill, payload.symbol)

    row = conn.execute("SELECT * FROM watchlist WHERE id = ?", (cursor.lastrowid,)).fetchone()
    frame = signal_engine.load_price_frame(conn, ticker_id)
    return WatchlistItem(
        **watchlist_svc.evaluate_watchlist_entry(row, frame, payload.symbol).__dict__
    )


@router.delete("/watchlist/{item_id}", status_code=204, response_class=Response, response_model=None)
def delete_watchlist(item_id: int, conn: sqlite3.Connection = Depends(get_db)) -> None:
    cursor = conn.execute("DELETE FROM watchlist WHERE id = ?", (item_id,))
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail=f"Watchlist item {item_id} not found")
    return None


# ---------------------------------------------------------------------------
# Portfolio risk (§4.9)
# ---------------------------------------------------------------------------

@router.get("/portfolio/risk", response_model=PortfolioRiskResponse)
def get_portfolio_risk(
    conn: sqlite3.Connection = Depends(get_db),
) -> PortfolioRiskResponse:
    """Aggregate risk across open holdings: sector concentration, portfolio
    beta, pairwise correlation, capital at risk, largest position.

    §4.9: these are *warnings, never blocks* — "it's a personal tool, not a
    compliance system."
    """
    risk = portfolio_risk.compute(conn)
    as_of, stale = _global_freshness(conn)

    payload = {k: v for k, v in risk.__dict__.items()}
    payload["warnings"] = [w.__dict__ for w in risk.warnings]
    payload["all_clear"] = risk.all_clear

    return PortfolioRiskResponse(**payload, data_as_of=as_of, stale=stale)
