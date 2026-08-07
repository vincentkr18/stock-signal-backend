"""§13 backtest endpoints.

Kept in its own router because backtesting is a different activity from serving
charts: it is how you decide whether to trust the engine at all, not something
the UI polls.
"""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import get_db
from app.models.schemas import BacktestResponse, SplitResponse
from app.services import backtest as bt

router = APIRouter(prefix="/api/backtest", tags=["backtest"])


@router.get("/{symbol}", response_model=BacktestResponse)
def run_backtest(
    symbol: str,
    slippage: float = Query(bt.DEFAULT_SLIPPAGE, ge=0.0, le=0.05),
    min_confidence: float = Query(30.0, ge=0.0, le=100.0),
    start: str | None = None,
    end: str | None = None,
    include_trades: bool = True,
    conn: sqlite3.Connection = Depends(get_db),
) -> BacktestResponse:
    """Replay history and measure what the signals would actually have done.

    Compares against buy-and-hold SPY, which §13 calls the metric that matters
    most: if the signals don't beat holding an index fund, the honest answer is
    to hold the index fund.
    """
    result = bt.backtest_symbol(
        conn, symbol, slippage=slippage, min_confidence=min_confidence,
        start=start, end=end,
    )
    if result.bars == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No stored price history for '{symbol.upper()}' — refresh it first",
        )

    payload = result.as_dict()
    if not include_trades:
        payload["trades"] = []
    return BacktestResponse(**payload)


@router.get("/{symbol}/split", response_model=SplitResponse)
def train_validate(
    symbol: str,
    train_end: str = bt.TRAIN_END,
    validate_start: str = bt.VALIDATE_START,
    conn: sqlite3.Connection = Depends(get_db),
) -> SplitResponse:
    """Tune-period vs untouched-validation comparison (§13 overfitting guard).

    A rule set that only works on the years it was tuned on has learned that
    period's noise, not a market behavior.
    """
    split = bt.train_validate_split(
        conn, symbol, train_end=train_end, validate_start=validate_start
    )
    if split.train.bars == 0 and split.validate.bars == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No stored price history for '{symbol.upper()}'",
        )

    return SplitResponse(
        symbol=symbol.upper(),
        train=BacktestResponse(**split.train.as_dict()),
        validation=BacktestResponse(**split.validate.as_dict()),
        degradation_pct=split.degradation_pct,
        likely_overfit=split.likely_overfit,
        verdict=split.verdict,
    )


@router.get("/{symbol}/sweep")
def sweep(
    symbol: str, conn: sqlite3.Connection = Depends(get_db)
) -> dict:
    """Sweep the confidence floor (§12).

    MIN_SIGNAL_CONFIDENCE is a judgment call the requirements doc does not
    specify; this is how it gets chosen from evidence rather than taste.
    """
    rows = bt.sweep_min_confidence(conn, symbol)
    if not rows:
        raise HTTPException(status_code=404, detail=f"No history for '{symbol.upper()}'")
    return {
        "symbol": symbol.upper(),
        "parameter": "min_confidence",
        "results": rows,
        "note": (
            "Pick a level from this table, not from taste. Beware picking the "
            "peak — that is how overfitting starts (§13)."
        ),
    }
