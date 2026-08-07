"""FastAPI application entry point.

Run with:  uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
import sqlite3
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import backtest, portfolio, recommendations, tickers
from app.api.deps import get_db
from app.config import thresholds as T
from app.db import database
from app.models.schemas import RefreshRunResponse
from app.services import cache, data_fetch, scheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()
    logger.info("database ready at %s", database.get_db_path())

    # Opt-in: the scheduler makes network calls, so it must not start during
    # tests or a plain import. Set SIGNALS_SCHEDULER=1 to enable it.
    if os.environ.get("SIGNALS_SCHEDULER") == "1":
        scheduler.start()
    else:
        logger.info("scheduler disabled (set SIGNALS_SCHEDULER=1 to enable)")

    yield
    scheduler.shutdown()


app = FastAPI(
    title="Stock Signals API",
    version="0.1.0",
    description="Phase 1: schema, price ingestion, core indicators (§11 steps 1-2)",
    lifespan=lifespan,
)

# Next.js dev server (§1: Next.js is the UI + thin proxy layer).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tickers.router)
app.include_router(backtest.router)
app.include_router(portfolio.router)
app.include_router(recommendations.router)


@app.get("/api/health", tags=["system"])
def health(conn: sqlite3.Connection = Depends(get_db)) -> dict:
    counts = {
        table: conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
        for table in ("tickers", "price_history", "signals")
    }
    return {
        "status": "ok",
        "db": str(database.get_db_path()),
        "counts": counts,
        # Surfaced so cache behaviour is observable rather than guesswork —
        # a hit_rate stuck at 0 means invalidation is firing too often.
        "cache": cache.stats(),
    }


@app.get("/api/refresh/status", tags=["system"])
def refresh_status(conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Per-ticker freshness (§5). The staleness indicator in the UI reads this."""
    rows = conn.execute(
        """SELECT t.symbol, f.last_success_at, f.last_attempt_at,
                  f.last_error, f.consecutive_failures
             FROM tickers t
             LEFT JOIN fetch_status f ON f.ticker_id = t.id
            WHERE t.is_active = 1
            ORDER BY t.symbol"""
    ).fetchall()

    tickers_status = [
        {
            "symbol": r["symbol"],
            "last_success_at": r["last_success_at"],
            "last_attempt_at": r["last_attempt_at"],
            "last_error": r["last_error"],
            "consecutive_failures": r["consecutive_failures"] or 0,
            "stale": data_fetch.is_stale(r["last_success_at"]),
        }
        for r in rows
    ]

    last_run = conn.execute(
        "SELECT * FROM refresh_log ORDER BY id DESC LIMIT 1"
    ).fetchone()

    return {
        "any_stale": any(t["stale"] for t in tickers_status),
        "stale_count": sum(1 for t in tickers_status if t["stale"]),
        "scheduler_running": scheduler.is_running(),
        "refresh_interval_minutes": T.REFRESH_INTERVAL_MINUTES,
        "last_run": dict(last_run) if last_run else None,
        "tickers": tickers_status,
    }


@app.post("/api/refresh", response_model=RefreshRunResponse, tags=["system"])
def trigger_refresh(
    background: BackgroundTasks,
    wait: bool = False,
    include_fundamentals: bool = False,
) -> RefreshRunResponse:
    """Manually trigger the refresh job (§5).

    Runs in the background by default — a full refresh is many sequential
    network calls and would time out an HTTP request. `wait=true` blocks and
    returns the real result, which is what you want from a script.
    """
    if wait:
        return RefreshRunResponse(**scheduler.refresh_all(
            include_fundamentals=include_fundamentals
        ))

    background.add_task(scheduler.refresh_all, include_fundamentals)
    return RefreshRunResponse(
        skipped=False, reason="Scheduled in background; poll /api/refresh/status"
    )
