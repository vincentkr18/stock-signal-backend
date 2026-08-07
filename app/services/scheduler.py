"""§11 step 11 — scheduled background refresh (§2).

APScheduler pulls prices for tracked tickers, recomputes indicators and
regenerates signals, so the UI only ever reads pre-computed data and stays
snappy (§2).

Two properties this must have:

  * **Failures are isolated and recorded.** One bad symbol cannot abort the run,
    and every run writes a `refresh_log` row so `/api/refresh/status` can show
    what actually happened rather than implying success by silence (§5).

  * **Runs never overlap.** yfinance is rate-limited and a full refresh can take
    minutes; a second run starting on top of the first would double the request
    rate and make throttling worse, not better.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Optional

from app.config import thresholds as T
from app.db import database
from app.services import data_fetch, fundamentals, portfolio_risk, signal_engine

logger = logging.getLogger(__name__)

_scheduler = None
_run_lock = threading.Lock()

# Fundamentals change quarterly, prices daily — no reason to refetch `info` for
# every symbol on every price run.
FUNDAMENTALS_EVERY_N_RUNS = 24
_run_counter = 0


def refresh_all(
    include_fundamentals: bool = False, period: str = "1y"
) -> dict:
    """Refresh every active ticker. Safe to call directly for a manual trigger.

    Returns a summary dict; also writes a `refresh_log` row.
    """
    if not _run_lock.acquire(blocking=False):
        logger.info("refresh already running; skipping this trigger")
        return {"skipped": True, "reason": "A refresh is already running"}

    started = datetime.now(timezone.utc)
    ok, failed, errors = 0, 0, []

    try:
        with database.get_conn() as conn:
            symbols = [
                r["symbol"]
                for r in conn.execute(
                    "SELECT symbol FROM tickers WHERE is_active = 1 ORDER BY symbol"
                ).fetchall()
            ]

        for symbol in symbols:
            try:
                with database.get_conn() as conn:
                    result = data_fetch.refresh_symbol(conn, symbol, period=period)
                    if result.ok:
                        ticker_id = database.get_ticker_id(conn, symbol)
                        if ticker_id is not None:
                            signal_engine.regenerate_for_ticker(conn, ticker_id)
                        ok += 1
                    else:
                        failed += 1
                        errors.append(f"{symbol}: {result.error}")

                    if include_fundamentals:
                        fundamentals.refresh_fundamentals(conn, symbol)
            except Exception as exc:  # noqa: BLE001 - one symbol must not kill the run
                failed += 1
                errors.append(f"{symbol}: {exc}")
                logger.exception("refresh failed for %s", symbol)

        # Recompute the §4.9 snapshot once prices are current.
        try:
            with database.get_conn() as conn:
                portfolio_risk.store(conn, portfolio_risk.compute(conn))
        except Exception as exc:  # noqa: BLE001
            logger.warning("portfolio risk snapshot failed: %s", exc)

        finished = datetime.now(timezone.utc)
        with database.get_conn() as conn:
            conn.execute(
                """INSERT INTO refresh_log
                       (started_at, finished_at, tickers_ok, tickers_failed, error_detail)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    started.isoformat(), finished.isoformat(), ok, failed,
                    "; ".join(errors[:20]) if errors else None,
                ),
            )

        logger.info(
            "refresh complete: %d ok, %d failed, %.1fs",
            ok, failed, (finished - started).total_seconds(),
        )
        return {
            "skipped": False,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "tickers_ok": ok,
            "tickers_failed": failed,
            "duration_seconds": round((finished - started).total_seconds(), 1),
            "errors": errors[:20],
        }
    finally:
        _run_lock.release()


def _scheduled_job() -> None:
    """Job body: fundamentals only every Nth run."""
    global _run_counter
    _run_counter += 1
    include_fundamentals = _run_counter % FUNDAMENTALS_EVERY_N_RUNS == 1
    refresh_all(include_fundamentals=include_fundamentals)


def start(interval_minutes: int = T.REFRESH_INTERVAL_MINUTES):
    """Start the background scheduler. Idempotent."""
    global _scheduler
    if _scheduler is not None:
        return _scheduler

    try:
        from apscheduler.schedulers.background import BackgroundScheduler
    except ImportError:
        logger.warning("apscheduler not installed; scheduled refresh disabled")
        return None

    _scheduler = BackgroundScheduler(daemon=True)
    _scheduler.add_job(
        _scheduled_job,
        "interval",
        minutes=interval_minutes,
        id="refresh_all",
        # If a run overruns the interval, queue at most one replacement rather
        # than stacking every missed trigger.
        max_instances=1,
        coalesce=True,
    )
    _scheduler.start()
    logger.info("scheduler started: refresh every %d minutes", interval_minutes)
    return _scheduler


def shutdown() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None


def is_running() -> bool:
    return _scheduler is not None and _scheduler.running


def last_run(conn) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM refresh_log ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return dict(row) if row else None
