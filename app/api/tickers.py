"""Ticker CRUD + the §11 step-2 indicator endpoints (/prices, /rsi, /macd)."""

from __future__ import annotations

import json
import sqlite3

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response

from app.api.deps import (
    fetch_series,
    get_db,
    range_start_date,
    resolve_ticker,
    validate_range,
)
from app.config import thresholds as T
from app.db import database
from app.models.schemas import (
    MACDResponse,
    PerformanceSummary,
    PriceResponse,
    RefreshResult,
    RiskResponse,
    RSIResponse,
    SignalsResponse,
    Ticker,
    TickerCreate,
    TrendResponse,
    VolumeResponse,
)
from app.services import data_fetch, risk, signal_engine

router = APIRouter(prefix="/api/tickers", tags=["tickers"])


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------

@router.get("", response_model=list[Ticker])
def list_tickers(
    include_hidden: bool = False, conn: sqlite3.Connection = Depends(get_db)
) -> list[Ticker]:
    """Sidebar pills. Hidden tickers (e.g. SPY as benchmark-only) are excluded
    by default but still tracked — see §3.1."""
    sql = """
        SELECT t.id, t.symbol, t.name, t.type, t.sector, t.is_active, t.is_visible,
               f.last_success_at
          FROM tickers t
          LEFT JOIN fetch_status f ON f.ticker_id = t.id
         WHERE t.is_active = 1
    """
    if not include_hidden:
        sql += " AND t.is_visible = 1"
    sql += " ORDER BY t.type DESC, t.symbol ASC"

    return [
        Ticker(
            id=r["id"],
            symbol=r["symbol"],
            name=r["name"],
            type=r["type"],
            sector=r["sector"],
            is_active=bool(r["is_active"]),
            is_visible=bool(r["is_visible"]),
            data_as_of=r["last_success_at"],
            stale=data_fetch.is_stale(r["last_success_at"]),
        )
        for r in conn.execute(sql).fetchall()
    ]


@router.post("", response_model=Ticker, status_code=201)
def add_ticker(
    payload: TickerCreate,
    background: BackgroundTasks,
    conn: sqlite3.Connection = Depends(get_db),
) -> Ticker:
    """Add a ticker; history is fetched in the background so the pill appears
    immediately (§6) rather than blocking on a multi-year download."""
    existing = database.get_ticker_id(conn, payload.symbol)
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"{payload.symbol} is already tracked")

    ticker_id = database.ensure_ticker(conn, payload.symbol, ticker_type=payload.type)
    conn.commit()

    background.add_task(_backfill, payload.symbol)

    return Ticker(
        id=ticker_id, symbol=payload.symbol, type=payload.type, data_as_of=None, stale=True
    )


def _backfill(symbol: str) -> None:
    """Background history fetch + signal generation. Uses its own connection —
    the request-scoped one is closed by the time this runs."""
    with database.get_conn() as conn:
        result = data_fetch.refresh_symbol(conn, symbol)
        if result.ok:
            ticker_id = database.get_ticker_id(conn, symbol)
            if ticker_id is not None:
                signal_engine.regenerate_for_ticker(conn, ticker_id)


@router.delete("/{symbol}", status_code=204, response_class=Response, response_model=None)
def delete_ticker(
    symbol: str, conn: sqlite3.Connection = Depends(get_db)
) -> None:
    ticker_id = database.get_ticker_id(conn, symbol)
    if ticker_id is None:
        raise HTTPException(status_code=404, detail=f"Ticker '{symbol.upper()}' not found")

    # SPY is structural: it is the §4.8 relative-strength benchmark and the
    # §13 buy-and-hold baseline. Hide it instead of deleting it.
    if symbol.upper() == T.BENCHMARK_SYMBOL:
        conn.execute("UPDATE tickers SET is_visible = 0 WHERE id = ?", (ticker_id,))
        return None

    conn.execute("DELETE FROM tickers WHERE id = ?", (ticker_id,))
    return None


@router.post("/{symbol}/refresh", response_model=RefreshResult)
def refresh_ticker(
    symbol: str, conn: sqlite3.Connection = Depends(get_db)
) -> RefreshResult:
    """Synchronous single-symbol refresh, mainly for debugging a stale pill."""
    ticker_id, _ = resolve_ticker(symbol, conn)
    result = data_fetch.refresh_symbol(conn, symbol)

    # Prices and signals must stay consistent: new bars mean new signals.
    signals = signal_engine.regenerate_for_ticker(conn, ticker_id) if result.ok else 0

    return RefreshResult(
        symbol=result.symbol,
        ok=result.ok,
        rows_written=result.rows_written,
        last_date=result.last_date,
        error=result.error,
        signals_generated=signals,
    )


# ---------------------------------------------------------------------------
# Series endpoints (§5)
# ---------------------------------------------------------------------------

_PRICE_COLS = [
    "open", "high", "low", "close", "adj_close", "volume",
    "sma_20", "sma_50", "sma_200",
    "bb_upper", "bb_mid", "bb_lower",
    "regime",
]
_RSI_COLS = ["rsi_14", "stoch_k", "stoch_d"]
_MACD_COLS = ["macd", "macd_signal", "macd_hist"]
_VOLUME_COLS = ["close", "volume", "volume_sma_20", "rel_volume", "obv"]
_TREND_COLS = ["adx_14", "di_plus", "di_minus", "regime"]


@router.get("/{symbol}/prices", response_model=PriceResponse)
def get_prices(
    symbol: str,
    range_: str = Depends(validate_range),
    conn: sqlite3.Connection = Depends(get_db),
) -> PriceResponse:
    """OHLCV + SMA20/50/200 + Bollinger bands, plus the per-bar regime so the
    chart can shade chop periods (§6, Summary tab row 1)."""
    ticker_id, sym = resolve_ticker(symbol, conn)
    as_of, stale = data_fetch.get_data_as_of(conn, ticker_id)
    return PriceResponse(
        symbol=sym,
        range=range_,
        bars=fetch_series(conn, ticker_id, range_, _PRICE_COLS),
        data_as_of=as_of,
        stale=stale,
    )


@router.get("/{symbol}/rsi", response_model=RSIResponse)
def get_rsi(
    symbol: str,
    range_: str = Depends(validate_range),
    conn: sqlite3.Connection = Depends(get_db),
) -> RSIResponse:
    """RSI(14) + Stochastic %K/%D on one panel (§6, Summary tab row 2).

    Reference levels come from the config so the chart's 30/70 lines can never
    drift out of sync with the rules that fire on them (§12).
    """
    ticker_id, sym = resolve_ticker(symbol, conn)
    as_of, stale = data_fetch.get_data_as_of(conn, ticker_id)
    return RSIResponse(
        symbol=sym,
        range=range_,
        oversold=T.RSI_OVERSOLD,
        overbought=T.RSI_OVERBOUGHT,
        bars=fetch_series(conn, ticker_id, range_, _RSI_COLS),
        data_as_of=as_of,
        stale=stale,
    )


@router.get("/{symbol}/macd", response_model=MACDResponse)
def get_macd(
    symbol: str,
    range_: str = Depends(validate_range),
    conn: sqlite3.Connection = Depends(get_db),
) -> MACDResponse:
    ticker_id, sym = resolve_ticker(symbol, conn)
    as_of, stale = data_fetch.get_data_as_of(conn, ticker_id)
    return MACDResponse(
        symbol=sym,
        range=range_,
        bars=fetch_series(conn, ticker_id, range_, _MACD_COLS),
        data_as_of=as_of,
        stale=stale,
    )


@router.get("/{symbol}/volume", response_model=VolumeResponse)
def get_volume(
    symbol: str,
    range_: str = Depends(validate_range),
    conn: sqlite3.Connection = Depends(get_db),
) -> VolumeResponse:
    """Volume bars + OBV overlay (§6, Summary tab row 4)."""
    ticker_id, sym = resolve_ticker(symbol, conn)
    as_of, stale = data_fetch.get_data_as_of(conn, ticker_id)
    return VolumeResponse(
        symbol=sym,
        range=range_,
        confirm_threshold=T.REL_VOLUME_CONFIRM,
        bars=fetch_series(conn, ticker_id, range_, _VOLUME_COLS),
        data_as_of=as_of,
        stale=stale,
    )


@router.get("/{symbol}/trend", response_model=TrendResponse)
def get_trend(
    symbol: str,
    range_: str = Depends(validate_range),
    conn: sqlite3.Connection = Depends(get_db),
) -> TrendResponse:
    """ADX + DI-/DI+ with the §4.1 chop threshold (§6, Summary tab row 5)."""
    ticker_id, sym = resolve_ticker(symbol, conn)
    as_of, stale = data_fetch.get_data_as_of(conn, ticker_id)
    bars = fetch_series(conn, ticker_id, range_, _TREND_COLS)
    return TrendResponse(
        symbol=sym,
        range=range_,
        chop_threshold=T.ADX_TREND_THRESHOLD,
        current_regime=bars[-1]["regime"] if bars else None,
        bars=bars,
        data_as_of=as_of,
        stale=stale,
    )


@router.get("/{symbol}/risk", response_model=RiskResponse)
def get_risk(
    symbol: str,
    portfolio_value: float | None = None,
    conn: sqlite3.Connection = Depends(get_db),
) -> RiskResponse:
    """§4.4 risk framing at the last close, plus historical downside stats.

    `portfolio_value` is optional; supplying it adds the position-size hint,
    which §4.4 calls the single most useful safety number in the app because it
    converts a signal into an amount you can actually lose.
    """
    ticker_id, sym = resolve_ticker(symbol, conn)
    as_of, stale = data_fetch.get_data_as_of(conn, ticker_id)

    df = signal_engine.load_price_frame(conn, ticker_id)
    if df.empty:
        return RiskResponse(symbol=sym, data_as_of=as_of, stale=stale)

    last = df.iloc[-1]
    price = None if pd.isna(last["adj_close"]) else float(last["adj_close"])
    atr = None if pd.isna(last["atr_14"]) else float(last["atr_14"])

    framing = risk.frame_risk(price or 0.0, atr, portfolio_value=portfolio_value)
    close_1y = df["adj_close"].tail(252)
    atr_pct_series = 100.0 * df["atr_14"] / df["adj_close"]

    return RiskResponse(
        symbol=sym,
        price=price,
        atr_14=atr,
        atr_pct=framing.atr_pct,
        suggested_stop=framing.stop,
        suggested_target=framing.target,
        risk_reward=framing.risk_reward,
        max_drawdown_1y=risk.max_drawdown(close_1y),
        volatility_percentile=risk.volatility_percentile(atr_pct_series),
        annualized_volatility=risk.annualized_volatility(df["adj_close"]),
        regime=None if pd.isna(last.get("regime")) else last.get("regime"),
        position_size_shares=framing.position_size_shares,
        data_as_of=as_of,
        stale=stale,
    )


# ---------------------------------------------------------------------------
# Signals (§5)
# ---------------------------------------------------------------------------

@router.get("/{symbol}/signals", response_model=SignalsResponse)
def get_signals(
    symbol: str,
    range_: str = Depends(validate_range),
    conn: sqlite3.Connection = Depends(get_db),
) -> SignalsResponse:
    """Historical signal events with their per-rule breakdown (§6 Performance tab)."""
    ticker_id, sym = resolve_ticker(symbol, conn)
    as_of, stale = data_fetch.get_data_as_of(conn, ticker_id)

    rows = conn.execute(
        """SELECT date, signal_type, price, reason, components, confidence,
                  regime, atr_at_signal, suggested_stop, suggested_target
             FROM signals
            WHERE ticker_id = ? AND date >= ?
            ORDER BY date DESC""",
        (ticker_id, range_start_date(range_)),
    ).fetchall()

    signals = []
    for r in rows:
        d = dict(r)
        d["components"] = json.loads(d["components"]) if d["components"] else []
        d["band"] = _confidence_band(d["confidence"])
        signals.append(d)

    return SignalsResponse(
        symbol=sym, count=len(signals), signals=signals,
        data_as_of=as_of, stale=stale,
    )


def _confidence_band(confidence: float | None) -> str:
    """§4.3: a bare '73' implies a calibration this engine does not have."""
    if confidence is None:
        return "LOW"
    if confidence >= T.CONFIDENCE_BAND_HIGH:
        return "HIGH"
    if confidence >= T.CONFIDENCE_BAND_MEDIUM:
        return "MEDIUM"
    return "LOW"


@router.get("/{symbol}/performance-summary", response_model=PerformanceSummary)
def get_performance_summary(
    symbol: str, conn: sqlite3.Connection = Depends(get_db)
) -> PerformanceSummary:
    """Win/loss counts and totals, broken out by regime (§4.1, §6)."""
    ticker_id, sym = resolve_ticker(symbol, conn)
    as_of, stale = data_fetch.get_data_as_of(conn, ticker_id)

    summary = signal_engine.performance_summary(conn, ticker_id)
    summary.pop("trades", None)  # detail lives in /signals

    return PerformanceSummary(
        symbol=sym, data_as_of=as_of, stale=stale, **summary
    )


@router.post("/{symbol}/signals/regenerate", response_model=RefreshResult)
def regenerate_signals(
    symbol: str, conn: sqlite3.Connection = Depends(get_db)
) -> RefreshResult:
    """Recompute signals from stored prices without re-fetching.

    This is what a threshold change (§12) needs — there is no reason to
    re-download history to re-run our own rules.
    """
    ticker_id, sym = resolve_ticker(symbol, conn)
    count = signal_engine.regenerate_for_ticker(conn, ticker_id)
    return RefreshResult(symbol=sym, ok=True, rows_written=0, signals_generated=count)
