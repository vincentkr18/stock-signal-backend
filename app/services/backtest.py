"""§13 backtest harness — the section that makes the rest of the doc honest.

Everything in §4 is a *hypothesis*. Without measurement, adding indicators just
adds confident-looking noise, and more indicators can easily make results worse
by overfitting. This module is what tells you whether steps 4-5 helped.

The four non-negotiable correctness rules from §13, and where each is enforced:

  1. **No lookahead.** Signals come from signal_engine, whose features use
     expanding/trailing windows only; tests/test_signal_engine.py proves a
     truncated series yields identical signals. This module additionally never
     reads a bar beyond the one being simulated.
  2. **Enter at the next bar's open.** `_next_bar_fill()` — you cannot trade a
     close you have not seen yet. Entering at the signal bar's close is the
     single most flattering bug available here.
  3. **Adjusted close throughout** — inherited from indicators.compute_all().
  4. **Slippage** subtracted on every fill.

Survivorship bias (rule 5 in §13) applies to universe-level recommendation
backtests, not to single-ticker replay; it is handled where the S&P universe is
assembled, and is called out in `BacktestResult.caveats`.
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
from app.services import risk, signal_engine

logger = logging.getLogger(__name__)

# §13: "Subtract a fixed slippage assumption (e.g. 0.1%) per trade."
DEFAULT_SLIPPAGE = 0.001

TRADING_DAYS_PER_YEAR = 252

# §13: "4 trades over 5 years isn't statistical evidence of anything."
MIN_TRADES_FOR_SIGNIFICANCE = 20


@dataclass
class Trade:
    entry_date: str
    entry_price: float
    exit_date: Optional[str]
    exit_price: Optional[float]
    return_pct: Optional[float]
    holding_days: Optional[int]
    regime: Optional[str]
    confidence: Optional[float]
    rules_fired: list[str] = field(default_factory=list)
    exit_reason: str = "signal"

    @property
    def is_win(self) -> bool:
        return bool(self.return_pct is not None and self.return_pct > 0)

    @property
    def is_closed(self) -> bool:
        return self.exit_date is not None


@dataclass
class BacktestResult:
    symbol: str
    start_date: Optional[str]
    end_date: Optional[str]
    bars: int

    trades: list[Trade] = field(default_factory=list)
    signal_count: int = 0

    win_rate: Optional[float] = None
    avg_win_pct: Optional[float] = None
    avg_loss_pct: Optional[float] = None
    profit_factor: Optional[float] = None
    total_return_pct: Optional[float] = None
    max_drawdown_pct: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    avg_holding_days: Optional[float] = None

    by_regime: dict = field(default_factory=dict)
    rule_attribution: dict = field(default_factory=dict)

    benchmark_return_pct: Optional[float] = None
    benchmark_max_drawdown_pct: Optional[float] = None
    benchmark_delta_pct: Optional[float] = None
    beat_benchmark: Optional[bool] = None

    slippage: float = DEFAULT_SLIPPAGE
    warnings: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        out = {k: v for k, v in self.__dict__.items() if k != "trades"}
        out["trades"] = [t.__dict__ for t in self.trades]
        return out


# ---------------------------------------------------------------------------
# Fill simulation (§13 rule 2)
# ---------------------------------------------------------------------------

def _next_bar_fill(
    df: pd.DataFrame, signal_index: int, side: str, slippage: float
) -> Optional[tuple[str, float]]:
    """Fill at the NEXT bar's open, with slippage against you.

    Returns None when the signal lands on the final bar — there is no next bar
    to fill on, and inventing one by using the signal bar's close is exactly
    the lookahead §13 warns about.
    """
    fill_index = signal_index + 1
    if fill_index >= len(df):
        return None

    bar = df.iloc[fill_index]
    price = bar.get("open")
    if price is None or pd.isna(price) or price <= 0:
        # No open recorded; fall back to that same bar's close — still the NEXT
        # bar, so the no-lookahead property holds.
        price = bar.get("adj_close")
        if price is None or pd.isna(price) or price <= 0:
            return None

    # Slippage always hurts: buys fill higher, sells fill lower.
    filled = price * (1 + slippage) if side == "BUY" else price * (1 - slippage)
    return df.index[fill_index].strftime("%Y-%m-%d"), float(filled)


def _adjust_open_to_adjusted_space(df: pd.DataFrame) -> pd.DataFrame:
    """Scale `open` into adj_close space so entries and exits are comparable.

    Without this, a split makes an entry at a raw open and an exit at an
    adjusted close differ by the split factor — a fabricated 2x "return".
    """
    out = df.copy()
    ratio = (out["adj_close"] / out["close"].replace(0.0, np.nan)).fillna(1.0)
    out["open"] = out["open"] * ratio
    return out


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def run_backtest(
    df: pd.DataFrame,
    slippage: float = DEFAULT_SLIPPAGE,
    min_confidence: float = signal_engine.MIN_SIGNAL_CONFIDENCE,
    benchmark: Optional[pd.DataFrame] = None,
    symbol: str = "",
) -> BacktestResult:
    """Replay history bar by bar and record what actually happened.

    Long-only, one position at a time: a BUY opens, the next SELL closes. That
    matches what the app advises a user to do (§6 holdings tracker), so the
    measured result reflects the advice actually given.
    """
    if df is None or df.empty or len(df) < 2:
        return BacktestResult(symbol=symbol, start_date=None, end_date=None, bars=0)

    df = _adjust_open_to_adjusted_space(df.sort_index())
    signals = signal_engine.generate_signals(df, min_confidence=min_confidence)

    result = BacktestResult(
        symbol=symbol,
        start_date=df.index[0].strftime("%Y-%m-%d"),
        end_date=df.index[-1].strftime("%Y-%m-%d"),
        bars=len(df),
        signal_count=len(signals),
        slippage=slippage,
    )

    date_to_index = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(df.index)}
    open_trade: Optional[Trade] = None

    for sig in signals:
        idx = date_to_index.get(sig.date)
        if idx is None:
            continue

        if sig.signal_type == "BUY" and open_trade is None:
            fill = _next_bar_fill(df, idx, "BUY", slippage)
            if fill is None:
                continue
            entry_date, entry_price = fill
            open_trade = Trade(
                entry_date=entry_date,
                entry_price=entry_price,
                exit_date=None,
                exit_price=None,
                return_pct=None,
                holding_days=None,
                regime=sig.regime,
                confidence=sig.confidence,
                rules_fired=[c["rule"] for c in sig.components if c.get("value") == 1],
            )

        elif sig.signal_type == "SELL" and open_trade is not None:
            fill = _next_bar_fill(df, idx, "SELL", slippage)
            if fill is None:
                continue
            exit_date, exit_price = fill
            open_trade.exit_date = exit_date
            open_trade.exit_price = exit_price
            open_trade.return_pct = 100.0 * (exit_price - open_trade.entry_price) / open_trade.entry_price
            open_trade.holding_days = (
                pd.Timestamp(exit_date) - pd.Timestamp(open_trade.entry_date)
            ).days
            open_trade.exit_reason = "override" if sig.is_override else "signal"
            result.trades.append(open_trade)
            open_trade = None

    # An unclosed position at the end is reported but excluded from statistics —
    # counting an open trade's paper gain as a result would flatter the run.
    if open_trade is not None:
        result.warnings.append(
            f"Position opened {open_trade.entry_date} still open at end of test; "
            "excluded from statistics"
        )

    _compute_metrics(result, df)
    _compute_rule_attribution(result)

    if benchmark is not None and not benchmark.empty:
        _compare_to_benchmark(result, df, benchmark, slippage)

    _add_caveats(result)
    return result


# ---------------------------------------------------------------------------
# Metrics (§13)
# ---------------------------------------------------------------------------

def _equity_curve(trades: list[Trade]) -> pd.Series:
    """Compounded equity from sequential trade returns, starting at 1.0."""
    if not trades:
        return pd.Series([1.0])
    factors = [1.0 + (t.return_pct or 0.0) / 100.0 for t in trades]
    return pd.Series(np.cumprod([1.0] + factors))


def _compute_metrics(result: BacktestResult, df: pd.DataFrame) -> None:
    closed = [t for t in result.trades if t.is_closed]
    if not closed:
        result.warnings.append("No closed trades - nothing to measure")
        return

    returns = np.array([t.return_pct for t in closed], dtype=float)
    wins = returns[returns > 0]
    losses = returns[returns <= 0]

    result.win_rate = round(100.0 * len(wins) / len(returns), 1)
    result.avg_win_pct = round(float(wins.mean()), 2) if len(wins) else None
    # §13: "A 40% win rate is fine if wins are 3x losses."
    result.avg_loss_pct = round(float(losses.mean()), 2) if len(losses) else None

    gross_wins = float(wins.sum()) if len(wins) else 0.0
    gross_losses = abs(float(losses.sum())) if len(losses) else 0.0
    # §13: "Below 1.0 = the strategy loses money."
    # A run with no losing trades has an undefined (infinite) profit factor.
    # Reporting None plus an explicit warning is honest; `inf` is not JSON
    # serializable, and a huge sentinel would read as a real measurement.
    if gross_losses > 0:
        result.profit_factor = round(gross_wins / gross_losses, 2)
    else:
        result.profit_factor = None
        if gross_wins > 0:
            result.warnings.append(
                "No losing trades - profit factor is undefined, which almost "
                "always means too few trades rather than a flawless strategy"
            )

    equity = _equity_curve(closed)
    result.total_return_pct = round(float((equity.iloc[-1] - 1.0) * 100.0), 2)

    dd = risk.max_drawdown(equity)
    result.max_drawdown_pct = round(dd * 100.0, 2) if dd is not None else None

    result.sharpe_ratio = _sharpe(closed)
    result.avg_holding_days = round(
        float(np.mean([t.holding_days for t in closed if t.holding_days is not None])), 1
    )

    # Win rate by regime: §4.1 says this is the number that reveals whether the
    # engine works generally or only in bull markets.
    for regime in {t.regime for t in closed if t.regime}:
        subset = [t for t in closed if t.regime == regime]
        subset_returns = np.array([t.return_pct for t in subset], dtype=float)
        regime_wins = subset_returns[subset_returns > 0]
        result.by_regime[regime] = {
            "trades": len(subset),
            "wins": int(len(regime_wins)),
            "win_rate": round(100.0 * len(regime_wins) / len(subset), 1),
            "avg_return_pct": round(float(subset_returns.mean()), 2),
        }

    if len(closed) < MIN_TRADES_FOR_SIGNIFICANCE:
        result.warnings.append(
            f"Only {len(closed)} closed trades - below the {MIN_TRADES_FOR_SIGNIFICANCE} "
            "needed for this to be statistical evidence rather than anecdote"
        )


def _sharpe(trades: list[Trade]) -> Optional[float]:
    """Return per unit of volatility, annualized by trade frequency.

    Annualizing by trades-per-year rather than assuming daily observations —
    these are per-trade returns at irregular intervals, and treating them as
    daily would inflate the ratio by roughly sqrt(252/trades_per_year).
    """
    if len(trades) < 2:
        return None
    returns = np.array([t.return_pct for t in trades], dtype=float) / 100.0
    sd = returns.std(ddof=1)
    if sd == 0:
        return None

    holding = [t.holding_days for t in trades if t.holding_days]
    avg_days = float(np.mean(holding)) if holding else 30.0
    trades_per_year = 365.0 / max(avg_days, 1.0)

    return round(float(returns.mean() / sd * np.sqrt(trades_per_year)), 2)


def _compute_rule_attribution(result: BacktestResult) -> None:
    """§13: measure each rule's standalone win rate from signals.components.

    "Rules that underperform the base rate should have their §4.3 weight
    reduced or be dropped. Expect at least one of the original three to
    disappoint."
    """
    closed = [t for t in result.trades if t.is_closed]
    if not closed:
        return

    base_rate = 100.0 * sum(1 for t in closed if t.is_win) / len(closed)

    for rule in {r for t in closed for r in t.rules_fired}:
        subset = [t for t in closed if rule in t.rules_fired]
        if not subset:
            continue
        rule_wins = sum(1 for t in subset if t.is_win)
        win_rate = 100.0 * rule_wins / len(subset)
        result.rule_attribution[rule] = {
            "trades": len(subset),
            "win_rate": round(win_rate, 1),
            "avg_return_pct": round(
                float(np.mean([t.return_pct for t in subset])), 2
            ),
            "vs_base_rate": round(win_rate - base_rate, 1),
            "underperforms": bool(win_rate < base_rate),
        }


# ---------------------------------------------------------------------------
# Benchmark (§13: "the one that matters most")
# ---------------------------------------------------------------------------

def _compare_to_benchmark(
    result: BacktestResult,
    df: pd.DataFrame,
    benchmark: pd.DataFrame,
    slippage: float,
) -> None:
    """Buy-and-hold SPY over the same window.

    §13: "if the signals don't beat holding an index fund, the honest answer is
    to hold the index fund."

    The benchmark is aligned to the strategy's date range and pays the same
    slippage once each way, so the comparison isn't rigged by transaction costs
    the benchmark never incurs.
    """
    bench = benchmark.sort_index()
    window = bench.loc[
        (bench.index >= pd.Timestamp(result.start_date))
        & (bench.index <= pd.Timestamp(result.end_date))
    ]
    prices = window["adj_close"].dropna() if "adj_close" in window else pd.Series(dtype=float)
    if len(prices) < 2:
        result.warnings.append("Benchmark has insufficient overlap; no comparison made")
        return

    entry = prices.iloc[0] * (1 + slippage)
    exit_ = prices.iloc[-1] * (1 - slippage)
    result.benchmark_return_pct = round(100.0 * (exit_ - entry) / entry, 2)

    bench_dd = risk.max_drawdown(prices)
    result.benchmark_max_drawdown_pct = round(bench_dd * 100.0, 2) if bench_dd is not None else None

    if result.total_return_pct is not None:
        result.benchmark_delta_pct = round(
            result.total_return_pct - result.benchmark_return_pct, 2
        )
        # bool() because the operands may be numpy scalars, and a np.bool_
        # leaking into the response is neither JSON- nor identity-comparable.
        result.beat_benchmark = bool(result.benchmark_delta_pct > 0)
        if not result.beat_benchmark:
            result.warnings.append(
                f"Underperformed buy-and-hold by {abs(result.benchmark_delta_pct):.2f}pp "
                "- on this evidence, holding the index is the better strategy"
            )


def _add_caveats(result: BacktestResult) -> None:
    """State what this measurement does NOT account for (§12, §14).

    Backtested returns read optimistic; they are relative comparisons between
    rule sets, not expected profit.
    """
    result.caveats = [
        f"Slippage assumed at {result.slippage:.2%} per fill; real spreads vary",
        "Commissions, taxes and dividends are not modeled",
        "Entries fill at the next bar's open; real fills may gap past it",
        "Single-ticker replay - no survivorship-bias correction is needed here, "
        "but universe-level backtests must include delisted constituents (§13)",
        "Long-only, one position at a time",
    ]


# ---------------------------------------------------------------------------
# DB-backed entry points
# ---------------------------------------------------------------------------

def backtest_symbol(
    conn: sqlite3.Connection,
    symbol: str,
    slippage: float = DEFAULT_SLIPPAGE,
    min_confidence: float = signal_engine.MIN_SIGNAL_CONFIDENCE,
    start: Optional[str] = None,
    end: Optional[str] = None,
    compare_benchmark: bool = True,
) -> BacktestResult:
    """Backtest one tracked symbol from stored prices."""
    from app.db import database

    ticker_id = database.get_ticker_id(conn, symbol)
    if ticker_id is None:
        return BacktestResult(symbol=symbol.upper(), start_date=None, end_date=None, bars=0)

    df = signal_engine.load_price_frame(conn, ticker_id)
    if df.empty:
        return BacktestResult(symbol=symbol.upper(), start_date=None, end_date=None, bars=0)

    # Slice AFTER indicators were computed on full history, so the warm-up is
    # real data rather than a truncated window (§3.1).
    if start:
        df = df[df.index >= pd.Timestamp(start)]
    if end:
        df = df[df.index <= pd.Timestamp(end)]

    benchmark = None
    if compare_benchmark and symbol.upper() != T.BENCHMARK_SYMBOL:
        bench_id = database.get_ticker_id(conn, T.BENCHMARK_SYMBOL)
        if bench_id is not None:
            benchmark = signal_engine.load_price_frame(conn, bench_id)

    return run_backtest(
        df,
        slippage=slippage,
        min_confidence=min_confidence,
        benchmark=benchmark,
        symbol=symbol.upper(),
    )


# ---------------------------------------------------------------------------
# Overfitting guard (§13)
# ---------------------------------------------------------------------------

# §13: "tune on 2015-2021, validate untouched on 2022-present."
TRAIN_END = "2021-12-31"
VALIDATE_START = "2022-01-01"


@dataclass
class SplitResult:
    train: BacktestResult
    validate: BacktestResult
    degradation_pct: Optional[float] = None
    likely_overfit: bool = False
    verdict: str = ""


def train_validate_split(
    conn: sqlite3.Connection,
    symbol: str,
    train_end: str = TRAIN_END,
    validate_start: str = VALIDATE_START,
    **kwargs,
) -> SplitResult:
    """Run the same rules on a tuning period and an untouched validation period.

    §13: "A rule set that only works on the years you tuned it on has learned
    that period's noise, not a market behavior." This is the check that makes
    that claim testable instead of aspirational.
    """
    train = backtest_symbol(conn, symbol, end=train_end, **kwargs)
    validate = backtest_symbol(conn, symbol, start=validate_start, **kwargs)

    split = SplitResult(train=train, validate=validate)

    if train.win_rate is not None and validate.win_rate is not None:
        split.degradation_pct = round(train.win_rate - validate.win_rate, 1)
        # A large drop from tuning to validation is the signature of overfitting.
        split.likely_overfit = bool(split.degradation_pct > 15.0)
        split.verdict = (
            f"Win rate fell {split.degradation_pct:.1f}pp out of sample - "
            "likely fitted to the tuning period's noise"
            if split.likely_overfit
            else f"Held up out of sample (change {-split.degradation_pct:+.1f}pp)"
        )
    else:
        split.verdict = "Insufficient trades in one or both periods to judge"

    return split


# ---------------------------------------------------------------------------
# Threshold sweep (§12)
# ---------------------------------------------------------------------------

def sweep_min_confidence(
    conn: sqlite3.Connection,
    symbol: str,
    values: tuple[float, ...] = (20.0, 30.0, 40.0, 50.0, 60.0, 70.0),
) -> list[dict]:
    """Sweep the reporting floor and report the trade-off at each level.

    Included because MIN_SIGNAL_CONFIDENCE is a judgment call the requirements
    doc does not specify — it should be chosen from evidence, not taste.
    """
    rows = []
    for value in values:
        r = backtest_symbol(conn, symbol, min_confidence=value, compare_benchmark=False)
        rows.append(
            {
                "min_confidence": value,
                "trades": len([t for t in r.trades if t.is_closed]),
                "win_rate": r.win_rate,
                "profit_factor": r.profit_factor,
                "total_return_pct": r.total_return_pct,
            }
        )
    return rows
