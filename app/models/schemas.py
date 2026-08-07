"""Pydantic response models.

The `StaleAware` base is deliberately inherited by every price/indicator
response: §5 mandates `data_as_of` + `stale` on all of them, and putting it in
a base class makes omitting it require active effort.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class StaleAware(BaseModel):
    """§5: every price/indicator response carries freshness metadata."""

    data_as_of: Optional[str] = Field(
        None, description="UTC ISO timestamp of the last successful fetch"
    )
    stale: bool = Field(
        True, description="True when data is older than the staleness window"
    )


# ---------------------------------------------------------------------------
# Tickers
# ---------------------------------------------------------------------------

class TickerCreate(BaseModel):
    symbol: str
    type: Literal["stock", "index"] = "stock"

    @field_validator("symbol")
    @classmethod
    def _normalize(cls, v: str) -> str:
        v = v.strip().upper()
        if not v:
            raise ValueError("symbol must not be empty")
        return v


class Ticker(BaseModel):
    id: int
    symbol: str
    name: Optional[str] = None
    type: str = "stock"
    sector: Optional[str] = None
    is_active: bool = True
    is_visible: bool = True
    data_as_of: Optional[str] = None
    stale: bool = True


# ---------------------------------------------------------------------------
# Price / indicator series
# ---------------------------------------------------------------------------

class PriceBar(BaseModel):
    date: str
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    adj_close: Optional[float] = None
    volume: Optional[float] = None
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_mid: Optional[float] = None
    bb_lower: Optional[float] = None
    regime: Optional[str] = None


class PriceResponse(StaleAware):
    symbol: str
    range: str
    bars: list[PriceBar]


class RSIBar(BaseModel):
    date: str
    rsi_14: Optional[float] = None
    stoch_k: Optional[float] = None
    stoch_d: Optional[float] = None


class RSIResponse(StaleAware):
    symbol: str
    range: str
    oversold: float
    overbought: float
    bars: list[RSIBar]


class MACDBar(BaseModel):
    date: str
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None


class MACDResponse(StaleAware):
    symbol: str
    range: str
    bars: list[MACDBar]


class VolumeBar(BaseModel):
    date: str
    close: Optional[float] = None
    volume: Optional[float] = None
    volume_sma_20: Optional[float] = None
    rel_volume: Optional[float] = None
    obv: Optional[float] = None


class VolumeResponse(StaleAware):
    symbol: str
    range: str
    confirm_threshold: float
    bars: list[VolumeBar]


class TrendBar(BaseModel):
    date: str
    adx_14: Optional[float] = None
    di_plus: Optional[float] = None
    di_minus: Optional[float] = None
    regime: Optional[str] = None


class TrendResponse(StaleAware):
    symbol: str
    range: str
    chop_threshold: float
    current_regime: Optional[str] = None
    bars: list[TrendBar]


class RiskResponse(StaleAware):
    """§4.4 risk framing at the last close, plus historical downside stats."""

    symbol: str
    price: Optional[float] = None
    atr_14: Optional[float] = None
    atr_pct: Optional[float] = None
    suggested_stop: Optional[float] = None
    suggested_target: Optional[float] = None
    risk_reward: Optional[float] = None
    max_drawdown_1y: Optional[float] = None
    volatility_percentile: Optional[float] = None
    annualized_volatility: Optional[float] = None
    regime: Optional[str] = None
    position_size_note: str = (
        "Position size = (account_risk_pct x portfolio_value) / (2 x ATR). "
        "Supply portfolio_value to compute it."
    )
    position_size_shares: Optional[float] = None


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

class SignalComponent(BaseModel):
    rule: str
    direction: str
    weight: float
    value: int
    dimension: Optional[str] = None


class SignalOut(BaseModel):
    date: str
    signal_type: str
    price: float
    reason: Optional[str] = None
    confidence: Optional[float] = None
    band: Optional[str] = None
    regime: Optional[str] = None
    atr_at_signal: Optional[float] = None
    suggested_stop: Optional[float] = None
    suggested_target: Optional[float] = None
    components: list[SignalComponent] = Field(default_factory=list)


class SignalsResponse(StaleAware):
    symbol: str
    count: int
    signals: list[SignalOut]


class RegimeStats(BaseModel):
    trades: int
    wins: int
    win_rate: float
    avg_return_pct: float


class PerformanceSummary(StaleAware):
    symbol: str
    buy_signals: int
    sell_signals: int
    closed_trades: int
    wins: int
    losses: int
    win_rate: Optional[float] = None
    total_return_pct: float = 0.0
    avg_win_pct: Optional[float] = None
    avg_loss_pct: Optional[float] = None
    avg_holding_days: Optional[float] = None
    by_regime: dict[str, RegimeStats] = Field(default_factory=dict)
    sample_warning: Optional[str] = None


class RefreshResult(BaseModel):
    symbol: str
    ok: bool
    rows_written: int
    last_date: Optional[str] = None
    error: Optional[str] = None
    signals_generated: int = 0


# ---------------------------------------------------------------------------
# Backtest (§13)
# ---------------------------------------------------------------------------

class BacktestTrade(BaseModel):
    entry_date: str
    entry_price: float
    exit_date: Optional[str] = None
    exit_price: Optional[float] = None
    return_pct: Optional[float] = None
    holding_days: Optional[int] = None
    regime: Optional[str] = None
    confidence: Optional[float] = None
    rules_fired: list[str] = Field(default_factory=list)
    exit_reason: str = "signal"


class RuleAttribution(BaseModel):
    trades: int
    win_rate: float
    avg_return_pct: float
    vs_base_rate: float
    underperforms: bool


class BacktestResponse(BaseModel):
    symbol: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    bars: int = 0
    signal_count: int = 0

    win_rate: Optional[float] = None
    avg_win_pct: Optional[float] = None
    avg_loss_pct: Optional[float] = None
    profit_factor: Optional[float] = None
    total_return_pct: Optional[float] = None
    max_drawdown_pct: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    avg_holding_days: Optional[float] = None

    by_regime: dict[str, RegimeStats] = Field(default_factory=dict)
    rule_attribution: dict[str, RuleAttribution] = Field(default_factory=dict)

    # §13 calls this the metric that matters most.
    benchmark_return_pct: Optional[float] = None
    benchmark_max_drawdown_pct: Optional[float] = None
    benchmark_delta_pct: Optional[float] = None
    beat_benchmark: Optional[bool] = None

    slippage: float = 0.001
    warnings: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    trades: list[BacktestTrade] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Holdings (§4.6)
# ---------------------------------------------------------------------------

class HoldingCreate(BaseModel):
    symbol: str
    buy_date: str
    buy_price: float = Field(gt=0)
    shares: float = Field(gt=0)

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        v = v.strip().upper()
        if not v:
            raise ValueError("symbol must not be empty")
        return v

    @field_validator("buy_date")
    @classmethod
    def _valid_date(cls, v: str) -> str:
        from datetime import date as _date

        try:
            parsed = _date.fromisoformat(v)
        except ValueError as exc:
            raise ValueError("buy_date must be YYYY-MM-DD") from exc
        if parsed > _date.today():
            raise ValueError("buy_date cannot be in the future")
        return v


class HoldingClose(BaseModel):
    sell_date: str
    sell_price: float = Field(gt=0)


class Holding(BaseModel):
    id: int
    symbol: str
    buy_date: str
    buy_price: float
    shares: float
    is_closed: bool = False

    current_price: Optional[float] = None
    market_value: Optional[float] = None
    cost_basis: Optional[float] = None
    unrealized_pl: Optional[float] = None
    unrealized_pl_pct: Optional[float] = None

    trailing_stop: Optional[float] = None
    distance_to_stop_pct: Optional[float] = None
    stop_breached: bool = False
    highest_close_since_buy: Optional[float] = None
    atr_14: Optional[float] = None

    time_stop: bool = False
    days_held: Optional[int] = None

    signal: str = "HOLD"
    signal_confidence: Optional[float] = None
    signal_reason: Optional[str] = None
    regime: Optional[str] = None

    context: str = ""
    warnings: list[str] = Field(default_factory=list)


class HoldingsResponse(StaleAware):
    holdings: list[Holding] = Field(default_factory=list)
    totals: dict = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Watchlist (§4.7)
# ---------------------------------------------------------------------------

class WatchlistCreate(BaseModel):
    symbol: str
    target_price: Optional[float] = Field(None, gt=0)
    notes: Optional[str] = None

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        v = v.strip().upper()
        if not v:
            raise ValueError("symbol must not be empty")
        return v


class WatchlistItem(BaseModel):
    id: int
    symbol: str
    target_price: Optional[float] = None
    notes: Optional[str] = None

    current_price: Optional[float] = None
    verdict: str
    blocker: Optional[str] = None
    distance_to_target_pct: Optional[float] = None

    buy_confidence: Optional[float] = None
    regime: Optional[str] = None
    rsi_14: Optional[float] = None
    stoch_k: Optional[float] = None
    bb_pct_b: Optional[float] = None
    adx_14: Optional[float] = None
    atr_14: Optional[float] = None

    suggested_stop: Optional[float] = None
    suggested_target: Optional[float] = None

    price_vs_sma20: Optional[float] = None
    price_vs_sma50: Optional[float] = None
    price_vs_sma200: Optional[float] = None

    passed_safety_gate: Optional[bool] = None
    failed_gate_reason: Optional[str] = None
    earnings_blackout: bool = False
    earnings_reason: Optional[str] = None

    warnings: list[str] = Field(default_factory=list)


class WatchlistResponse(StaleAware):
    items: list[WatchlistItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Metrics + safety gate (§4.5)
# ---------------------------------------------------------------------------

class GateCheckOut(BaseModel):
    name: str
    passed: bool
    reason: Optional[str] = None
    value: Optional[float] = None
    unknown: bool = False


class MetricsResponse(StaleAware):
    symbol: str
    type: str = "stock"
    sector: Optional[str] = None

    pe_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    eps: Optional[float] = None
    dividend_yield: Optional[float] = None
    market_cap: Optional[float] = None
    week52_high: Optional[float] = None
    week52_low: Optional[float] = None
    beta: Optional[float] = None

    debt_to_equity: Optional[float] = None
    current_ratio: Optional[float] = None
    free_cash_flow: Optional[float] = None
    profit_margin: Optional[float] = None
    return_on_equity: Optional[float] = None
    revenue_growth_yoy: Optional[float] = None
    next_earnings_date: Optional[str] = None
    avg_dollar_volume_30d: Optional[float] = None
    updated_at: Optional[str] = None

    passed_safety_gate: Optional[bool] = None
    gate_checks: list[GateCheckOut] = Field(default_factory=list)
    earnings_blackout: bool = False
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Recommendations (§4.8)
# ---------------------------------------------------------------------------

class Recommendation(BaseModel):
    symbol: str
    name: Optional[str] = None
    sector: Optional[str] = None
    score: Optional[float] = None
    reason: Optional[str] = None

    return_1m: Optional[float] = None
    return_3m: Optional[float] = None
    return_1y: Optional[float] = None
    rs_vs_spy: Optional[float] = None
    technical_score: Optional[float] = None
    volume_score: Optional[float] = None
    volatility_adj_return: Optional[float] = None
    max_drawdown_1y: Optional[float] = None

    passed_safety_gate: bool = True
    failed_gate_reason: Optional[str] = None
    excluded_for_missing_data: bool = False
    percentiles: dict = Field(default_factory=dict)


class RecommendationsResponse(StaleAware):
    count: int = 0
    universe_size: int = 0
    recommendations: list[Recommendation] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class SplitResponse(BaseModel):
    """§13 overfitting guard: tune on one period, validate on an untouched one."""

    symbol: str
    train: BacktestResponse
    # Named `validation`, not `validate`, which shadows BaseModel.validate.
    validation: BacktestResponse
    degradation_pct: Optional[float] = None
    likely_overfit: bool = False
    verdict: str = ""


# ---------------------------------------------------------------------------
# Portfolio risk (§4.9)
# ---------------------------------------------------------------------------

class RiskWarning(BaseModel):
    kind: str
    message: str
    value: Optional[float] = None
    threshold: Optional[float] = None


class PortfolioRiskResponse(StaleAware):
    """§4.9 risk strip. Everything here is a warning, never a block."""

    portfolio_value: float = 0.0
    open_positions: int = 0

    sector_concentration: dict = Field(default_factory=dict)
    largest_sector: Optional[str] = None
    largest_sector_pct: Optional[float] = None

    portfolio_beta: Optional[float] = None
    beta_coverage_pct: Optional[float] = None

    correlation_warnings: list = Field(default_factory=list)

    total_capital_at_risk: float = 0.0
    capital_at_risk_pct: Optional[float] = None

    largest_position: Optional[str] = None
    largest_position_pct: Optional[float] = None

    all_clear: bool = True
    warnings: list[RiskWarning] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class RefreshRunResponse(BaseModel):
    skipped: bool = False
    reason: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    tickers_ok: int = 0
    tickers_failed: int = 0
    duration_seconds: Optional[float] = None
    errors: list[str] = Field(default_factory=list)
