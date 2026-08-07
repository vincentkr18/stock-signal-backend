"""Every tunable number in the signal engine lives here.

Per §12: these are *reasonable defaults, not tuned values*. Keeping them in one
place is what makes the §13 backtest able to sweep them. Nothing else in the
codebase should hard-code a threshold literal.
"""

from dataclasses import dataclass, field, asdict
from typing import Any, Dict

# --------------------------------------------------------------------------
# Indicator periods (§4). Calibrated for DAILY bars — see §12.
# --------------------------------------------------------------------------

SMA_PERIODS = (20, 50, 200)
EMA_PERIODS = (12, 26)

RSI_PERIOD = 14

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

ATR_PERIOD = 14
ADX_PERIOD = 14

BB_PERIOD = 20
BB_STDDEV = 2.0

STOCH_PERIOD = 14
STOCH_SMOOTH_K = 3
STOCH_SMOOTH_D = 3

VOLUME_SMA_PERIOD = 20
OBV_SLOPE_LOOKBACK = 10


# --------------------------------------------------------------------------
# Warm-up (§3.1). SMA200 needs 200 bars; ADX(14) needs ~28 to stabilize.
# Fetch at least this much history *before* the earliest date you want
# signals for, or the leading rows are silently NULL.
# --------------------------------------------------------------------------

WARMUP_BARS = 250


# --------------------------------------------------------------------------
# Regime classification (§4.1)
# --------------------------------------------------------------------------

ADX_TREND_THRESHOLD = 20.0      # below this -> 'chop'

REGIME_CHOP = "chop"
REGIME_BULL = "bull"
REGIME_BEAR = "bear"

# Confidence ceilings imposed by regime (§4.1). Applied last, after scoring.
CONFIDENCE_CAP_CHOP = 50.0
CONFIDENCE_CAP_BEAR_BUY = 60.0


# --------------------------------------------------------------------------
# Rule trigger levels (§4.2)
# --------------------------------------------------------------------------

RSI_OVERSOLD = 30.0
RSI_OVERBOUGHT = 70.0

STOCH_OVERSOLD = 20.0
STOCH_OVERBOUGHT = 80.0

REL_VOLUME_CONFIRM = 1.5        # volume must be 1.5x its 20-day average
BB_SQUEEZE_PERCENTILE = 0.20    # BB width in bottom 20th pct = "squeeze"

# Hard SELL overrides (§4.2) — risk control, not prediction. Fire at 100.
STOP_ATR_MULTIPLE = 2.0         # stop = buy_price - 2*ATR
BEAR_DRAWDOWN_TRIGGER = 0.08    # >8% below trailing 20-day high in bear regime
TRAILING_HIGH_LOOKBACK = 20


# --------------------------------------------------------------------------
# Rule weights (§4.2). Each side MUST sum to 1.0 — enforced by the test in
# tests/test_thresholds.py, because the §4.3 normalization assumes it.
# --------------------------------------------------------------------------

BUY_WEIGHTS: Dict[str, float] = {
    "sma_cross": 0.20,
    "trend_regime": 0.15,
    "macd_cross": 0.15,
    "rsi_recovery": 0.15,
    "stoch_cross": 0.10,
    "volume_confirm": 0.15,
    "bb_squeeze_break": 0.10,
}

SELL_WEIGHTS: Dict[str, float] = {
    "sma_cross_down": 0.20,
    "trend_break": 0.20,
    "macd_cross_down": 0.15,
    "rsi_reversal": 0.15,
    "stoch_reversal": 0.10,
    "distribution": 0.20,
}

# Which dimension each rule measures (§4.0). Drives the diversity multiplier
# in §4.3 — the whole point of the rewrite is that correlated rules firing
# together must not read as independent confirmation.
RULE_DIMENSIONS: Dict[str, str] = {
    "sma_cross": "trend",
    "trend_regime": "trend",
    "macd_cross": "momentum",
    "rsi_recovery": "momentum",
    "stoch_cross": "timing",
    "volume_confirm": "conviction",
    "bb_squeeze_break": "volatility",
    "sma_cross_down": "trend",
    "trend_break": "trend",
    "macd_cross_down": "momentum",
    "rsi_reversal": "momentum",
    "stoch_reversal": "timing",
    "distribution": "conviction",
}

# Rules that survive a 'chop' regime (§4.1): mean-reversion only, no crossovers.
CHOP_ELIGIBLE_RULES = frozenset(
    {"rsi_recovery", "stoch_cross", "bb_squeeze_break", "rsi_reversal", "stoch_reversal"}
)


# --------------------------------------------------------------------------
# Confidence scoring adjustments (§4.3)
# --------------------------------------------------------------------------

OPPOSING_EVIDENCE_FACTOR = 0.5      # net = raw - 0.5 * opposing
SINGLE_DIMENSION_PENALTY = 0.8      # all rules from one dimension -> x0.8
MULTI_DIMENSION_BONUS = 1.1         # 3+ dimensions agree -> x1.1
MULTI_DIMENSION_MIN = 3

CONFIDENCE_BAND_HIGH = 75.0
CONFIDENCE_BAND_MEDIUM = 50.0


# --------------------------------------------------------------------------
# Risk framing (§4.4)
# --------------------------------------------------------------------------

TARGET_ATR_MULTIPLE = 3.0           # target = price + 3*ATR
MIN_RISK_REWARD = 1.5
ACCOUNT_RISK_PCT = 0.01             # risk 1% of portfolio per position
EARNINGS_BLACKOUT_DAYS = 3          # suppress BUY within 3 trading days of earnings
TIME_STOP_BARS = 30                 # no +1*ATR progress in 30 bars -> flag


# --------------------------------------------------------------------------
# Fundamental safety gate (§4.5). A technically-perfect BUY on a company
# burning cash with heavy leverage is the failure mode of pure-technical
# screens; these gate the recommendation engine.
# --------------------------------------------------------------------------

MIN_AVG_DOLLAR_VOLUME = 10_000_000.0
MIN_CURRENT_RATIO = 1.0

# Free cash flow that satisfies the current-ratio gate on its own.
# Not in §4.5 — added after running the gate on live data, where the literal
# "current_ratio > 1.0" rule excluded PG (0.68), ORLY (0.75) and V (0.98).
# Efficient blue-chips run low working capital by design; a company throwing off
# this much cash can pay near-term bills regardless of its balance-sheet ratio.
STRONG_FCF_OVERRIDE = 1_000_000_000.0
MAX_DEBT_TO_EQUITY = 2.0
MIN_PRICE = 5.0
MIN_MARKET_CAP = 2_000_000_000.0
HIGH_GROWTH_REVENUE_THRESHOLD = 0.20   # FCF>0 OR revenue growth >20%

# Leverage is structural in these sectors; D/E is not comparable (§4.5).
DEBT_GATE_WAIVED_SECTORS = frozenset({"Financial Services", "Financials", "Utilities"})


# --------------------------------------------------------------------------
# Recommendation scoring (§4.8) — must sum to 1.0
# --------------------------------------------------------------------------

RECOMMENDATION_WEIGHTS: Dict[str, float] = {
    "rs_vs_spy": 0.25,
    "return_blend": 0.20,
    "technical_score": 0.20,
    "volume_score": 0.10,
    "volatility_adj_return": 0.15,
    "drawdown_resilience": 0.10,
}

MAX_PER_SECTOR = 3
BENCHMARK_SYMBOL = "SPY"


# --------------------------------------------------------------------------
# Portfolio risk warnings (§4.9). Warnings, never blocks.
# --------------------------------------------------------------------------

SECTOR_CONCENTRATION_WARN = 0.40
CORRELATION_WARN = 0.80
CAPITAL_AT_RISK_WARN = 0.06
LARGEST_POSITION_WARN = 0.20


# --------------------------------------------------------------------------
# Data freshness (§5). A failed fetch must degrade *visibly*.
# --------------------------------------------------------------------------

STALE_AFTER_HOURS = 24
REFRESH_INTERVAL_MINUTES = 15


# --------------------------------------------------------------------------
# Range parameter (§5): 7d, 1m, 3m, 6m, 1y, 5y, 10y
# --------------------------------------------------------------------------

RANGE_TO_DAYS: Dict[str, int] = {
    "7d": 7,
    "1m": 30,
    "3m": 90,
    "6m": 180,
    "1y": 365,
    "5y": 365 * 5,
    "10y": 365 * 10,
}

VALID_RANGES = tuple(RANGE_TO_DAYS.keys())


@dataclass(frozen=True)
class ThresholdSet:
    """Snapshot of sweepable values, for §13 parameter sweeps.

    The backtest builds variants of this rather than mutating module globals,
    so a sweep can run without leaking state between runs.
    """

    adx_trend_threshold: float = ADX_TREND_THRESHOLD
    rsi_oversold: float = RSI_OVERSOLD
    rsi_overbought: float = RSI_OVERBOUGHT
    stop_atr_multiple: float = STOP_ATR_MULTIPLE
    target_atr_multiple: float = TARGET_ATR_MULTIPLE
    rel_volume_confirm: float = REL_VOLUME_CONFIRM
    buy_weights: Dict[str, float] = field(default_factory=lambda: dict(BUY_WEIGHTS))
    sell_weights: Dict[str, float] = field(default_factory=lambda: dict(SELL_WEIGHTS))

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_THRESHOLDS = ThresholdSet()
