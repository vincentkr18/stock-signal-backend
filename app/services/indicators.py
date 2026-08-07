"""Indicator computation — the single wrapper module required by §10.1.

One function per indicator, all taking/returning pandas objects. The signal
engine never calls a third-party TA library directly, so swapping the
implementation later doesn't touch §4 logic.

Implementation note: these are written directly on pandas rather than
delegating to `ta`. That keeps the math inspectable and testable against
hand-checked values (§10.1 asks for exactly that test), and avoids the NumPy
2.x breakage that affects some TA packages. Wilder's smoothing — the piece
§10.1 warns is easy to get subtly wrong — is spelled out explicitly below.

CRITICAL (§3, §13): every price-derived indicator here must be fed
`adj_close`, never raw close, or splits register as crashes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import thresholds as T


# ---------------------------------------------------------------------------
# Smoothing primitives
# ---------------------------------------------------------------------------

def wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (RMA), used by RSI, ATR and ADX.

    Two details, both of which are easy to get wrong and produce
    plausible-looking-but-wrong charts (§10.1):

      1. Wilder's alpha is 1/period, NOT the standard 2/(period+1) EMA alpha.
      2. The recursion is *seeded with the simple mean of the first `period`
         values*. A bare `ewm(adjust=False)` seeds from the first observation
         instead, which permanently under-weights the early window and shifts
         every downstream value. Verified against Wilder's published RSI
         example in tests/test_indicators.py.
    """
    values = series.to_numpy(dtype="float64")
    out = np.full(values.shape, np.nan)

    # Smoothing starts at the first index with `period` valid observations.
    valid = ~np.isnan(values)
    if valid.sum() < period:
        return pd.Series(out, index=series.index, name=series.name)

    start = np.flatnonzero(np.cumsum(valid) == period)[0]
    prev = np.nanmean(values[: start + 1])
    out[start] = prev

    alpha = 1.0 / period
    for i in range(start + 1, len(values)):
        v = values[i]
        if np.isnan(v):
            out[i] = prev
            continue
        prev = prev + alpha * (v - prev)
        out[i] = prev

    return pd.Series(out, index=series.index, name=series.name)


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


# ---------------------------------------------------------------------------
# Momentum
# ---------------------------------------------------------------------------

def rsi(close: pd.Series, period: int = T.RSI_PERIOD) -> pd.Series:
    """Relative Strength Index, Wilder's original formulation."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = wilder_smooth(gain, period)
    avg_loss = wilder_smooth(loss, period)

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # avg_loss == 0 means an unbroken run of gains -> RSI 100 by definition.
    out = out.where(avg_loss != 0.0, 100.0)
    # Both zero (flat series) is undefined; neutral 50 is the conventional fill.
    out = out.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return out.rename("rsi_14")


def macd(
    close: pd.Series,
    fast: int = T.MACD_FAST,
    slow: int = T.MACD_SLOW,
    signal: int = T.MACD_SIGNAL,
) -> pd.DataFrame:
    """MACD line, signal line, and histogram.

    Returns ema_12/ema_26 too, since §3 stores them and they are already
    computed here — no reason to recompute in the caller.
    """
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    # Signal line is an EMA of the MACD line; it can only start once the MACD
    # line exists, hence the dropna round-trip to avoid seeding on NaNs.
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    signal_line = signal_line.where(macd_line.notna())
    return pd.DataFrame(
        {
            "ema_12": ema_fast,
            "ema_26": ema_slow,
            "macd": macd_line,
            "macd_signal": signal_line,
            "macd_hist": macd_line - signal_line,
        }
    )


def stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = T.STOCH_PERIOD,
    smooth_k: int = T.STOCH_SMOOTH_K,
    smooth_d: int = T.STOCH_SMOOTH_D,
) -> pd.DataFrame:
    """Slow Stochastic %K / %D."""
    lowest = low.rolling(window=period, min_periods=period).min()
    highest = high.rolling(window=period, min_periods=period).max()
    span = (highest - lowest).replace(0.0, np.nan)

    raw_k = 100.0 * (close - lowest) / span
    # A flat range (high == low across the window) is undefined; 50 is neutral.
    raw_k = raw_k.where(span.notna() | lowest.isna(), 50.0)

    k = raw_k.rolling(window=smooth_k, min_periods=smooth_k).mean()
    d = k.rolling(window=smooth_d, min_periods=smooth_d).mean()
    return pd.DataFrame({"stoch_k": k, "stoch_d": d})


# ---------------------------------------------------------------------------
# Volatility / risk
# ---------------------------------------------------------------------------

def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True Range: the widest of today's range and the two gap-inclusive spans."""
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)


def atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = T.ATR_PERIOD,
) -> pd.Series:
    """Average True Range — drives every stop, target and position size (§4.4)."""
    return wilder_smooth(true_range(high, low, close), period).rename("atr_14")


def bollinger(
    close: pd.Series,
    period: int = T.BB_PERIOD,
    stddev: float = T.BB_STDDEV,
) -> pd.DataFrame:
    """Bollinger Bands plus width and %B.

    `bb_width` is normalized by the mid band so it is comparable across
    tickers and across time — the §4.2 squeeze rule takes a percentile of it,
    which is meaningless on an unnormalized dollar spread.
    """
    mid = sma(close, period)
    # ddof=0: Bollinger's definition is the population standard deviation.
    sd = close.rolling(window=period, min_periods=period).std(ddof=0)

    upper = mid + stddev * sd
    lower = mid - stddev * sd
    band_span = (upper - lower).replace(0.0, np.nan)

    return pd.DataFrame(
        {
            "bb_upper": upper,
            "bb_mid": mid,
            "bb_lower": lower,
            "bb_width": (upper - lower) / mid.replace(0.0, np.nan),
            "bb_pct_b": (close - lower) / band_span,
        }
    )


# ---------------------------------------------------------------------------
# Volume conviction
# ---------------------------------------------------------------------------

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume: cumulative volume signed by the day's direction."""
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum().rename("obv")


def volume_features(
    volume: pd.Series, period: int = T.VOLUME_SMA_PERIOD
) -> pd.DataFrame:
    """Volume SMA and relative volume (today vs its own average)."""
    vol_sma = sma(volume.astype(float), period)
    return pd.DataFrame(
        {
            "volume_sma_20": vol_sma,
            "rel_volume": volume / vol_sma.replace(0.0, np.nan),
        }
    )


# ---------------------------------------------------------------------------
# Trend strength
# ---------------------------------------------------------------------------

def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = T.ADX_PERIOD,
) -> pd.DataFrame:
    """ADX with +DI / -DI (Wilder).

    This is the indicator §10.1 specifically warns about. The subtleties:
      - Directional movement is only counted when one side's move strictly
        exceeds the other's, otherwise it is zero.
      - Both DM and TR are Wilder-smoothed (not simple averages).
      - ADX is itself a Wilder average of DX, so it needs ~2*period bars
        before it means anything — hence the 250-bar warm-up in §3.1.
    """
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
    )

    tr_smooth = wilder_smooth(true_range(high, low, close), period)
    safe_tr = tr_smooth.replace(0.0, np.nan)

    di_plus = 100.0 * wilder_smooth(plus_dm, period) / safe_tr
    di_minus = 100.0 * wilder_smooth(minus_dm, period) / safe_tr

    di_sum = (di_plus + di_minus).replace(0.0, np.nan)
    dx = 100.0 * (di_plus - di_minus).abs() / di_sum
    adx_line = wilder_smooth(dx, period)

    return pd.DataFrame(
        {"adx_14": adx_line, "di_plus": di_plus, "di_minus": di_minus}
    )


# ---------------------------------------------------------------------------
# Regime (§4.1) — computed here because it is a pure function of indicators
# ---------------------------------------------------------------------------

def classify_regime(
    close: pd.Series, sma_200: pd.Series, adx_14: pd.Series
) -> pd.Series:
    """Per-bar regime label. NaN inputs yield None, never a default label.

    Defaulting an unknown regime to 'chop' or 'bull' would let rules fire on
    warm-up bars where SMA200 doesn't exist yet (§3.1).
    """
    known = close.notna() & sma_200.notna() & adx_14.notna()
    trending = adx_14 >= T.ADX_TREND_THRESHOLD

    regime = pd.Series(np.nan, index=close.index, dtype=object)
    regime[known & ~trending] = T.REGIME_CHOP
    regime[known & trending & (close > sma_200)] = T.REGIME_BULL
    regime[known & trending & (close <= sma_200)] = T.REGIME_BEAR
    return regime.rename("regime")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

# Columns written to price_history by compute_all(), in schema order.
INDICATOR_COLUMNS = [
    "sma_20", "sma_50", "sma_200",
    "ema_12", "ema_26",
    "rsi_14",
    "macd", "macd_signal", "macd_hist",
    "stoch_k", "stoch_d",
    "atr_14",
    "bb_upper", "bb_mid", "bb_lower", "bb_width", "bb_pct_b",
    "obv", "volume_sma_20", "rel_volume",
    "adx_14", "di_plus", "di_minus",
    "regime",
]


def compute_all(df: pd.DataFrame) -> pd.DataFrame:
    """Compute every §4 indicator for an OHLCV frame.

    Expects columns: open, high, low, close, adj_close, volume — indexed by
    date, ascending. Returns a copy with INDICATOR_COLUMNS added.

    All price-derived indicators use `adj_close`. High/low are used raw for
    range-based indicators (ATR, ADX, Stochastic); on a split day that single
    bar's range is distorted, which Wilder smoothing absorbs — whereas using
    raw close for trend indicators would fabricate a permanent cliff.
    """
    if df.empty:
        return df.copy()

    out = df.copy().sort_index()

    close = out["adj_close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float)

    # Scale high/low by the adjustment ratio so range indicators live in the
    # same price space as adj_close (otherwise ATR on a post-split series is
    # measured against pre-split highs).
    ratio = (close / out["close"].astype(float).replace(0.0, np.nan)).fillna(1.0)
    adj_high = high * ratio
    adj_low = low * ratio

    for period in T.SMA_PERIODS:
        out[f"sma_{period}"] = sma(close, period)

    out = out.join(macd(close))
    out["rsi_14"] = rsi(close)
    out = out.join(stochastic(adj_high, adj_low, close))
    out["atr_14"] = atr(adj_high, adj_low, close)
    out = out.join(bollinger(close))
    out["obv"] = obv(close, volume)
    out = out.join(volume_features(volume))
    out = out.join(adx(adj_high, adj_low, close))
    out["regime"] = classify_regime(close, out["sma_200"], out["adx_14"])

    return out
