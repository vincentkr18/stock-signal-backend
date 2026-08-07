-- Schema per §3 of stock-signals-app-requirements.md.
-- Every statement is IF NOT EXISTS so init_db() is idempotent and safe to call
-- on every boot.

PRAGMA foreign_keys = ON;

-- Master list of tickers the user is tracking (sidebar pills)
CREATE TABLE IF NOT EXISTS tickers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT UNIQUE NOT NULL,
    name TEXT,
    -- 'stock' | 'index' — index pills hide PE/EPS-style fundamentals in the UI.
    type TEXT NOT NULL DEFAULT 'stock' CHECK(type IN ('stock','index')),
    sector TEXT,
    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT 1,
    -- SPY must stay tracked even when hidden from the pill row (§3.1): it is
    -- the relative-strength benchmark (§4.8) and the buy-and-hold baseline (§13).
    is_visible BOOLEAN DEFAULT 1
);

-- Daily OHLCV history per ticker
CREATE TABLE IF NOT EXISTS price_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker_id INTEGER NOT NULL REFERENCES tickers(id) ON DELETE CASCADE,
    date DATE NOT NULL,
    open REAL, high REAL, low REAL, close REAL, volume INTEGER,

    -- adjusted close: split/dividend-adjusted. ALL indicator math must use
    -- this, not raw close, or every split shows up as a fake crash signal.
    adj_close REAL,

    -- Trend
    sma_20 REAL, sma_50 REAL, sma_200 REAL,
    ema_12 REAL, ema_26 REAL,

    -- Momentum
    rsi_14 REAL,
    macd REAL, macd_signal REAL, macd_hist REAL,
    stoch_k REAL, stoch_d REAL,

    -- Volatility / risk
    atr_14 REAL,
    bb_upper REAL, bb_mid REAL, bb_lower REAL, bb_width REAL, bb_pct_b REAL,

    -- Volume conviction
    obv REAL,
    volume_sma_20 REAL,
    rel_volume REAL,          -- volume / volume_sma_20

    -- Trend strength / direction
    adx_14 REAL, di_plus REAL, di_minus REAL,

    -- Regime at this bar (§4.1), denormalized so charts can shade chop periods
    -- without recomputing.
    regime TEXT,

    UNIQUE(ticker_id, date)
);

CREATE INDEX IF NOT EXISTS idx_price_ticker_date
    ON price_history(ticker_id, date DESC);

-- Generated buy/sell signal events (for Performance tab)
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker_id INTEGER NOT NULL REFERENCES tickers(id) ON DELETE CASCADE,
    date DATE NOT NULL,
    signal_type TEXT CHECK(signal_type IN ('BUY','SELL')),
    price REAL NOT NULL,
    reason TEXT,

    -- JSON: [{"rule":"sma_cross","direction":"BUY","weight":0.30,"value":1}, ...]
    components TEXT,

    confidence REAL,      -- 0-100 composite score (§4.3)
    regime TEXT,          -- 'bull'|'bear'|'chop'

    -- Risk framing captured at signal time (§4.4)
    atr_at_signal REAL,
    suggested_stop REAL,
    suggested_target REAL,

    -- The refresh job is idempotent: recomputing history must update rows in
    -- place, not append duplicates.
    UNIQUE(ticker_id, date, signal_type)
);

CREATE INDEX IF NOT EXISTS idx_signals_ticker_date
    ON signals(ticker_id, date DESC);

-- Fundamental metrics snapshot per ticker
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker_id INTEGER NOT NULL REFERENCES tickers(id) ON DELETE CASCADE,
    pe_ratio REAL, pb_ratio REAL, eps REAL, dividend_yield REAL,
    market_cap REAL, week52_high REAL, week52_low REAL,
    beta REAL,

    -- Balance-sheet safety; gates the recommendation engine (§4.5).
    debt_to_equity REAL,
    current_ratio REAL,
    free_cash_flow REAL,
    profit_margin REAL,
    return_on_equity REAL,
    revenue_growth_yoy REAL,

    next_earnings_date DATE,
    avg_dollar_volume_30d REAL,

    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    -- One current snapshot per ticker; refresh UPSERTs rather than appending.
    UNIQUE(ticker_id)
);

-- Real portfolio holdings
CREATE TABLE IF NOT EXISTS holdings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker_id INTEGER NOT NULL REFERENCES tickers(id) ON DELETE CASCADE,
    buy_date DATE NOT NULL,
    buy_price REAL NOT NULL,
    shares REAL NOT NULL,
    is_closed BOOLEAN DEFAULT 0,
    sell_date DATE,
    sell_price REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Shortlist / watchlist
CREATE TABLE IF NOT EXISTS watchlist (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker_id INTEGER NOT NULL REFERENCES tickers(id) ON DELETE CASCADE,
    target_price REAL,
    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    notes TEXT
);

-- Cached S&P 500 universe
CREATE TABLE IF NOT EXISTS sp500_universe (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT UNIQUE NOT NULL,
    name TEXT,
    sector TEXT
);

CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    score REAL,
    return_1m REAL, return_3m REAL, return_1y REAL,

    rs_vs_spy REAL,
    technical_score REAL,
    volume_score REAL,
    volatility_adj_return REAL,
    max_drawdown_1y REAL,
    sector TEXT,

    passed_safety_gate BOOLEAN DEFAULT 1,
    failed_gate_reason TEXT,

    reason TEXT,
    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(symbol)
);

-- Portfolio-level risk snapshot (§4.9)
CREATE TABLE IF NOT EXISTS portfolio_risk (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_value REAL,
    total_capital_at_risk REAL,
    portfolio_beta REAL,
    largest_position_pct REAL,
    sector_concentration TEXT,   -- JSON {"Technology": 0.62, ...}
    correlation_warnings TEXT,   -- JSON [["NVDA","AMD",0.87], ...]
    computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Refresh job health — backs /api/refresh/status and the staleness indicator
CREATE TABLE IF NOT EXISTS refresh_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TIMESTAMP,
    finished_at TIMESTAMP,
    tickers_ok INTEGER,
    tickers_failed INTEGER,
    error_detail TEXT
);

-- Per-ticker fetch outcome, so staleness is reportable per symbol rather than
-- only globally (§5: a failed fetch must degrade visibly).
CREATE TABLE IF NOT EXISTS fetch_status (
    ticker_id INTEGER PRIMARY KEY REFERENCES tickers(id) ON DELETE CASCADE,
    last_success_at TIMESTAMP,
    last_attempt_at TIMESTAMP,
    last_error TEXT,
    consecutive_failures INTEGER DEFAULT 0
);
