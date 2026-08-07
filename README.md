# Stock Signals — Backend

FastAPI service implementing the design in [`../stock-signals-app-requirements.md`](../stock-signals-app-requirements.md).
Section references below (§3, §4.1, …) point into that document.

## Status

**Backend complete** — every §11 build-order step except 3 (the Next.js UI).

| Step | Scope | State |
|---|---|---|
| 1 | SQLite schema + FastAPI skeleton + `/api/tickers` CRUD | Done |
| 2 | Price fetch (adjusted close) + indicators + `/prices`, `/rsi`, `/macd` | Done |
| 3 | Next.js shell | Not started |
| 4 | Extended indicators + `/volume`, `/trend`, `/risk` | Done |
| 5 | Signal engine (§4.1 regime, §4.3 scoring) + `/signals`, `/performance-summary` | Done |
| 6 | Backtest harness (§13) | Done |
| 7 | Holdings tracker (§4.6): live P/L, ATR trailing stop, time stop | Done |
| 8 | Watchlist (§4.7): BUY NOW / NEAR TARGET / WAIT / AVOID verdicts | Done |
| 9 | Fundamentals + §4.5 safety gate + §4.8 recommendations | Done |
| 10 | Portfolio risk (§4.9): concentration, beta, correlation, capital at risk | Done |
| 11 | Scheduled refresh (APScheduler) + `POST /api/refresh` | Done |

Step 3 (the UI) was deferred, following §11's own advice: "do 1, 2, 3, then jump
to 6 … so you learn early how weak SMA/RSI/MACD alone actually are on your
specific tickers." **Read the next section before building anything on top of
this engine.**

## What the backtest says (read this first)

Run on **real market data**: 10 years of daily bars (2016-08 → 2026-08) from
`yfinance`, ~2500 bars per ticker, 0.1% slippage, next-bar-open fills.

| Symbol | Trades | Win % | Profit factor | Strategy | SPY buy & hold | Delta |
|---|---|---|---|---|---|---|
| NVDA | 22 | 63.6 | 5.08 | **+548.5%** | +313.0% | **+235.6pp** |
| ORLY | 20 | 70.0 | 4.65 | +189.2% | +313.0% | −123.8pp |
| MSFT | 20 | 60.0 | 2.77 | +98.7% | +313.0% | −214.3pp |
| META | 21 | 52.4 | 2.40 | +89.9% | +313.0% | −223.1pp |
| AMD | 15 | 33.3 | 2.35 | +70.1% | +313.0% | −242.9pp |
| AAPL | 25 | 44.0 | 1.78 | +61.5% | +313.0% | −251.4pp |
| V | 21 | 57.1 | 2.24 | +55.0% | +313.0% | −258.0pp |
| TSLA | 23 | 39.1 | 2.70 | +15.9% | +313.0% | −297.1pp |
| PG | 22 | 54.5 | 1.38 | +9.5% | +313.0% | −303.5pp |

**It beat buy-and-hold on 1 of 9 tickers.** Median strategy return 70% against
a median SPY return of 313%.

### The mechanism

The rules are not bad. Every profit factor is above 1.0, win rates run 33–70%,
and on AAPL the average win is **+14.4% against an average loss of −6.3%** —
losses are being cut and winners allowed to run, exactly as §4.6 intends.

The problem is **time in market: ~50%**. Across AAPL, MSFT and ORLY the engine
holds a position roughly half of the elapsed days. In a decade where the index
tripled, sitting in cash for half of it forfeits far more than the per-trade
edge earns back. NVDA is the exception only because it rose ~10x — being long
any large fraction of that beats the index.

This is what §13 was built to surface, and it is the honest reading: as a
timing system for large-cap US equities in a bull decade, **this engine
underperforms doing nothing.** §14's framing — decision-support tool, not a
prediction engine — now has evidence behind it rather than being a disclaimer.

### Per-rule attribution (AAPL, base rate 44%)

| Rule | Trades | Win % | vs base |
|---|---|---|---|
| `macd_cross` | 13 | 53.8 | +9.8 |
| `volume_confirm` | 10 | 50.0 | +6.0 |
| `trend_regime` | 22 | 45.5 | +1.5 |
| `rsi_recovery` | 3 | 0.0 | −44.0 |
| `bb_squeeze_break` | 2 | 0.0 | −44.0 |
| `stoch_cross` | 1 | 0.0 | −44.0 |

§13 predicted "at least one of the original three to disappoint" — `rsi_recovery`
went 0-for-3. But note the sample sizes: the three underperformers fired 1–3
times in ten years. That is not enough to drop a rule on, and treating it as a
verdict would be the overfitting §13 warns about. The honest conclusion is that
those rules are *too rare to evaluate*, which is itself a finding.

## The 2000–2010 test (this changes the conclusion)

Everything above comes from a bull decade, where any timing system trails the
index by construction. So the same engine was replayed over **2000-01-01 →
2010-12-31** — a window containing both the dot-com crash and 2008. Same rules,
same thresholds, same 0.1% slippage and next-bar-open fills. Nothing was tuned.

| Symbol | Trades | Win % | PF | Strategy | SPY buy & hold | Delta | Strat max DD | SPY max DD |
|---|---|---|---|---|---|---|---|---|
| AAPL | 16 | 75.0 | 8.78 | **+1314.9%** | +4.8% | **+1310.1pp** | −57.5% | −55.2% |
| AMD | 23 | 39.1 | 3.24 | **+395.6%** | +4.8% | **+390.9pp** | −46.3% | −55.2% |
| AMZN | 21 | 47.6 | 2.39 | **+158.7%** | +4.8% | **+153.9pp** | −40.4% | −55.2% |
| PG | 18 | 61.1 | 2.31 | **+43.6%** | +4.8% | **+38.8pp** | −14.4% | −55.2% |
| NVDA | 24 | 37.5 | 1.83 | **+32.8%** | +4.8% | **+28.0pp** | −72.1% | −55.2% |
| ORCL | 19 | 52.6 | 1.16 | −3.1% | +4.8% | −7.9pp | −41.6% | −55.2% |
| JNJ | 22 | 40.9 | 0.53 | −32.1% | +4.8% | −36.9pp | −32.1% | −55.2% |
| MSFT | 25 | 36.0 | 0.57 | −43.9% | +4.8% | −48.7pp | −60.9% | −55.2% |
| SPY | 22 | 68.2 | 3.21 | **+68.4%** | — | — | −13.5% | −55.2% |

**It beat buy-and-hold on 5 of 8 tickers** — against 1 of 9 in the bull decade.
Run on SPY itself, the engine returned **+68.4% with a −13.5% max drawdown**
while holding the index returned **+4.8% with a −55.2% drawdown**. Same rules
that lose to buy-and-hold in a rising market turn a lost decade into a gain.

### Why: the mechanism inverts

The bull-decade finding was "time in market ~50%, so sitting in cash forfeits
more than the edge earns." That is the *same* mechanism here — it just points
the other way. When the index ends a decade flat, being out of the market half
the time is not a cost, it is the entire product. The drawdown column is the
clearest read: on SPY the engine cut peak-to-trough loss by **41 points**.

So the two results are not in conflict, and neither is the "real" answer. They
are one finding: **this engine trades index exposure for drawdown protection.**
That is a bad trade in a bull market and a good one in a flat or falling one,
and nothing in the backtest tells you which you are about to get.

### Does the §4.1 regime filter earn its keep?

This was the actual question, and the answer is yes — but not in the way the
headline numbers suggest.

| Window | Bars in bear+chop | Trades taken in bear+chop |
|---|---|---|
| 2000–2010 | **61.4%** | **13.7%** (26 of 190) |
| 2015–2025 | 54.5% | 7.7% (18 of 235) |

In the crash decade the market spent **61% of its bars in bear or chop**, and
the filter still routed **86% of trades into bull regimes**. It is not merely
labelling conditions; it is actively refusing to trade in most of them. That
suppression is what produced the −13.5% drawdown on SPY.

Where it is weakest is the same place both windows agree on: chop win rates are
unstable (60.0% over 15 trades in 2000–2010, 25.0% over 12 trades in
2015–2025). Those samples are far too small to distinguish skill from noise —
§13's own standard is 20+ trades — so the honest statement is that the
bull/bear gating is doing real work while the chop carve-out remains unproven.

### What this does not license

The 2000–2010 numbers are **not** evidence the engine is good, for three
reasons worth stating plainly:

1. **Survivorship.** AAPL, AMZN and NVDA are backtested here *because they
   survived and compounded*. AAPL's +1314.9% is a fact about AAPL 2000–2010 far
   more than a fact about these rules.
2. **The window was chosen because it contains crashes.** Picking a period to
   flatter a strategy is the selection bias §13 exists to prevent — the result
   is only meaningful *alongside* the bull-decade table, never instead of it.
3. **Nothing was re-tuned, which is the point.** Had thresholds been fitted to
   this window it would prove nothing at all. The value of the run is precisely
   that it used the existing configuration untouched.

The combined reading across both windows: the rules have a genuine, modest
per-trade edge, and the regime filter converts that into drawdown protection
paid for with upside. §14's "decision-support tool, not a prediction engine"
still holds.

## Setup

```bash
cd backend
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash; use .venv\Scripts\activate on cmd/PowerShell
pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --reload --port 8000
```

The database is created and seeded with the §3.1 watchlist on first boot.
Interactive API docs: <http://localhost:8000/docs>

Fetch history for a symbol (yfinance, needs network). `refresh` also
regenerates signals, so prices and signals never drift apart:

```bash
curl -X POST http://localhost:8000/api/tickers/AAPL/refresh
curl "http://localhost:8000/api/tickers/AAPL/prices?range=1y"
curl "http://localhost:8000/api/tickers/AAPL/signals?range=1y"
curl "http://localhost:8000/api/tickers/AAPL/risk?portfolio_value=100000"
curl "http://localhost:8000/api/tickers/AAPL/performance-summary"
```

To re-run the rules after changing a threshold in `config/thresholds.py` —
no re-download needed, since the prices haven't changed:

```bash
curl -X POST http://localhost:8000/api/tickers/AAPL/signals/regenerate
```

Measure whether any of it works (§13):

```bash
curl "http://localhost:8000/api/backtest/AAPL"                # vs buy-and-hold SPY
curl "http://localhost:8000/api/backtest/AAPL/split"          # tuned vs untouched period
curl "http://localhost:8000/api/backtest/AAPL/sweep"          # confidence floor trade-off
```

Track SPY before backtesting anything else — it is the benchmark, and without
it the comparison §13 calls "the one that matters most" is silently skipped.

Holdings (§4.6) and watchlist (§4.7):

```bash
curl -X POST http://localhost:8000/api/holdings \
  -d '{"symbol":"AAPL","buy_date":"2025-01-02","buy_price":240,"shares":10}' \
  -H 'Content-Type: application/json'
curl http://localhost:8000/api/holdings        # live P/L + trailing stop + signal
curl -X POST http://localhost:8000/api/holdings/1/close \
  -d '{"sell_date":"2025-06-02","sell_price":270}' -H 'Content-Type: application/json'

curl -X POST http://localhost:8000/api/watchlist \
  -d '{"symbol":"NVDA","target_price":160}' -H 'Content-Type: application/json'
curl http://localhost:8000/api/watchlist       # verdict + named blocker
```

Portfolio risk (§4.9) and the refresh job (§11 step 11):

```bash
curl http://localhost:8000/api/portfolio/risk   # concentration, beta, correlation
curl -X POST "http://localhost:8000/api/refresh?wait=true"
curl http://localhost:8000/api/refresh/status
```

`SIGNALS_DB_PATH` overrides the DB location (defaults to `backend/data/signals.db`).
`SIGNALS_SCHEDULER=1` enables the background refresh — **off by default**, since
it makes network calls and must never start during a test run or a bare import.

## Test

```bash
python -m pytest          # 344 tests, no network required (fetches are stubbed)
```

## Layout

```
app/
  main.py                  # app entry, /api/health, /api/refresh/status
  config/thresholds.py     # every tunable number (§12) — nothing hard-codes a literal
  db/
    schema.sql             # §3 schema, idempotent
    database.py            # connections, init, §3.1 seed
  models/schemas.py        # Pydantic responses; StaleAware base enforces §5
  services/
    indicators.py          # §10.1 wrapper — one function per indicator
    data_fetch.py          # sole yfinance boundary
    risk.py                # §4.4 stops/targets/sizing, drawdown, volatility
    rules.py               # §4.2 trigger rules (7 BUY, 6 SELL)
    scoring.py             # §4.3 confidence — the correction to the 40/30/30 blend
    signal_engine.py       # orchestration, overrides, persistence, performance
    backtest.py            # §13 harness, metrics, benchmark, attribution, sweep
    holdings.py            # §4.6 live P/L, trailing stop, time stop
    watchlist.py           # §4.7 verdicts + named blockers
    fundamentals.py        # yfinance -> metrics table
    safety_gate.py         # §4.5 eligibility gate, per-check reasons
    recommendations.py     # §4.8 percentile ranking + sector cap
    universe.py            # S&P 500 constituent list
    portfolio_risk.py      # §4.9 concentration, beta, correlation, capital at risk
    scheduler.py           # APScheduler refresh + refresh_log
  api/
    deps.py                # DB dependency, range validation
    tickers.py             # all §5 ticker endpoints
    backtest.py            # /api/backtest/{symbol}, /split, /sweep
    portfolio.py           # /api/holdings, /api/watchlist
    recommendations.py     # /api/recommendations, /metrics, /universe
tests/                     # 344 tests
```

## Design decisions worth knowing

**Derived results are cached for 6h, invalidated by data version — not by
time alone.** `prepare_features()` runs an expanding percentile rank over full
history, so once real history was loaded (~11.5k bars/ticker) `/api/holdings`
took 4.2s and `/api/portfolio/risk` 4.9s to return numbers that had not changed
since the last refresh. Both are now ~10ms warm.

A pure TTL would break §5: new prices can land one second after a value is
cached, and a 6-hour entry would then be wrong for 5h59m. So `cache.py` also
carries a **data version**, bumped inside `store_prices()` — the one chokepoint
every write path goes through (manual refresh, scheduler, indicator recompute).
Any refresh invalidates every dependent entry immediately, so a cached response
cannot outlive the data it was computed from. A result computed *while* a
refresh lands is served to its caller but never stored.

`compute()` runs outside the cache lock deliberately: holding it across a
multi-second pandas call would serialize every request in the process. Two
simultaneous misses may both compute, which wastes work but cannot disagree.

`tests/conftest.py` resets the cache around every test — it is process-wide and
keyed by `ticker_id`, while each test gets a fresh temp DB that renumbers from
1, so without the reset one test would read another's frame.

**Indicators are hand-written on pandas rather than delegating to `ta`.**
§10.1 recommends a library, and the wrapper boundary it asks for is still
here — but implementing the math directly keeps it inspectable and testable
against Wilder's published reference values, which is what caught the bug
below. Swapping in `ta` later means changing one module.

**Wilder's smoothing is seeded with a simple mean, not `ewm(adjust=False)`.**
This is exactly the silent bug §10.1 warns about. `ewm(alpha=1/n, adjust=False)`
seeds the recursion from the *first observation* instead of the mean of the
first `n`, which permanently under-weights the early window. On Wilder's
reference series it returns RSI 50.7 where the correct value is 70.46 — a
neutral reading where the true one is near overbought. `test_rsi_matches_wilder_reference`
pins the published sequence so a regression can't slip through.

**High and low are scaled by the adjustment ratio.** Using `adj_close` for
trend indicators but raw high/low for range indicators (ATR, ADX, Stochastic)
would measure post-split prices against pre-split ranges.
`test_split_does_not_fabricate_a_crash` asserts no SMA20 bar-over-bar jump
exceeds 10% across a synthetic 2:1 split.

**Warm-up bars persist as SQL NULL, never 0.0.** §4.3 excludes NULL inputs from
scoring; a 0.0 RSI would instead read as maximally oversold and fire a rule.

**A failed fetch never writes.** `refresh_symbol()` records the error and
returns without touching `price_history`, so prior data survives and reads as
stale. `test_failed_fetch_preserves_existing_data` asserts the stored series is
byte-identical after a failed refresh.

**Deleting SPY hides it instead.** It is the §4.8 relative-strength benchmark
and the §13 buy-and-hold baseline, so removing it would silently break both.

**Rules return three states, not two.** `True` fired, `False` evaluated and
didn't, `None` couldn't be evaluated. §4.3 requires NULL-input rules to leave
the confidence denominator entirely — a rule that *couldn't* be checked is not
a rule that disagreed. Collapsing `None` into `False` would silently deflate
confidence throughout the 250-bar warm-up.

**Derived features use expanding windows, never full-series statistics.**
`bb_squeezed` is a percentile rank of Bollinger width; computing it with
`width.quantile(0.20)` over the whole series would leak future volatility into
every early bar. `test_features_do_not_look_ahead` asserts that features
computed on a truncated series match the full-series values bar for bar, and
`test_signals_do_not_change_when_future_data_arrives` asserts the same at the
signal level. §13 calls lookahead "the most common and most flattering bug in
homemade backtests" — an engine that peeks produces excellent backtests and
loses money live.

**A hard override is an event, not a daily state.** Found while running the
engine on a synthetic multi-regime series: the §4.2 ">8% below the trailing
20-day high in a bear regime" condition stays true for weeks in a sustained
decline, and the first implementation emitted a SELL on every one of those
bars — 29 signals for what were really 4 exits. §4.6 says "breach = hard
SELL", singular. Overrides are now suppressed while the condition remains
continuously true.

**One signal per bar.** When BUY and SELL both clear the threshold, the
stronger wins. Emitting both would be incoherent advice.

**Backtest fills use the next bar's open, never the signal bar's close.**
§13 rule 2 — you cannot trade a close you have not seen yet, and entering at
it is the single most flattering bug available in a backtest. A signal on the
final bar produces no trade at all rather than a synthesized one.

**Slippage always hurts.** Buys fill higher, sells fill lower, and the
buy-and-hold benchmark pays it too — otherwise the comparison is rigged by
costs the benchmark never incurs.

**An undefined profit factor is reported as `null`, not `inf`.** A run with no
losing trades has no meaningful ratio; `inf` is not JSON-serializable and a
large sentinel would read as a real measurement. It emits a warning saying the
undefined value almost always means too few trades rather than a flawless
strategy.

**Open positions are excluded from statistics.** Counting an unclosed trade's
paper gain would flatter the run; it is reported as a warning instead.

**The trailing stop ratchets and a breach overrides the rules.** §4.6 is
explicit that the *action* comes from the trailing ATR stop, not raw P/L, so
winners can run. Because the stop is `max(closes since buy) − 2×ATR`, it can
never fall — a stop that follows price down is a rationalization, not a stop.
When it breaches, the holding reports SELL at confidence 100 regardless of what
the composite rules say. This is also the first place `check_sell_overrides()`
is called with a real `buy_price`, so §4.2's stop-loss rule finally fires.

**A SELL at +12% and a SELL at −3% do not read the same.** §4.6 asks for the
P/L to be paired with the signal, so each holding carries a `context` sentence
naming it a profit-take or a loss-cut. Same signal, materially different
decision.

**Capital at risk excludes already-breached positions.** Their loss is realized
on exit, not still at risk; counting both would double-count.

**AVOID requires a magnitude, not just a label.** §4.7 says AVOID when the
regime is bear and price is below SMA200 — but taken literally, a close 0.2%
under a flat SMA200 blacklists any ticker drifting sideways across its own
average. Found while running the engine: a flat oscillating series drew
"AVOID — bear regime below SMA200" on a 1.4% wobble. AVOID now needs price
≥ 2% below (`MEANINGFULLY_BELOW_SMA200_PCT`), and the blocker states the actual
gap ("price 31.5% below SMA200") rather than restating the rule.

**The §4.5 current-ratio gate deviates from the literal spec, on evidence.**
Taken at face value, `current_ratio > 1.0` excludes Procter & Gamble (0.68),
O'Reilly (0.75) and Visa (0.98) — three of the soundest businesses in the index.
Apple sits at exactly 1.00 and passes only on rounding. Efficient blue-chips run
low working capital deliberately: they collect from customers faster than they
pay suppliers, so current liabilities exceed current assets by design. A low
ratio signals distress only when the company cannot generate cash — so strong
free cash flow (`STRONG_FCF_OVERRIDE`, $1B) now satisfies this gate on its own.
That preserves the §4.5 intent ("can pay near-term bills") without blacklisting
companies that pay them out of operating cash. A cash burner with a weak balance
sheet still fails, and there is a test asserting the override is not a loophole.

**yfinance reports `debtToEquity` as a percentage, not a ratio.** AAPL comes back
as 78.445, meaning 0.78x. Comparing that raw against the §4.5 threshold of 2.0
would have failed every company carrying any debt at all. It is divided by 100
on ingest; NVDA's 0.07 and AAPL's 0.78 confirm the units are right.

**Drawdown resilience is ranked on the raw value, not the negated one.**
Drawdowns are already negative (−0.05 shallow, −0.70 deep), and ranking is
"higher is better", so the raw number *is* the resilience measure. Negating it —
the intuitive move for an "inverse" component — ranks the deepest drawdown best.
This shipped broken and was caught by a two-line test.

**Percentile ranks are rescaled to a true 0..1.** `rank(pct=True)` maps the
lowest value to `1/n`, not 0, so in a two-symbol universe the loser scored
exactly 0.5 and collided with the median fill used for missing data — making
"worst measured" indistinguishable from "not measured".

**Capital at risk counts breached positions at full value.** This was found by
running §4.9 on a real 5-position portfolio: it reported **$46 at risk on a
$160,919 portfolio — 0.0%** — while holding 97% tech at a portfolio beta of 2.12.

The cause: the trailing stop is `max(close since buy) − 2×ATR`, so a broad
pullback puts *every* holding through its stop at once. The first implementation
excluded breached positions on the reasoning that their loss is already
realized. That made the metric read minimum risk at the exact moment risk was
highest — the worst possible direction for a risk number to fail in.

A position through its stop is not safe; its exit is triggered and its remaining
downside is unbounded until it is actually sold. The same portfolio now reports:

```
capital at risk: $155,825 (96.8%)
[capital_at_risk]  96.8% of the portfolio is at risk if every stop hits
[stops_breached]   4 positions already through their trailing stop (NVDA, AMD, AVGO, MSFT)
[sector_concentration] Technology is 97% of the portfolio
[largest_position] AMD is 61% of the portfolio
```

**Missing betas normalize by covered value, not total.** Dividing weighted beta
by total portfolio value would drag the result toward zero whenever data is
missing, making a portfolio look *less* market-exposed because of a data gap.
Coverage is reported alongside so a beta over 40% of the portfolio is not
mistaken for one over all of it.

**Positions with no sector are grouped as "Unknown", never dropped.** Dropping
them would understate concentration.

**The scheduler is opt-in and never overlaps.** It makes network calls, so it
starts only under `SIGNALS_SCHEDULER=1`. A non-blocking lock makes a second
trigger a no-op rather than doubling the request rate against a rate-limited
provider, and every run writes a `refresh_log` row so `/api/refresh/status` can
report what happened instead of implying success by silence (§5).

## What the engine actually does on chop

Worth knowing before you read the output as broken: on a 900-bar synthetic
series with 154 chop bars, **zero signals fired in chop**. One mean-reversion
rule fired alone, scored 20 after the single-dimension penalty, and fell below
the 30-point reporting floor. That is §4.1 working — chop is where crossover
systems whipsaw, and the filter's job there is to stay quiet.

## Not yet true

- The backtest above covers **9 large-cap US tickers over one decade** — a
  decade that happened to be a sustained bull market. The result may differ in a
  flat or falling regime, which is precisely the case the engine is designed
  for. Worth re-running over 2000–2010 before concluding anything general.
- **Roughly half of all §4.5 exclusions are missing data, not company quality.**
  On a live 42-name universe, 6 of 12 exclusions were `current_ratio unknown`
  (JPM, LLY, CVX, MRK, BAC, MCD) — yfinance simply does not report the field for
  many large caps. The gate fails closed, which is correct, but those rows carry
  `excluded_for_missing_data: true` so the UI never presents "we couldn't check"
  as "this company is unsound". A second fundamentals source would fix it.
- Fundamentals refresh is sequential and rate-limited; `/api/universe/refresh`
  is capped and runs in the background. A 500-symbol refresh takes many minutes.
- The S&P universe list is **current constituents only**. Universe-level
  recommendation backtests would need a point-in-time list or survivorship bias
  inflates the results (§13). Single-ticker backtests are unaffected.
- The backtest still doesn't exercise the §4.6 trailing stop: `run_backtest()`
  exits on signals, not on the holding-aware stop, so its results understate
  what the app would actually tell you to do.
- Universe-level backtests would need delisted S&P constituents to avoid
  survivorship bias (§13). Single-ticker replay doesn't, which is why it is what
  exists so far.
- The scheduler is **opt-in** (`SIGNALS_SCHEDULER=1`). It has to be, because it
  makes network calls — a scheduler that started on import would fire during
  every test run. With it off, only manual refresh populates
  `/api/refresh/status`.
- Thresholds in `config/thresholds.py` are conventional defaults, **not tuned**.
  `MIN_SIGNAL_CONFIDENCE = 30` in `signal_engine.py` is a judgment call not
  specified in the doc. The sweep endpoint can now inform it — but see the
  warning above about picking the peak.

## Suggested next step

Every §11 build-order step is now done, including step 3 — the UI lives in
[`../frontend`](../frontend). What remains is not more surface area.

1. **Make the backtest exercise the trailing stop.** `run_backtest()` still
   exits on signals rather than on the §4.6 holding-aware stop, so its results
   understate what the app actually tells you to do. Until that closes, the
   backtest is measuring a slightly different strategy than the dashboard.

2. **A second fundamentals source.** Half of all §4.5 exclusions are yfinance
   not reporting `current_ratio`, not company quality.

3. **Give the chop carve-out enough trades to judge.** Both backtest windows
   agree the bull/bear gating works and both leave chop unresolved — 15 and 12
   trades, with win rates that disagree by 35 points. Widening the ticker set
   (not the date range) is the way to get that sample above §13's threshold of
   20 without re-picking a flattering window.

Adding more indicators is still not on this list, and the backtest is why.
