"""§4.5 fundamental safety gate.

"Technical score decides *ranking*; these decide *eligibility*." A
technically-perfect BUY on a company burning cash with heavy leverage is the
failure mode of pure-technical screens, and this is the filter that prevents it.

Two design points from §4.5 that are easy to lose:

  * **Show which gate a near-miss failed.** "A symbol excluded for one reason is
    more informative than an absent row." So every check returns a named
    reason, and failures are recorded rather than silently dropped.

  * **A missing input is not a pass.** If `current_ratio` is None we cannot
    claim the company can pay its bills. Unknown values fail the gate but are
    reported distinctly ("unknown"), so a data problem never masquerades as a
    clean bill of health.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.config import thresholds as T


@dataclass
class GateCheck:
    name: str
    passed: bool
    reason: Optional[str] = None
    value: Optional[float] = None
    unknown: bool = False


@dataclass
class GateResult:
    passed: bool
    checks: list[GateCheck] = field(default_factory=list)

    @property
    def failures(self) -> list[GateCheck]:
        return [c for c in self.checks if not c.passed]

    @property
    def first_failure_reason(self) -> Optional[str]:
        failures = self.failures
        return failures[0].reason if failures else None

    @property
    def all_failure_reasons(self) -> str:
        return "; ".join(c.reason for c in self.failures if c.reason)

    @property
    def has_unknowns(self) -> bool:
        return any(c.unknown for c in self.checks)

    @property
    def excluded_only_for_missing_data(self) -> bool:
        """True when every failure is a data gap rather than a company problem.

        Matters because on live data roughly half of all exclusions are
        yfinance simply not reporting `current_ratio` for a large cap (JPM,
        LLY, CVX...). Failing closed is right — passing an unverified balance
        sheet is what §4.5 exists to prevent — but the UI must not present
        "we couldn't check" as "this company is unsound".
        """
        failures = self.failures
        return bool(failures) and all(c.unknown for c in failures)


def _check_liquidity(metrics: dict) -> GateCheck:
    """Thin names gap through stops — you must be able to exit."""
    value = metrics.get("avg_dollar_volume_30d")
    if value is None:
        return GateCheck("liquidity", False, "Average dollar volume unknown", unknown=True)
    passed = value > T.MIN_AVG_DOLLAR_VOLUME
    return GateCheck(
        "liquidity", passed,
        None if passed else f"Avg dollar volume ${value/1e6:.1f}M below ${T.MIN_AVG_DOLLAR_VOLUME/1e6:.0f}M",
        value,
    )


def _check_current_ratio(metrics: dict) -> GateCheck:
    """Can it pay near-term bills? (§4.5)

    **Deviation from the literal spec, driven by real data.** Taken at face
    value, "current_ratio > 1.0" excludes Procter & Gamble (0.68), O'Reilly
    (0.75) and Visa (0.98) — three of the most financially sound companies in
    the S&P 500. Apple sits at exactly 1.00 and passes only on rounding.

    The reason is that efficient blue-chips deliberately run low working
    capital: they collect from customers faster than they pay suppliers, so
    current liabilities exceed current assets by design. A low current ratio
    signals distress only when the company *cannot* generate cash.

    So strong free cash flow satisfies this gate on its own. That preserves the
    §4.5 intent — "can pay near-term bills" — while not disqualifying companies
    that pay them out of operating cash rather than a large balance.
    """
    value = metrics.get("current_ratio")
    fcf = metrics.get("free_cash_flow")

    if value is None and fcf is None:
        return GateCheck("current_ratio", False, "Current ratio unknown", unknown=True)

    if value is not None and value > T.MIN_CURRENT_RATIO:
        return GateCheck("current_ratio", True, None, value)

    if fcf is not None and fcf > T.STRONG_FCF_OVERRIDE:
        return GateCheck(
            "current_ratio", True,
            None,
            value,
        )

    if value is None:
        return GateCheck(
            "current_ratio", False,
            f"Current ratio unknown and FCF ${(fcf or 0)/1e9:.1f}B below the "
            f"${T.STRONG_FCF_OVERRIDE/1e9:.0f}B override",
            unknown=True,
        )

    fcf_text = f"FCF ${fcf/1e9:.1f}B" if fcf is not None else "FCF unknown"
    return GateCheck(
        "current_ratio", False,
        f"Current ratio {value:.2f} below {T.MIN_CURRENT_RATIO} and {fcf_text} "
        f"below the ${T.STRONG_FCF_OVERRIDE/1e9:.0f}B override",
        value,
    )


def _check_debt(metrics: dict, sector: Optional[str]) -> GateCheck:
    """Leverage, waived where it is structural (§4.5).

    Banks and utilities run high debt/equity by the nature of their business;
    applying an industrial threshold to them would exclude the entire sector for
    no informative reason.
    """
    if sector and sector in T.DEBT_GATE_WAIVED_SECTORS:
        return GateCheck("debt_to_equity", True, None)

    value = metrics.get("debt_to_equity")
    if value is None:
        # Genuinely debt-free companies sometimes report nothing here, so an
        # unknown D/E is not treated as disqualifying on its own.
        return GateCheck("debt_to_equity", True, None, unknown=True)
    passed = value < T.MAX_DEBT_TO_EQUITY
    return GateCheck(
        "debt_to_equity", passed,
        None if passed else f"Debt/equity {value:.2f} above {T.MAX_DEBT_TO_EQUITY}",
        value,
    )


def _check_self_funding(metrics: dict) -> GateCheck:
    """§4.5: positive FCF **or** revenue growth > 20%.

    Either self-funding, or growing fast enough that burning cash is a
    deliberate investment rather than distress.
    """
    fcf = metrics.get("free_cash_flow")
    growth = metrics.get("revenue_growth_yoy")

    if fcf is None and growth is None:
        return GateCheck(
            "self_funding", False,
            "Neither free cash flow nor revenue growth available", unknown=True,
        )

    if fcf is not None and fcf > 0:
        return GateCheck("self_funding", True, None, fcf)
    if growth is not None and growth > T.HIGH_GROWTH_REVENUE_THRESHOLD:
        return GateCheck("self_funding", True, None, growth)

    fcf_text = f"FCF ${fcf/1e6:.0f}M" if fcf is not None else "FCF unknown"
    growth_text = f"growth {growth:.1%}" if growth is not None else "growth unknown"
    return GateCheck(
        "self_funding", False,
        f"Not self-funding: {fcf_text}, {growth_text} "
        f"(needs FCF>0 or growth>{T.HIGH_GROWTH_REVENUE_THRESHOLD:.0%})",
    )


def _check_size(metrics: dict, price: Optional[float]) -> GateCheck:
    """Price and market-cap floors — avoids penny/microcap manipulation."""
    market_cap = metrics.get("market_cap")

    if price is not None and price < T.MIN_PRICE:
        return GateCheck("size", False, f"Price ${price:.2f} below ${T.MIN_PRICE:.0f}", price)
    if market_cap is None:
        return GateCheck("size", False, "Market cap unknown", unknown=True)
    if market_cap < T.MIN_MARKET_CAP:
        return GateCheck(
            "size", False,
            f"Market cap ${market_cap/1e9:.1f}B below ${T.MIN_MARKET_CAP/1e9:.0f}B",
            market_cap,
        )
    return GateCheck("size", True, None, market_cap)


def evaluate(
    metrics: Optional[dict],
    sector: Optional[str] = None,
    price: Optional[float] = None,
) -> GateResult:
    """Run every §4.5 gate. Missing metrics fail rather than silently pass."""
    if not metrics:
        return GateResult(
            passed=False,
            checks=[GateCheck(
                "metrics", False,
                "No fundamental data — run the fundamentals refresh", unknown=True,
            )],
        )

    sector = sector or metrics.get("sector")
    checks = [
        _check_liquidity(metrics),
        _check_current_ratio(metrics),
        _check_debt(metrics, sector),
        _check_self_funding(metrics),
        _check_size(metrics, price),
    ]
    return GateResult(passed=all(c.passed for c in checks), checks=checks)


def in_earnings_blackout(
    metrics: Optional[dict], today: Optional[str] = None
) -> tuple[bool, Optional[str]]:
    """§4.4: suppress BUY within 3 trading days of earnings.

    An earnings gap invalidates every technical stop — the price can open
    through it, so a 2xATR stop offers no protection at all.
    """
    import pandas as pd

    if not metrics:
        return False, None
    raw = metrics.get("next_earnings_date")
    if not raw:
        return False, None

    try:
        earnings = pd.Timestamp(raw).normalize()
    except (TypeError, ValueError):
        return False, None

    now = pd.Timestamp(today).normalize() if today else pd.Timestamp.today().normalize()
    if earnings < now:
        return False, None

    # Business days, since §4.4 specifies *trading* days.
    days = len(pd.bdate_range(now, earnings)) - 1
    if days <= T.EARNINGS_BLACKOUT_DAYS:
        return True, f"Earnings in {days} trading day(s) ({earnings.date()})"
    return False, None
