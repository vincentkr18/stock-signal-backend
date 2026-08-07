"""§4.5 fundamental safety gate tests.

The gate exists to stop the failure mode §4.5 names: "a technically-perfect BUY
on a company burning cash with heavy leverage". The unknown-handling tests
matter most — a missing metric must never be mistaken for a clean bill of health.
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.config import thresholds as T
from app.services import safety_gate


def _healthy(**overrides) -> dict:
    base = {
        "avg_dollar_volume_30d": 500_000_000.0,
        "current_ratio": 1.5,
        "debt_to_equity": 0.5,
        "free_cash_flow": 1_000_000_000.0,
        "revenue_growth_yoy": 0.10,
        "market_cap": 100_000_000_000.0,
        "sector": "Technology",
    }
    base.update(overrides)
    return base


def test_healthy_company_passes():
    result = safety_gate.evaluate(_healthy(), price=150.0)
    assert result.passed is True
    assert result.failures == []


def test_illiquid_name_fails():
    """Thin names gap through stops — you must be able to exit."""
    result = safety_gate.evaluate(_healthy(avg_dollar_volume_30d=1_000_000.0), price=150.0)
    assert result.passed is False
    assert "dollar volume" in result.first_failure_reason


def test_weak_current_ratio_with_weak_cash_flow_fails():
    result = safety_gate.evaluate(
        _healthy(current_ratio=0.6, free_cash_flow=1_000_000.0,
                 revenue_growth_yoy=0.30),
        price=150.0,
    )
    assert result.passed is False
    assert "Current ratio 0.60" in result.all_failure_reasons


def test_strong_cash_flow_satisfies_current_ratio():
    """Deviation from the literal §4.5 rule, driven by live data.

    "current_ratio > 1.0" taken at face value excludes PG (0.68), ORLY (0.75)
    and V (0.98) — three of the soundest companies in the index. Efficient
    blue-chips run low working capital deliberately: they collect from customers
    faster than they pay suppliers. A low ratio means distress only when the
    company cannot generate cash, so strong FCF satisfies the gate.
    """
    result = safety_gate.evaluate(
        _healthy(current_ratio=0.68, free_cash_flow=13_300_000_000.0),  # PG
        price=150.0,
    )
    assert result.passed is True


def test_low_ratio_and_negative_cash_flow_still_fails():
    """The override must not become a loophole: a cash burner with a weak
    balance sheet is exactly what §4.5 exists to exclude."""
    result = safety_gate.evaluate(
        _healthy(current_ratio=0.5, free_cash_flow=-2_000_000_000.0,
                 revenue_growth_yoy=0.02),
        price=150.0,
    )
    assert result.passed is False
    assert "Current ratio" in result.all_failure_reasons


def test_high_leverage_fails():
    result = safety_gate.evaluate(_healthy(debt_to_equity=3.5), price=150.0)
    assert result.passed is False
    assert "Debt/equity 3.50" in result.all_failure_reasons


@pytest.mark.parametrize("sector", ["Financial Services", "Utilities"])
def test_leverage_waived_for_structural_sectors(sector):
    """§4.5 waives D/E for financials/utilities, where high leverage is
    structural — an industrial threshold would exclude the whole sector."""
    result = safety_gate.evaluate(
        _healthy(debt_to_equity=8.0, sector=sector), sector=sector, price=150.0
    )
    assert result.passed is True


def test_cash_burner_without_growth_fails():
    """The exact §4.5 failure mode: burning cash, not growing."""
    result = safety_gate.evaluate(
        _healthy(free_cash_flow=-500_000_000.0, revenue_growth_yoy=0.03), price=150.0
    )
    assert result.passed is False
    assert "Not self-funding" in result.all_failure_reasons


def test_cash_burner_with_high_growth_passes():
    """§4.5: FCF>0 **or** revenue growth >20% — burning cash while growing fast
    is deliberate investment, not distress."""
    result = safety_gate.evaluate(
        _healthy(free_cash_flow=-500_000_000.0, revenue_growth_yoy=0.45), price=150.0
    )
    assert result.passed is True


def test_penny_stock_fails_on_price():
    result = safety_gate.evaluate(_healthy(), price=2.50)
    assert result.passed is False
    assert "below $5" in result.all_failure_reasons


def test_microcap_fails():
    result = safety_gate.evaluate(_healthy(market_cap=500_000_000.0), price=50.0)
    assert result.passed is False
    assert "Market cap" in result.all_failure_reasons


# ---------------------------------------------------------------------------
# Unknown handling — a missing metric is not a pass
# ---------------------------------------------------------------------------

def test_no_metrics_fails_and_is_marked_unknown():
    result = safety_gate.evaluate(None)
    assert result.passed is False
    assert result.has_unknowns is True
    assert "No fundamental data" in result.first_failure_reason


def test_unknown_current_ratio_fails_but_flags_unknown():
    """We cannot claim a company can pay its bills without the data."""
    result = safety_gate.evaluate(_healthy(current_ratio=None), price=150.0)
    assert result.passed is False
    assert result.has_unknowns is True


def test_unknown_debt_is_not_disqualifying():
    """Genuinely debt-free companies sometimes report no D/E at all, so this
    one specifically must not fail on absence."""
    result = safety_gate.evaluate(_healthy(debt_to_equity=None), price=150.0)
    assert result.passed is True


def test_every_failure_names_its_gate():
    """§4.5: "Show which gate a near-miss failed" — an absent row is less
    informative than an excluded one with a reason."""
    result = safety_gate.evaluate(
        _healthy(current_ratio=0.5, market_cap=100_000_000.0), price=150.0
    )
    for failure in result.failures:
        assert failure.reason, f"gate {failure.name} failed without a reason"


def test_check_names_are_stable():
    result = safety_gate.evaluate(_healthy(), price=150.0)
    assert {c.name for c in result.checks} == {
        "liquidity", "current_ratio", "debt_to_equity", "self_funding", "size"
    }


# ---------------------------------------------------------------------------
# Earnings blackout (§4.4)
# ---------------------------------------------------------------------------

def test_earnings_blackout_fires_within_window():
    """§4.4: an earnings gap opens through any technical stop."""
    soon = (pd.Timestamp("2026-01-05") + pd.Timedelta(days=1)).date().isoformat()
    blackout, reason = safety_gate.in_earnings_blackout(
        {"next_earnings_date": soon}, today="2026-01-05"
    )
    assert blackout is True
    assert "Earnings in" in reason


def test_no_blackout_when_earnings_are_distant():
    blackout, reason = safety_gate.in_earnings_blackout(
        {"next_earnings_date": "2026-03-01"}, today="2026-01-05"
    )
    assert blackout is False and reason is None


def test_past_earnings_date_does_not_trigger():
    blackout, _ = safety_gate.in_earnings_blackout(
        {"next_earnings_date": "2025-01-01"}, today="2026-01-05"
    )
    assert blackout is False


def test_missing_earnings_date_does_not_block():
    assert safety_gate.in_earnings_blackout({})[0] is False
    assert safety_gate.in_earnings_blackout(None)[0] is False


def test_malformed_earnings_date_does_not_crash():
    assert safety_gate.in_earnings_blackout({"next_earnings_date": "not-a-date"})[0] is False
