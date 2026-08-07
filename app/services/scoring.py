"""§4.3 confidence scoring.

This module is the correction that motivated the whole §4 rewrite. The original
spec blended SMA/RSI/MACD 40/30/30, which counted one piece of evidence three
times because all three derive from the same closing-price series (§4.0).

The formula here:

    raw        = sum of weights of fired rules in the signal's direction
    opposing   = sum of weights of fired rules in the opposite direction
    net        = max(0, raw - 0.5 * opposing)
    confidence = 100 * net / max_possible_weight_for_regime

then a diversity multiplier, then the regime cap.

Two subtleties that are easy to lose:

  * The denominator is the weight of rules **eligible and evaluable** in this
    regime — not always 1.0. In chop, crossover rules are suppressed, so the BUY
    denominator is 0.35. Normalizing against 1.0 there would make every chop
    signal look weak, when the honest reading is "of the evidence available,
    most agrees" — with the regime cap of 50 keeping it humble.

  * Rules with NULL inputs leave the denominator entirely. Counting an
    unevaluable rule as a miss would deflate confidence during warm-up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from app.config import thresholds as T
from app.services import rules as R


@dataclass
class Component:
    """One rule's contribution, persisted to signals.components as JSON (§3)."""

    rule: str
    direction: str
    weight: float
    value: int          # 1 fired, 0 evaluated but did not fire
    dimension: str

    def as_dict(self) -> dict:
        return {
            "rule": self.rule,
            "direction": self.direction,
            "weight": self.weight,
            "value": self.value,
            "dimension": self.dimension,
        }


@dataclass
class ScoreResult:
    direction: str                       # 'BUY' | 'SELL'
    confidence: float
    raw: float
    opposing: float
    net: float
    denominator: float
    dimensions: set[str] = field(default_factory=set)
    components: list[Component] = field(default_factory=list)
    capped_by_regime: bool = False

    @property
    def band(self) -> str:
        """§4.3: report a band, not false precision. A '73' implies a
        calibration this engine does not have."""
        if self.confidence >= T.CONFIDENCE_BAND_HIGH:
            return "HIGH"
        if self.confidence >= T.CONFIDENCE_BAND_MEDIUM:
            return "MEDIUM"
        return "LOW"

    @property
    def fired(self) -> list[Component]:
        return [c for c in self.components if c.value == 1]


def eligible_rules(regime: Optional[str], direction: str) -> dict[str, R.Rule]:
    """Rules permitted to fire in this regime (§4.1).

    In chop, crossover systems whipsaw, so only mean-reversion rules survive.
    An unknown regime (warm-up) permits nothing — firing on an unclassifiable
    bar is exactly the warm-up bug §3.1 warns about.
    """
    registry = R.BUY_RULES if direction == "BUY" else R.SELL_RULES
    if regime is None or pd.isna(regime):
        return {}
    if regime == T.REGIME_CHOP:
        return {k: v for k, v in registry.items() if k in T.CHOP_ELIGIBLE_RULES}
    return dict(registry)


def evaluate_rules(
    prev: pd.Series, cur: pd.Series, regime: Optional[str], direction: str
) -> list[Component]:
    """Run every eligible rule, dropping those that can't be evaluated.

    A rule returning None never appears in the output, so it affects neither
    the numerator nor the denominator (§4.3).
    """
    weights = T.BUY_WEIGHTS if direction == "BUY" else T.SELL_WEIGHTS
    out: list[Component] = []

    for name, fn in eligible_rules(regime, direction).items():
        result = fn(prev, cur)
        if result is None:
            continue
        out.append(
            Component(
                rule=name,
                direction=direction,
                weight=weights[name],
                value=1 if result else 0,
                dimension=T.RULE_DIMENSIONS[name],
            )
        )
    return out


def score(
    prev: pd.Series,
    cur: pd.Series,
    regime: Optional[str],
    direction: str,
) -> ScoreResult:
    """Compute confidence for one direction on one bar."""
    opposite = "SELL" if direction == "BUY" else "BUY"

    components = evaluate_rules(prev, cur, regime, direction)
    opposing_components = evaluate_rules(prev, cur, regime, opposite)

    raw = sum(c.weight for c in components if c.value == 1)
    opposing = sum(c.weight for c in opposing_components if c.value == 1)
    net = max(0.0, raw - T.OPPOSING_EVIDENCE_FACTOR * opposing)

    # Denominator: rules eligible AND evaluable in this regime (§4.3).
    denominator = sum(c.weight for c in components)

    if denominator <= 0:
        return ScoreResult(direction, 0.0, raw, opposing, net, 0.0, set(), components)

    confidence = 100.0 * net / denominator

    # Diversity adjustment (§4.3 correction 2): this is what stops correlated
    # indicators from inflating the score.
    fired_dimensions = {c.dimension for c in components if c.value == 1}
    if len(fired_dimensions) == 1:
        confidence *= T.SINGLE_DIMENSION_PENALTY
    elif len(fired_dimensions) >= T.MULTI_DIMENSION_MIN:
        confidence *= T.MULTI_DIMENSION_BONUS

    confidence = min(100.0, confidence)

    # Regime cap applies last (§4.3 correction 3).
    capped = False
    if regime == T.REGIME_CHOP and confidence > T.CONFIDENCE_CAP_CHOP:
        confidence, capped = T.CONFIDENCE_CAP_CHOP, True
    elif (
        regime == T.REGIME_BEAR
        and direction == "BUY"
        and confidence > T.CONFIDENCE_CAP_BEAR_BUY
    ):
        confidence, capped = T.CONFIDENCE_CAP_BEAR_BUY, True

    return ScoreResult(
        direction=direction,
        confidence=round(confidence, 1),
        raw=raw,
        opposing=opposing,
        net=net,
        denominator=denominator,
        dimensions=fired_dimensions,
        components=components,
        capped_by_regime=capped,
    )


def build_reason(result: ScoreResult) -> str:
    """Human-readable summary for signals.reason (§3)."""
    fired = result.fired
    if not fired:
        return "No rules fired"
    parts = [R.RULE_DESCRIPTIONS.get(c.rule, c.rule) for c in fired]
    reason = "; ".join(parts)
    if result.capped_by_regime:
        reason += " (confidence capped by regime)"
    return reason
