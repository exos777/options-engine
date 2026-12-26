"""
Opportunity score — one 0–100 number across seven factors, used to RANK
trades that already passed the hard filters. It never overrides a filter
and it is not a probability of profit.

A factor with no data is left out and the rest are re-weighted; `coverage`
says how much of the model was actually available, so a score built on
partial data is visible as such.

The weights are the starting point from the trader's platform spec. They
have not been validated against results yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

SCORE_VERSION = "v1"

FACTORS: dict[str, str] = {
    "technical": "Trend & technicals",
    "support": "Support & cushion",
    "premium": "Premium & volatility",
    "history": "Your own history",
    "market": "Market & sector",
    "delta": "Delta / chance OTM",
    "liquidity": "Liquidity",
}

DEFAULT_WEIGHTS: dict[str, float] = {
    "technical": 25, "support": 20, "premium": 15, "history": 15,
    "market": 10, "delta": 10, "liquidity": 5,
}

SEMIS = {
    "AMAT", "AMD", "ARM", "ASML", "AVGO", "INTC", "LRCX", "MRVL", "MU",
    "NVDA", "QCOM", "SMCI", "SMH", "SNDK", "TSM", "WDC",
}


@dataclass(frozen=True)
class OpportunityScore:
    score: float
    coverage: float                     # share of the weights that had data
    factors: dict[str, Optional[float]]


def combine(
    factors: dict[str, Optional[float]],
    weights: Optional[dict[str, float]] = None,
) -> OpportunityScore:
    weights = weights or DEFAULT_WEIGHTS
    total = sum(max(weights.get(k, 0), 0) for k in FACTORS)
    used = {
        k: max(0.0, min(100.0, float(factors[k])))
        for k in FACTORS if factors.get(k) is not None
    }
    weight = sum(max(weights.get(k, 0), 0) for k in used)
    score = (
        sum(v * max(weights.get(k, 0), 0) for k, v in used.items()) / weight
        if weight > 0 else 0.0
    )
    return OpportunityScore(
        score=score,
        coverage=weight / total if total > 0 else 0.0,
        factors={k: used.get(k) for k in FACTORS},
    )


def regime_factor(regime_label: str, downtrend: bool) -> float:
    """Daily-chart regime as a put seller sees it."""
    if downtrend:
        return 10.0
    return {
        "Near Support": 85.0, "Bullish": 80.0, "Neutral": 60.0,
        "Near Resistance": 45.0, "Overextended": 35.0, "Bearish": 20.0,
    }.get(regime_label, 50.0)


def support_factor(
    distance_pct: float, expected_move_pct: float, has_support: bool,
) -> float:
    """Cushion vs the expected move (70) plus a level in the way (30)."""
    cushion = (
        min(distance_pct / expected_move_pct, 1.5) / 1.5
        if expected_move_pct > 0 else 0.5
    )
    return 70.0 * max(cushion, 0.0) + (30.0 if has_support else 0.0)


def market_factor(ticker: str, changes: dict[str, float]) -> Optional[float]:
    """
    Today's move in the ticker's benchmark (SMH for semis, else QQQ),
    −2% → 0, flat → 60, +1.3% or better → 100. None without a quote.
    """
    bench = "SMH" if ticker in SEMIS and "SMH" in changes else "QQQ"
    change = changes.get(bench)
    if change is None:
        return None
    return max(0.0, min(100.0, 60.0 + change * 100 * 30.0))
