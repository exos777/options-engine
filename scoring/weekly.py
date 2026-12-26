"""
Weekly wheel picks — the best put to sell, or call to write, one or two
weeks out, for a ticker that would be fine to own (or already is).

Strike quality comes from the existing CSP / CC scorers; this module applies
the wheel's hard filters, prices everything at the BID, and states the
trade's terms in full. Pure functions only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

from scoring.cash_secured_put import score_cash_secured_puts
from scoring.covered_call import score_covered_calls
from strategies.models import (
    FilterParams, OptionContract, RegimeResult, RiskProfile, ScoredOption,
    Strategy, SupportResistanceLevel, TechnicalIndicators,
)

MIN_DTE, MAX_DTE = 5, 21
IDEAL_DTE = (7, 14)
MAX_SPREAD = 0.15
PUT_MAX_DELTA = 0.30
CALL_MAX_DELTA = 0.25       # keep upside on shares meant to be held


@dataclass
class WeeklyPick:
    ticker: str
    side: str                     # "put" / "call"
    price: float
    expiration: str
    dte: int
    strike: float
    bid: float
    ask: float
    delta: Optional[float]        # absolute
    otm_pct: float
    annualized: float             # on the bid
    basis: float                  # put: cost if assigned; call: exit price
    score: float
    near_level: bool

    @property
    def prob_otm(self) -> Optional[float]:
        return 1 - self.delta if self.delta is not None else None

    @property
    def max_risk(self) -> float:
        """Per contract: a put's loss if the stock goes to zero."""
        return self.basis * 100 if self.side == "put" else 0.0

    @property
    def buyback_at(self) -> float:
        return self.bid * 0.5


@dataclass
class WeeklyResult:
    pick: Optional[WeeklyPick] = None
    no_trade: str = ""


def pick_expiration(expirations, today: date) -> Optional[tuple[str, int]]:
    """First expiration 7–14 days out, else the nearest inside 5–21."""
    options = []
    for e in expirations:
        try:
            dte = (date.fromisoformat(e) - today).days
        except (TypeError, ValueError):
            continue
        if MIN_DTE <= dte <= MAX_DTE:
            options.append((not IDEAL_DTE[0] <= dte <= IDEAL_DTE[1], dte, e))
    if not options:
        return None
    _, dte, exp = min(options)
    return exp, dte


def best_weekly(
    ticker: str,
    side: str,
    chain: list[OptionContract],
    price: float,
    expiration: str,
    dte: int,
    indicators: TechnicalIndicators,
    regime: RegimeResult,
    supports: list[SupportResistanceLevel],
    resistances: list[SupportResistanceLevel],
    *,
    expected_move: float = 0.0,
    earnings_date: Optional[str] = None,
    cost_basis: Optional[float] = None,
) -> WeeklyResult:
    if earnings_date and earnings_date <= expiration:
        return WeeklyResult(no_trade=f"Earnings {earnings_date}, before expiration")
    if side == "put" and regime.trade_bias == "skip":
        return WeeklyResult(no_trade="Confirmed downtrend")

    is_put = side == "put"
    params = FilterParams(
        strategy=Strategy.CASH_SECURED_PUT if is_put else Strategy.COVERED_CALL,
        risk_profile=RiskProfile.BALANCED,
        max_delta=PUT_MAX_DELTA if is_put else CALL_MAX_DELTA,
        max_spread_pct=MAX_SPREAD,
        cost_basis=None if is_put else cost_basis,
    )
    score = score_cash_secured_puts if is_put else score_covered_calls
    scored: list[ScoredOption] = score(
        chain, price, dte, indicators, regime, supports, resistances, params,
        earnings_date=earnings_date, expected_move=expected_move,
    )
    for s in scored:                                     # best first
        c = s.contract
        otm = c.strike < price if is_put else c.strike > price
        if not otm or c.bid <= 0:
            continue
        if not is_put and cost_basis is not None and c.strike < cost_basis:
            continue
        capital = c.strike if is_put else price
        return WeeklyResult(pick=WeeklyPick(
            ticker=ticker, side=side, price=price, expiration=expiration,
            dte=dte, strike=c.strike, bid=c.bid, ask=c.ask,
            delta=abs(c.delta) if c.delta is not None else None,
            otm_pct=abs(price - c.strike) / price,
            annualized=c.bid / capital * 365 / dte,
            basis=c.strike - c.bid if is_put else c.strike + c.bid,
            score=s.score,
            near_level=s.near_support if is_put else s.near_resistance,
        ))
    return WeeklyResult(no_trade="No strike passes the filters")
