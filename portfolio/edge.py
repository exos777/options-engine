"""
Personal Trading Edge — what your own closed short options say.

Matches every sell-to-open with the buy-to-close, expiration or assignment
that ended it (first in, first out; per account and contract) and measures
the result by ticker, strategy and holding style.

Honest limits, surfaced in the UI:
  * Fidelity exports have no fill times, so holding period is in days and
    "same day" means opened and closed on the same date.
  * Conditions at entry (IV, VWAP, RSI) and max adverse excursion are not
    in the exports, so they are not reported.
  * Assigned puts count the option premium only. The gain or loss on the
    shares is a stock result, flagged separately, never netted in.
  * Buckets under MIN_SAMPLE trades are labelled "too few".

Pure functions only — no Streamlit, no database.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Iterable, Optional

from portfolio.fidelity_import import (
    ASSIGNED, BTC, BTO, EXPIRED, STC, STO, Fill, OptionSymbol,
)

MIN_SAMPLE = 20          # below this a bucket can't separate skill from luck
_FULL_TRUST = 60         # sample at which history gets its full say


@dataclass(frozen=True)
class RoundTrip:
    """One matched open → close of a short option."""
    account: str
    symbol: OptionSymbol
    contracts: int
    opened: date
    closed: date
    credit: float            # net $ received
    debit: float             # net $ paid to close (0 if expired/assigned)
    outcome: str             # "closed" / "expired" / "assigned"

    @property
    def ticker(self) -> str:
        return self.symbol.ticker

    @property
    def pnl(self) -> float:
        return self.credit - self.debit

    @property
    def same_day(self) -> bool:
        return self.outcome == "closed" and self.opened == self.closed

    @property
    def dte_at_open(self) -> int:
        return (self.symbol.expiration - self.opened).days

    @property
    def capital(self) -> float:
        """Cash that secured the put (strike × 100); 0 for calls."""
        if self.symbol.option_type == "put":
            return self.symbol.strike * 100 * self.contracts
        return 0.0

    @property
    def strategy(self) -> str:
        if self.symbol.option_type == "call":
            return "Covered call"
        return "Day-trade CSP" if self.same_day else "Wheel CSP"


@dataclass
class MatchResult:
    trips: list[RoundTrip] = field(default_factory=list)
    still_open: int = 0          # contracts opened, not yet closed
    unmatched_closes: int = 0    # contracts closed whose open predates the file
    long_option_fills: int = 0   # bought-to-open trades, out of scope


@dataclass(frozen=True)
class EdgeStats:
    label: str
    trades: int
    wins: int
    total_pnl: float
    avg_win: float
    avg_loss: float              # positive number
    profit_factor: Optional[float]   # None when there are no losses
    worst: float
    assigned: int
    capital: float

    @property
    def win_rate(self) -> float:
        return self.wins / self.trades if self.trades else 0.0

    @property
    def expectancy(self) -> float:
        return self.total_pnl / self.trades if self.trades else 0.0

    @property
    def breakeven_win_rate(self) -> Optional[float]:
        """Win rate needed to break even at this average win and loss."""
        total = self.avg_win + self.avg_loss
        return self.avg_loss / total if total > 0 and self.avg_loss > 0 else None

    @property
    def enough_data(self) -> bool:
        return self.trades >= MIN_SAMPLE


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

@dataclass
class _Lot:
    opened: date
    contracts: int
    credit_each: float


def match_round_trips(fills: Iterable[Fill]) -> MatchResult:
    """
    FIFO-match short options. *fills* must be oldest first. A close that
    is split over several opens yields one round trip per open lot, with
    cash shared by contract count.
    """
    result = MatchResult()
    lots: dict[tuple, deque[_Lot]] = defaultdict(deque)
    long: dict[tuple, int] = defaultdict(int)       # contracts you bought

    ordered = sorted(
        fills,
        # A lifecycle event always follows that day's trades.
        key=lambda f: (f.trade_date, f.action in (EXPIRED, ASSIGNED), f.seq),
    )
    for f in ordered:
        key = (f.account, f.symbol)
        if f.action in (BTO, STC):
            result.long_option_fills += 1
            long[key] += f.contracts if f.action == BTO else -f.contracts
            continue
        if f.action == STO:
            lots[key].append(_Lot(f.trade_date, f.contracts, f.amount / f.contracts))
            continue
        if f.action not in (BTC, EXPIRED, ASSIGNED):
            continue
        remaining = f.contracts
        debit_each = -f.amount / f.contracts if f.action == BTC else 0.0
        outcome = {BTC: "closed", EXPIRED: "expired", ASSIGNED: "assigned"}[f.action]
        queue = lots[key]
        while remaining > 0 and queue:
            lot = queue[0]
            n = min(remaining, lot.contracts)
            result.trips.append(RoundTrip(
                account=f.account, symbol=f.symbol, contracts=n,
                opened=lot.opened, closed=f.trade_date,
                credit=lot.credit_each * n, debit=debit_each * n,
                outcome=outcome,
            ))
            lot.contracts -= n
            remaining -= n
            if lot.contracts == 0:
                queue.popleft()
        if f.action == EXPIRED and long[key] > 0:
            used = min(remaining, long[key])        # a bought option expiring
            long[key] -= used
            remaining -= used
        result.unmatched_closes += remaining

    result.still_open = sum(lot.contracts for q in lots.values() for lot in q)
    return result


def group_trades(trips: Iterable[RoundTrip]) -> list[RoundTrip]:
    """
    Merge partial fills into trades: the same account, contract, open date,
    close date and outcome is ONE decision. Without this, an order filled
    in seven pieces would count as seven wins.
    """
    merged: dict[tuple, list[RoundTrip]] = defaultdict(list)
    for t in trips:
        merged[(t.account, t.symbol, t.opened, t.closed, t.outcome)].append(t)
    out = [
        RoundTrip(
            account=k[0], symbol=k[1], opened=k[2], closed=k[3], outcome=k[4],
            contracts=sum(t.contracts for t in ts),
            credit=sum(t.credit for t in ts),
            debit=sum(t.debit for t in ts),
        )
        for k, ts in merged.items()
    ]
    return sorted(out, key=lambda t: (t.closed, t.opened, t.ticker))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def summarize(label: str, trades: list[RoundTrip]) -> EdgeStats:
    wins = [t.pnl for t in trades if t.pnl > 0]
    losses = [-t.pnl for t in trades if t.pnl <= 0]
    gross_loss = sum(losses)
    return EdgeStats(
        label=label,
        trades=len(trades),
        wins=len(wins),
        total_pnl=sum(t.pnl for t in trades),
        avg_win=sum(wins) / len(wins) if wins else 0.0,
        avg_loss=gross_loss / len(losses) if losses else 0.0,
        profit_factor=sum(wins) / gross_loss if gross_loss > 0 else None,
        worst=min((t.pnl for t in trades), default=0.0),
        assigned=sum(1 for t in trades if t.outcome == "assigned"),
        capital=sum(t.capital for t in trades),
    )


def breakdown(
    trades: list[RoundTrip], by: Callable[[RoundTrip], str],
) -> list[EdgeStats]:
    """Stats per bucket, biggest total P&L first."""
    buckets: dict[str, list[RoundTrip]] = defaultdict(list)
    for t in trades:
        buckets[by(t)].append(t)
    return sorted(
        (summarize(k, v) for k, v in buckets.items()),
        key=lambda s: s.total_pnl, reverse=True,
    )


def dte_bucket(t: RoundTrip) -> str:
    d = t.dte_at_open
    if d <= 0:
        return "0 DTE"
    if d <= 2:
        return "1–2 DTE"
    if d <= 7:
        return "3–7 DTE"
    if d <= 14:
        return "8–14 DTE"
    return "15+ DTE"


def edge_scores(trades: list[RoundTrip], strategy: str) -> dict[str, float]:
    """
    0–100 per ticker for one strategy; 50 = no evidence either way.

    Built from the profit factor, then pulled toward 50 when the sample is
    small, so three lucky trades can't buy a high score.
    """
    out: dict[str, float] = {}
    for s in breakdown([t for t in trades if t.strategy == strategy], lambda t: t.ticker):
        if s.profit_factor is None:
            raw = 100.0 if s.wins else 50.0
        else:
            # PF 0 → 0, 1 → 50 (break-even), 3+ → 100
            pf = s.profit_factor
            raw = pf * 50.0 if pf <= 1 else min(100.0, 50.0 + (pf - 1) * 25.0)
        trust = min(1.0, s.trades / _FULL_TRUST)
        out[s.label] = 50.0 + (raw - 50.0) * trust
    return out
