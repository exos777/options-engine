"""
What you are short, and which shares are free to write calls on, account by
account. Orders are placed per account, so nothing here is netted across
them: 60 shares in each of two accounts can't back one call.

Pure functions only — no Streamlit, no database.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Iterable, Optional

from portfolio.fidelity_import import BTC, STO, Fill, Holding, OptionSymbol

_CLOSE = time(16, 0)


@dataclass(frozen=True)
class ShortOption:
    account: str
    option: OptionSymbol
    contracts: int
    credit: float                 # per share when sold; 0 when not in the file
    share_cost: Optional[float]   # average cost of the shares in this account

    @property
    def assignment_value(self) -> float:
        """Dollars that change hands if every contract is assigned."""
        return self.option.strike * 100 * self.contracts

    @property
    def label(self) -> str:
        o = self.option
        return (
            f"{o.ticker} ${o.strike:g} {o.option_type} · {o.expiration:%a %b %d} · "
            f"{self.contracts} contract{'s' if self.contracts != 1 else ''} · "
            f"{self.account} · ${self.assignment_value:,.0f}"
        )


def _share_costs(holdings: list[Holding]) -> dict[tuple[str, str], Optional[float]]:
    """(account, ticker) → average cost, None if any lot has no cost."""
    lots: dict[tuple[str, str], list[Holding]] = defaultdict(list)
    for h in holdings:
        if h.option is None and not h.is_cash and h.quantity > 0:
            lots[(h.account, h.ticker)].append(h)
    return {
        key: (
            sum(h.avg_cost * h.quantity for h in rows) / sum(h.quantity for h in rows)
            if all(h.avg_cost > 0 for h in rows) else None
        )
        for key, rows in lots.items()
    }


def short_options(
    holdings: Iterable[Holding], exclude_accounts: Iterable[str] = (),
) -> list[ShortOption]:
    """Every short option, largest assignment value first."""
    skip = set(exclude_accounts)
    rows = [h for h in holdings if h.account not in skip]
    costs = _share_costs(rows)
    grouped: dict[tuple[str, OptionSymbol], list[Holding]] = defaultdict(list)
    for h in rows:
        if h.option is not None and h.quantity < 0:
            grouped[(h.account, h.option)].append(h)      # margin and cash rows
    out = []
    for (account, option), parts in grouped.items():
        n = sum(-h.quantity for h in parts)
        known = all(h.avg_cost > 0 for h in parts)
        out.append(ShortOption(
            account=account, option=option, contracts=int(n),
            credit=sum(h.avg_cost * -h.quantity for h in parts) / n if known else 0.0,
            share_cost=costs.get((account, option.ticker)),
        ))
    out.sort(key=lambda s: (-s.assignment_value, s.option.expiration, s.account))
    return out


def trading_week(now: datetime) -> tuple[date, date]:
    """
    (first, last) expiration that counts as "this week", in New York time.
    From Friday's close through the weekend, that is the coming week.
    """
    day = now.date()
    if now.weekday() < 5 and now.time() >= _CLOSE:
        day += timedelta(days=1)          # today's options are done
    if day.weekday() >= 5:
        day += timedelta(days=7 - day.weekday())
    return day, day + timedelta(days=4 - day.weekday())


def expiring(shorts: list[ShortOption], first: date, last: date) -> list[ShortOption]:
    return [s for s in shorts if first <= s.option.expiration <= last]


@dataclass
class CallRoom:
    """Shares of one ticker that calls can be written on."""
    ticker: str
    free: int = 0                 # 100-share lots with no call on them now
    freeing: int = 0              # lots whose call expires by the cutoff
    cost: Optional[float] = None  # highest average cost among the accounts used
    cost_known: bool = True
    accounts: tuple[str, ...] = ()


def call_room(
    holdings: Iterable[Holding], through: Optional[date] = None,
    exclude_accounts: Iterable[str] = (),
) -> dict[str, CallRoom]:
    """
    ticker → lots available, counted inside each account. With *through*,
    calls expiring by that date count as gone. The cost used for
    the never-sell-below-basis rule is the highest of the accounts involved,
    so one strike is safe in all of them.
    """
    skip = set(exclude_accounts)
    rows = [h for h in holdings if h.account not in skip and not h.is_cash]
    costs = _share_costs(rows)
    shares: dict[tuple[str, str], float] = defaultdict(float)
    calls: dict[tuple[str, str], int] = defaultdict(int)
    ending: dict[tuple[str, str], int] = defaultdict(int)
    for h in rows:
        key = (h.account, h.ticker)
        if h.option is None:
            shares[key] += h.quantity
        elif h.quantity < 0 and h.option.option_type == "call":
            calls[key] += int(-h.quantity)
            if through is not None and h.option.expiration <= through:
                ending[key] += int(-h.quantity)
    out: dict[str, CallRoom] = {}
    for (account, ticker), n in shares.items():
        if is_fund(ticker):
            continue
        key = (account, ticker)
        lots = int(n // 100)
        free = max(lots - calls[key], 0)
        after = max(lots - (calls[key] - ending[key]), 0)
        if after == 0:
            continue
        room = out.setdefault(ticker, CallRoom(ticker))
        room.free += free
        room.freeing += after - free
        room.accounts += (f"{account} ({after})",)
        cost = costs[key]
        if cost is None:
            room.cost_known = False
        elif room.cost is None or cost > room.cost:
            room.cost = cost
    for room in out.values():
        if not room.cost_known:
            room.cost = None
    return out


def is_fund(ticker: str) -> bool:
    """Mutual funds (FXAIX) and 529 portfolios have no options."""
    return (len(ticker) == 5 and ticker.endswith("X")) or len(ticker) > 5


def last_sold(fills: list[Fill], account: str, option: OptionSymbol) -> Optional[date]:
    """When the open position was started, if the activity files show it."""
    held, opened = 0, None
    for f in fills:                       # oldest first
        if f.account != account or f.symbol != option:
            continue
        if f.action == STO:
            opened = f.trade_date if held <= 0 else opened
            held += f.contracts
        elif f.action == BTC:
            held -= f.contracts
    return opened if held > 0 else None
