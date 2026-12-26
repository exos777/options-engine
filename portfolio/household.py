"""
Household assignment risk — "what happens if every short put is assigned?"

Adds up every account in a Fidelity positions export. Only cash counts as
collateral: margin buying power never does. Each account must cover its own
puts, because cash in one account can't pay for shares in another.

Pure functions only — no Streamlit, no database.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional

from portfolio.fidelity_import import Holding
from portfolio.shorts import is_fund

DEFAULT_WHEEL_CAP = 0.10      # all short-put obligations ÷ household
DEFAULT_TICKER_CAP = 0.03     # one ticker's obligation ÷ household


@dataclass
class AccountRisk:
    account: str
    value: float = 0.0
    cash: float = 0.0
    put_obligation: float = 0.0

    @property
    def shortfall(self) -> float:
        """Cash missing if every put in this account were assigned."""
        return max(self.put_obligation - max(self.cash, 0.0), 0.0)

    @property
    def free_cash(self) -> float:
        return max(max(self.cash, 0.0) - self.put_obligation, 0.0)


@dataclass
class TickerRisk:
    ticker: str
    shares: float = 0.0
    share_value: float = 0.0
    put_obligation: float = 0.0
    short_calls: int = 0          # contracts
    cost: float = 0.0             # total $ basis of the shares, where known
    costed_shares: float = 0.0
    uncovered_lots: int = 0       # 100-share lots with no call, account by account

    @property
    def avg_cost(self) -> Optional[float]:
        """Average basis; None unless the file gives one for every share."""
        if self.shares > 0 and abs(self.costed_shares - self.shares) < 0.01:
            return self.cost / self.shares
        return None


@dataclass
class HouseholdReport:
    total: float
    accounts: list[AccountRisk] = field(default_factory=list)
    tickers: list[TickerRisk] = field(default_factory=list)
    wheel_cap: float = DEFAULT_WHEEL_CAP
    ticker_cap: float = DEFAULT_TICKER_CAP
    # Calls with fewer shares than they cover: usually an export that left
    # the share rows out, so every total in the report is too low.
    calls_without_shares: list[str] = field(default_factory=list)

    @property
    def put_obligation(self) -> float:
        return sum(a.put_obligation for a in self.accounts)

    @property
    def cash(self) -> float:
        return sum(a.cash for a in self.accounts)

    @property
    def wheel_pct(self) -> float:
        return self.put_obligation / self.total if self.total > 0 else 0.0

    def pct(self, dollars: float) -> float:
        return dollars / self.total if self.total > 0 else 0.0

    def ticker(self, symbol: str) -> TickerRisk:
        return next(
            (t for t in self.tickers if t.ticker == symbol), TickerRisk(symbol),
        )

    @property
    def breaches(self) -> list[str]:
        out = []
        if self.wheel_pct > self.wheel_cap:
            out.append(
                f"Short puts would need ${self.put_obligation:,.0f} "
                f"({self.wheel_pct:.1%} of the household), over your "
                f"{self.wheel_cap:.0%} wheel cap."
            )
        for t in self.tickers:
            if self.pct(t.put_obligation) > self.ticker_cap:
                out.append(
                    f"{t.ticker} puts are {self.pct(t.put_obligation):.1%} of "
                    f"the household, over your {self.ticker_cap:.0%} per-ticker cap."
                )
        for a in self.accounts:
            if a.shortfall > 0:
                out.append(
                    f"{a.account} is ${a.shortfall:,.0f} short of cash if all "
                    "its puts are assigned. That part is margin, not cash-secured."
                )
        return out


def build_household(
    holdings: Iterable[Holding],
    *,
    exclude_accounts: Iterable[str] = (),
    wheel_cap: float = DEFAULT_WHEEL_CAP,
    ticker_cap: float = DEFAULT_TICKER_CAP,
) -> HouseholdReport:
    skip = set(exclude_accounts)
    accounts: dict[str, AccountRisk] = {}
    tickers: dict[str, TickerRisk] = {}
    shares: dict[tuple[str, str], float] = defaultdict(float)
    calls: dict[tuple[str, str], int] = defaultdict(int)

    for h in holdings:
        if h.account in skip:
            continue
        acct = accounts.setdefault(h.account, AccountRisk(h.account))
        acct.value += h.value
        if h.is_cash:
            acct.cash += h.value
            continue
        t = tickers.setdefault(h.ticker, TickerRisk(h.ticker))
        if h.option is None:
            t.shares += h.quantity
            t.share_value += h.value
            if h.avg_cost > 0:
                t.cost += h.avg_cost * h.quantity
                t.costed_shares += h.quantity
            shares[(h.account, h.ticker)] += h.quantity
        elif h.quantity < 0:
            n = int(abs(h.quantity))
            if h.option.option_type == "put":
                owed = h.option.strike * 100 * n
                t.put_obligation += owed
                acct.put_obligation += owed
            else:
                t.short_calls += n
                calls[(h.account, h.ticker)] += n

    for (acct, ticker), n in shares.items():
        if not is_fund(ticker):
            tickers[ticker].uncovered_lots += max(
                int(n // 100) - calls[(acct, ticker)], 0,
            )

    return HouseholdReport(
        total=sum(a.value for a in accounts.values()),
        accounts=sorted(accounts.values(), key=lambda a: -a.value),
        tickers=sorted(
            tickers.values(), key=lambda t: -(t.share_value + t.put_obligation),
        ),
        wheel_cap=wheel_cap,
        ticker_cap=ticker_cap,
        calls_without_shares=sorted({
            ticker for (acct, ticker), n in calls.items()
            if shares[(acct, ticker)] < n * 100
        }),
    )


@dataclass(frozen=True)
class SizeCheck:
    contracts: int            # most that fit every limit
    limit: str                # which limit binds
    assignment_each: float    # cash per contract
    account: str = ""         # the account with the most free cash


def max_contracts(
    report: HouseholdReport, ticker: str, strike: float,
    account: Optional[str] = None,
) -> SizeCheck:
    """
    Most new puts at *strike* that fit the ticker cap, the wheel cap and
    the free cash of one account (the one with the most, unless named).
    """
    each = strike * 100
    if each <= 0 or report.total <= 0:
        return SizeCheck(0, "no data", each)
    pool = [a for a in report.accounts if account in (None, a.account)]
    rooms = {
        "per-ticker cap": report.total * report.ticker_cap
        - report.ticker(ticker).put_obligation,
        "wheel cap": report.total * report.wheel_cap - report.put_obligation,
        "account cash": max((a.free_cash for a in pool), default=0.0),
    }
    limit = min(rooms, key=lambda k: rooms[k])
    best = max(pool, key=lambda a: a.free_cash, default=None)
    return SizeCheck(
        max(int(rooms[limit] // each), 0), limit, each, best.account if best else "",
    )
