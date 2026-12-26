"""
Today's same-day option trades — realized P&L, what is still open, and
whether the daily loss limit has been reached.

Only knows fills the trader recorded on the Day Trade tab. Pure functions
only — no Streamlit, no database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from portfolio.models import CONTRACT_MULTIPLIER, Trade, TradeAction


@dataclass
class OpenDayTrade:
    ticker: str
    option_type: str
    strike: float
    expiration: date
    contracts: int
    avg_credit: float        # per share
    adds_at_higher_price: int = 0   # later sells above the first fill
    overnight: bool = False         # sold on an earlier day and still open

    @property
    def key(self) -> str:
        return f"{self.ticker}|{self.option_type}|{self.strike}|{self.expiration}"

    def open_pnl(self, mark: float) -> float:
        return (self.avg_credit - mark) * CONTRACT_MULTIPLIER * self.contracts


@dataclass
class DayBook:
    realized: float = 0.0
    open: list[OpenDayTrade] = field(default_factory=list)

    def total(self, marks: dict[str, float]) -> float:
        """Realized plus open P&L; open trades with no mark count as zero."""
        return self.realized + sum(
            o.open_pnl(marks[o.key]) for o in self.open if o.key in marks
        )


def build_day_book(trades: list[Trade], today: date) -> DayBook:
    """
    Replay fills in order, one position per contract at average credit.

    A put sold earlier and never closed carries over, so a forgotten trade
    stays on screen until it expires. Realized P&L counts closes made today.
    """
    book = DayBook()
    held: dict[tuple, OpenDayTrade] = {}
    first_price: dict[tuple, float] = {}
    for t in sorted(trades, key=lambda t: t.trade_date):    # stable: entry order
        if t.expiration is None or t.expiration < today or t.trade_date > today:
            continue
        key = (t.ticker.upper(), *t.contract_key)
        pos = held.get(key)
        if t.action == TradeAction.SELL_TO_OPEN:
            credit = t.cash_flow / CONTRACT_MULTIPLIER
            if pos is None:
                held[key] = OpenDayTrade(
                    ticker=key[0], option_type=key[1], strike=key[2],
                    expiration=t.expiration, contracts=t.quantity,
                    avg_credit=credit / t.quantity,
                    overnight=t.trade_date < today,
                )
                first_price[key] = t.price
                continue
            total = pos.avg_credit * pos.contracts + credit
            pos.contracts += t.quantity
            pos.avg_credit = total / pos.contracts
            pos.adds_at_higher_price += t.price > first_price[key]
        elif t.action == TradeAction.BUY_TO_CLOSE and pos is not None:
            closed = min(t.quantity, pos.contracts)
            if t.trade_date == today:
                debit = -t.cash_flow / t.quantity / CONTRACT_MULTIPLIER
                book.realized += (pos.avg_credit - debit) * CONTRACT_MULTIPLIER * closed
            pos.contracts -= closed
            if pos.contracts == 0:
                del held[key]       # selling it again starts a fresh trade
    book.open = list(held.values())
    return book


def loss_limit_hit(day_total: float, limit: float) -> bool:
    return limit > 0 and day_total <= -limit
