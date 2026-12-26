"""
Today's same-day option trades — realized P&L, what is still open, and
whether the daily loss limit has been reached.

Works from the Ledger's own fills, so it only knows trades that were
logged. Pure functions only — no Streamlit, no database.
"""

from __future__ import annotations

from collections import defaultdict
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

    @property
    def key(self) -> str:
        return f"{self.ticker}|{self.option_type}|{self.strike}|{self.expiration}"

    def open_pnl(self, mark: float) -> float:
        return (self.avg_credit - mark) * CONTRACT_MULTIPLIER * self.contracts


@dataclass
class DayBook:
    realized: float = 0.0
    round_trips: int = 0
    open: list[OpenDayTrade] = field(default_factory=list)

    def total(self, marks: dict[str, float]) -> float:
        """Realized plus open P&L; open trades with no mark count as zero."""
        return self.realized + sum(
            o.open_pnl(marks[o.key]) for o in self.open if o.key in marks
        )


def build_day_book(trades: list[Trade], today: date) -> DayBook:
    """
    Short options opened today. A buy-to-close today only counts up to the
    contracts sold today; the rest closed an older position.
    """
    groups: dict[tuple, list[Trade]] = defaultdict(list)
    for t in trades:
        if t.trade_date == today and t.action in (
            TradeAction.SELL_TO_OPEN, TradeAction.BUY_TO_CLOSE,
        ):
            groups[(t.ticker.upper(), *t.contract_key)].append(t)

    book = DayBook()
    for (ticker, option_type, strike, expiration), fills in groups.items():
        sells = [t for t in fills if t.action == TradeAction.SELL_TO_OPEN]
        buys = [t for t in fills if t.action == TradeAction.BUY_TO_CLOSE]
        sold = sum(t.quantity for t in sells)
        if sold == 0:
            continue
        bought = sum(t.quantity for t in buys)
        closed = min(sold, bought)
        credit_each = sum(t.cash_flow for t in sells) / sold
        if closed:
            debit_each = -sum(t.cash_flow for t in buys) / bought
            book.realized += (credit_each - debit_each) * closed
            book.round_trips += 1
        if sold > closed:
            book.open.append(OpenDayTrade(
                ticker=ticker, option_type=option_type, strike=strike,
                expiration=expiration, contracts=sold - closed,
                avg_credit=credit_each / CONTRACT_MULTIPLIER,
                adds_at_higher_price=sum(
                    1 for t in sells[1:] if t.price > sells[0].price
                ),
            ))
    return book


def loss_limit_hit(day_total: float, limit: float) -> bool:
    return limit > 0 and day_total <= -limit
