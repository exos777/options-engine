"""
Plain rules drawn from your own closed trades, and your record per ticker.

Each rule states what happened, how many trades stand behind it, and what
the export can't show. They describe the past; none is a tested edge.

Pure functions only — no Streamlit, no database.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from portfolio.edge import (
    MIN_SAMPLE, EdgeStats, RoundTrip, breakdown, dte_bucket, summarize,
)

_PUTS = {"Day-trade CSP": "same-day puts", "Wheel CSP": "wheel puts"}
_NAMES = {**_PUTS, "Covered call": "covered calls"}
_MIN_TICKER = 5          # fewer trades than this on a ticker is an accident
_DTE_GAP = 3.0           # the better window must earn this many times more


@dataclass(frozen=True)
class Rule:
    title: str
    detail: str
    sample: int              # trades behind it

    @property
    def evidence(self) -> str:
        if self.sample < MIN_SAMPLE:
            return f"Early sign, only {self.sample} trades"
        return f"{self.sample} trades"


def money(v: float) -> str:
    return f"{'−' if v < 0 else '+'}${abs(v):,.0f}"


def stop_comparison(
    trades: list[RoundTrip], multiple: float,
) -> tuple[int, float, float]:
    """
    (trades past the stop, what they lost, what a clean fill at the stop
    would have lost). A trade is past the stop when it was bought back for
    more than *multiple* × its credit.
    """
    past = [t for t in trades if t.credit > 0 and t.debit > multiple * t.credit]
    return (
        len(past), sum(-t.pnl for t in past),
        sum((multiple - 1) * t.credit for t in past),
    )


def rolled_into(trade: RoundTrip, trades: list[RoundTrip]) -> list[RoundTrip]:
    """Finished puts on the same stock sold the day *trade* closed, expiring later."""
    return [
        t for t in trades
        if t.account == trade.account and t.ticker == trade.ticker
        and t.symbol.option_type == trade.symbol.option_type
        and t.opened == trade.closed and t.symbol.expiration > trade.symbol.expiration
    ]


def _stop_rule(trades: list[RoundTrip], multiple: float) -> Optional[Rule]:
    mine = [t for t in trades if t.strategy == "Day-trade CSP"]
    n, lost, capped = stop_comparison(mine, multiple)
    if not n:
        return None
    past = [t for t in mine if t.credit > 0 and t.debit > multiple * t.credit]
    rolled = [r for r in (rolled_into(t, trades) for t in past) if r]
    after = ""
    if rolled:
        total = sum({id(t): t.pnl for r in rolled for t in r}.values())
        after = (
            f" You sold a later put the same day after {len(rolled)} of them, and "
            f"those made {money(total)}. That was a new trade; the stop still "
            "decides what the first one costs."
        )
    return Rule(
        f"Buy back same-day puts at {multiple:g}× the credit",
        f"{n} of {len(mine)} ran past that and lost ${lost:,.0f}. Clean exits at "
        f"the stop would have lost ${capped:,.0f}. The export can't show winners "
        "that would have been stopped too, so the real saving is smaller."
        + after,
        n,
    )


def _ticker_rule(trades: list[RoundTrip]) -> Optional[Rule]:
    """The put strategy and ticker that cost the most."""
    losers = [
        (s.total_pnl, strategy, s)
        for strategy in _PUTS
        for s in breakdown([t for t in trades if t.strategy == strategy], lambda t: t.ticker)
        if s.trades >= _MIN_TICKER and s.total_pnl < 0
    ]
    if not losers:
        return None
    _, strategy, s = min(losers, key=lambda x: x[0])
    what = f"{s.label} {_PUTS[strategy]}"
    detail = (
        f"{s.trades} trades, {s.win_rate:.0%} wins, {money(s.total_pnl)}. Your average "
        f"win was ${s.avg_win:,.0f} and your average loss ${s.avg_loss:,.0f}."
    )
    rest = s.total_pnl - s.worst
    if rest >= 0:
        title = f"Keep {what} small"
        detail += (
            f" One trade ({money(s.worst)}) made the difference: without it "
            f"you'd be at {money(rest)}."
        )
    else:
        title = f"Stop selling {what}"
    mine = [t for t in trades if t.strategy == strategy and t.ticker == s.label]
    rolled = rolled_into(min(mine, key=lambda t: t.pnl), trades)
    if rolled:
        detail += (
            f" After the worst one you sold a later put the same day, which made "
            f"{money(sum(t.pnl for t in rolled))}."
        )
    other = next(k for k in _PUTS if k != strategy)
    o = summarize("", [t for t in trades if t.strategy == other and t.ticker == s.label])
    if o.trades and o.total_pnl > 0:
        detail += f" Your {o.trades} {_PUTS[other]} on {s.label} made {money(o.total_pnl)}."
    return Rule(title, detail, s.trades)


def _dte_rule(trades: list[RoundTrip]) -> Optional[Rule]:
    """
    Compare days to expiration by profit per dollar of collateral per day
    held, so a longer hold or a bigger trade doesn't win by itself. All puts
    count: splitting same-day from wheel would sort winners from losers.
    """
    buckets: dict[str, list[RoundTrip]] = defaultdict(list)
    for t in trades:
        if t.capital > 0:
            buckets[dte_bucket(t)].append(t)
    rates = {
        k: sum(t.pnl for t in ts) * 10_000
        / sum(t.capital * ((t.closed - t.opened).days + 1) for t in ts)
        for k, ts in buckets.items() if len(ts) >= MIN_SAMPLE
    }
    if len(rates) < 2:
        return None
    best, worst = max(rates, key=rates.get), min(rates, key=rates.get)
    if rates[best] <= 0 or rates[worst] * _DTE_GAP > rates[best]:
        return None
    n, assigned = len(buckets[best]), sum(t.outcome == "assigned" for t in buckets[best])
    detail = (
        f"Per $10,000 of collateral, per day held: {best} earned "
        f"${rates[best]:,.2f} over {n} trades and {worst} earned "
        f"${rates[worst]:,.2f} over {len(buckets[worst])}."
    )
    if assigned:
        detail += (
            f" {assigned} of the {best} puts were assigned, and any loss on "
            "those shares isn't counted."
        )
    return Rule(f"Favor puts at {best} over {worst}", detail, min(n, len(buckets[worst])))


def rules(trades: list[RoundTrip], stop_multiple: float) -> list[Rule]:
    """Up to three rules; empty when the trades don't point to any."""
    found = [_stop_rule(trades, stop_multiple), _ticker_rule(trades), _dte_rule(trades)]
    return [r for r in found if r]


def records(trades: list[RoundTrip], strategy: str) -> dict[str, EdgeStats]:
    """Your result per ticker for one strategy."""
    return {
        s.label: s
        for s in breakdown([t for t in trades if t.strategy == strategy], lambda t: t.ticker)
    }


def record_text(s: EdgeStats, strategy: str = "") -> str:
    """
    '4 same-day puts, 75% wins, −$200, worst −$500 (few trades)'.
    Without a strategy, the short form for table cells.
    """
    noun = _NAMES.get(strategy, "trades")
    text = (
        f"{s.trades} {noun[:-1] if s.trades == 1 else noun}, "
        f"{s.win_rate:.0%} wins, {money(s.total_pnl)}"
    )
    if strategy and s.worst < 0:
        text += f", worst {money(s.worst)}"
    return text if s.enough_data else f"{text} (few{' trades' if strategy else ''})"
