"""
When to act on a same-day cash-secured put.

The scanner says WHICH put pays; this says WHETHER NOW. A put is worth
selling after a stock has sold off (premium is up) and has then stopped
falling. Being down or oversold is never enough on its own.

Before entry   WAIT → WATCH → ENTRY CONFIRMED, or INVALIDATED
After entry    MANAGE → EXIT

ENTRY CONFIRMED needs all of:
  1. inside the entry window (9:45 am – 2:30 pm ET), fresh data
  2. a real pullback: ≥ 0.35 × the stock's daily ATR below today's high
     or yesterday's close
  3. no new session low for 15 minutes
  4. at least 3 of the 5 confirmations below
  5. the market (QQQ) isn't breaking down itself
  6. the daily loss limit hasn't been hit

These thresholds are starting assumptions, not backtested results.
Pure functions only — no Streamlit, no network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time
from enum import Enum
from typing import Optional

from indicators.intraday import HOLD_BARS, IntradayView

ENTRY_START = time(9, 45)
ENTRY_CUTOFF = time(14, 30)
FLATTEN_AT = time(15, 45)

MIN_PULLBACK_ATR = 0.35
MIN_CONFIRMATIONS = 3
PROFIT_TARGET = 0.50
STOP_MULTIPLE = 2.0


class Signal(str, Enum):
    WAIT = "WAIT"
    WATCH = "WATCH"
    ENTRY = "ENTRY CONFIRMED"
    INVALIDATED = "INVALIDATED"
    MANAGE = "MANAGE POSITION"
    EXIT = "EXIT"


@dataclass
class SignalResult:
    signal: Signal
    reason: str                                   # one plain sentence
    confirmed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    invalidation: Optional[float] = None          # stock price that ends it


def _clock(t: datetime) -> str:
    """'9:45 AM' — no %-I, which Windows doesn't support."""
    return t.strftime("%I:%M %p").lstrip("0")


def invalidation_level(view: IntradayView, strike: Optional[float] = None) -> float:
    """
    The stock price that proves the idea wrong: yesterday's low while the
    stock is still above it, else today's low. Never below the strike.
    """
    level = view.day_low
    if view.prev_low is not None and view.day_low >= view.prev_low:
        level = view.prev_low
    return max(level, strike) if strike else level


def market_breaking_down(market: Optional[IntradayView]) -> bool:
    """QQQ below its VWAP and still printing new lows."""
    return (
        market is not None
        and market.last < market.vwap
        and market.bars_since_low < HOLD_BARS
    )


def entry_signal(
    view: Optional[IntradayView],
    *,
    now: datetime,
    daily_atr: float,
    strike: Optional[float] = None,
    market: Optional[IntradayView] = None,
    loss_limit_hit: bool = False,
) -> SignalResult:
    """Signal for a put not yet sold. *now* is New York time."""
    if loss_limit_hit:
        return SignalResult(
            Signal.WAIT, "Daily loss limit reached. No new trades today.",
        )
    if now.weekday() >= 5 or not (time(9, 30) <= now.time() < time(16, 0)):
        return SignalResult(Signal.WAIT, "Market is closed.")
    if view is None:
        return SignalResult(
            Signal.WAIT, "No intraday data for this ticker, so no signal.",
        )
    if view.stale:
        return SignalResult(
            Signal.WAIT, f"Data is behind (last bar {_clock(view.as_of)} ET).",
        )

    level = invalidation_level(view, strike)
    if strike is not None and view.last <= strike:
        return SignalResult(
            Signal.INVALIDATED, f"Stock is at or below the ${strike:g} strike.",
            invalidation=level,
        )
    if now.time() < ENTRY_START:
        return SignalResult(
            Signal.WAIT, "First 15 minutes. Let the open settle.",
            invalidation=level,
        )
    if now.time() >= ENTRY_CUTOFF:
        return SignalResult(
            Signal.WAIT, "Past 2:30 pm ET. Too late to open a same-day trade.",
            invalidation=level,
        )

    confirmed, missing = _confirmations(view)

    if view.prev_low is not None and view.last < view.prev_low:
        return SignalResult(
            Signal.INVALIDATED,
            f"Broke yesterday's low (${view.prev_low:,.2f}). "
            "This is a breakdown, not a dip.",
            confirmed, missing, level,
        )

    needed = MIN_PULLBACK_ATR * daily_atr
    if daily_atr <= 0 or view.pullback < needed:
        return SignalResult(
            Signal.WAIT,
            f"No real dip yet: down ${view.pullback:,.2f}, "
            f"needs about ${needed:,.2f}.",
            confirmed, missing, level,
        )

    if view.bars_since_low < HOLD_BARS:
        return SignalResult(
            Signal.WATCH, "Still making new lows. Wait for 15 minutes without one.",
            confirmed, missing, level,
        )
    if market_breaking_down(market):
        return SignalResult(
            Signal.WATCH, "Setup is forming, but QQQ is making new lows.",
            confirmed, missing, level,
        )
    if len(confirmed) < MIN_CONFIRMATIONS:
        return SignalResult(
            Signal.WATCH,
            f"Holding its low, {len(confirmed)} of 5 confirmations "
            f"(needs {MIN_CONFIRMATIONS}).",
            confirmed, missing, level,
        )
    return SignalResult(
        Signal.ENTRY,
        f"Sold off, held its low for {view.bars_since_low * 5} minutes, "
        f"{len(confirmed)} of 5 confirmations.",
        confirmed, missing, level,
    )


def _confirmations(view: IntradayView) -> tuple[list[str], list[str]]:
    checks = [
        ("Higher low", view.recent_low > view.day_low),
        ("Above 9-bar EMA", view.last > view.ema9),
        ("Above VWAP", view.last > view.vwap),
        ("RSI turning up", (
            view.rsi is not None and view.rsi_prev is not None
            and view.rsi > view.rsi_prev
        )),
        ("Selling volume fading", view.selling_fading is True),
    ]
    return (
        [name for name, ok in checks if ok],
        [name for name, ok in checks if not ok],
    )


def position_signal(
    *,
    credit: float,
    mark: Optional[float],
    spot: Optional[float],
    strike: float,
    now: datetime,
    invalidation: Optional[float] = None,
    profit_target: float = PROFIT_TARGET,
    stop_multiple: float = STOP_MULTIPLE,
) -> SignalResult:
    """Signal for a same-day put that is already open."""
    target, stop = credit * (1 - profit_target), credit * stop_multiple
    if now.time() >= FLATTEN_AT:
        return SignalResult(
            Signal.EXIT, "Past 3:45 pm ET. Buy it back to stay a day trade.",
        )
    if mark is None or credit <= 0:
        return SignalResult(
            Signal.MANAGE,
            f"No live option price. Check it yourself: target ${target:.2f}, "
            f"stop ${stop:.2f}.",
        )
    if mark >= stop:
        return SignalResult(
            Signal.EXIT,
            f"Stop hit: ${mark:.2f} is {mark / credit:.1f}× your ${credit:.2f} "
            "credit. Close it, don't add and don't roll.",
        )
    if spot is not None and spot <= strike:
        return SignalResult(
            Signal.EXIT, f"Stock is at or below the ${strike:g} strike. Close it.",
        )
    if spot is not None and invalidation is not None and spot < invalidation:
        return SignalResult(
            Signal.EXIT, f"Stock broke ${invalidation:,.2f}. The setup failed.",
        )
    if mark <= target:
        return SignalResult(
            Signal.EXIT,
            f"Target hit: {1 - mark / credit:.0%} of the credit captured.",
        )
    return SignalResult(
        Signal.MANAGE, f"Hold. Target ${target:.2f}, stop ${stop:.2f}.",
    )
