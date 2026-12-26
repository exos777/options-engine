"""Intraday view + entry/position signals on hand-built 5-minute bars."""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from indicators.intraday import build_intraday_view
from scoring.entry_signal import (
    Signal, entry_signal, invalidation_level, position_signal,
)

DAY = datetime(2026, 12, 22)          # a Tuesday
PRIOR = datetime(2026, 12, 21)


def bars(day, closes, volume=1000, start=(9, 30)):
    """5-minute bars; each opens at the previous close, wicks of 0.05."""
    t0 = day.replace(hour=start[0], minute=start[1])
    rows, prev = [], closes[0]
    vols = volume if isinstance(volume, list) else [volume] * len(closes)
    for c, v in zip(closes, vols):
        rows.append((prev, max(prev, c) + 0.05, min(prev, c) - 0.05, c, v))
        prev = c
    return pd.DataFrame(
        rows, columns=["Open", "High", "Low", "Close", "Volume"],
        index=[t0 + timedelta(minutes=5 * i) for i in range(len(rows))],
    )


PRIOR_BARS = bars(PRIOR, [98 + (i % 4) * 0.5 for i in range(78)])   # low ≈ 97.95
SELLOFF = [104, 103.5, 103, 102.4, 101.8, 101.2, 100.6, 100.0]
BOUNCE = [100.3, 100.7, 101.2, 101.7, 102.2, 102.6]


def view_of(closes, minutes_after=1, volume=1000):
    df = pd.concat([PRIOR_BARS, bars(DAY, closes, volume)])
    now = DAY.replace(hour=9, minute=30) + timedelta(minutes=5 * len(closes) + minutes_after)
    return build_intraday_view(df, now), now


def test_view_measures_the_session():
    v, _ = view_of(SELLOFF + BOUNCE)
    assert v.last == 102.6
    assert v.day_low == pytest.approx(99.95)
    assert v.bars_since_low >= 5
    assert v.opening_low == pytest.approx(101.15)      # first six bars only
    assert v.prev_low == pytest.approx(97.95)
    assert v.rel_volume == pytest.approx(1.0)
    assert not v.stale


def test_forming_bar_is_ignored():
    df = pd.concat([PRIOR_BARS, bars(DAY, [100, 101, 50])])
    v = build_intraday_view(df, DAY.replace(hour=9, minute=42))   # 9:40 bar open
    assert v.last == 101 and v.bars_today == 2


def test_no_bars_today_means_no_view():
    assert build_intraday_view(PRIOR_BARS, DAY.replace(hour=11)) is None
    assert build_intraday_view(pd.DataFrame(), DAY) is None


def test_old_bars_are_stale_and_never_confirm():
    v, now = view_of(SELLOFF + BOUNCE, minutes_after=20)
    assert v.stale
    assert entry_signal(v, now=now, daily_atr=4).signal == Signal.WAIT


def test_dip_that_stabilizes_is_confirmed():
    v, now = view_of(SELLOFF + BOUNCE)
    r = entry_signal(v, now=now, daily_atr=3, strike=95)
    assert r.signal == Signal.ENTRY
    assert "Higher low" in r.confirmed and len(r.confirmed) >= 3
    assert r.invalidation == pytest.approx(97.95)


def test_falling_stock_is_only_watched():
    v, now = view_of(SELLOFF)
    r = entry_signal(v, now=now, daily_atr=4, strike=95)
    assert r.signal == Signal.WATCH and "new lows" in r.reason


def test_no_dip_waits():
    v, now = view_of([100 + i * 0.1 for i in range(14)])
    assert entry_signal(v, now=now, daily_atr=4).signal == Signal.WAIT


def test_breaking_yesterdays_low_invalidates():
    v, now = view_of([100, 99, 98.5, 98, 97.5, 97, 96.8])
    r = entry_signal(v, now=now, daily_atr=4, strike=90)
    assert r.signal == Signal.INVALIDATED and "breakdown" in r.reason


def test_weak_market_holds_back_an_entry():
    good, now = view_of(SELLOFF + BOUNCE)
    qqq, _ = view_of([104 - i * 0.3 for i in range(14)])
    assert entry_signal(good, now=now, daily_atr=3, market=qqq).signal == Signal.WATCH


def test_loss_limit_and_clock_override_everything():
    v, now = view_of(SELLOFF + BOUNCE)
    assert entry_signal(v, now=now, daily_atr=3, loss_limit_hit=True).signal == Signal.WAIT
    late = entry_signal(v, now=now.replace(hour=14, minute=31), daily_atr=3)
    assert late.signal == Signal.WAIT and "2:30" in late.reason
    saturday = now + timedelta(days=4)
    assert entry_signal(v, now=saturday, daily_atr=3).reason == "Market is closed."


def test_invalidation_never_sits_below_the_strike():
    v, _ = view_of(SELLOFF + BOUNCE)
    assert invalidation_level(v, 99.0) == 99.0


NOON = DAY.replace(hour=12)


@pytest.mark.parametrize("mark, spot, when, expected", [
    (1.00, 110, NOON, Signal.EXIT),                               # 50% target
    (4.00, 110, NOON, Signal.EXIT),                               # 2× stop
    (2.50, 99, NOON, Signal.EXIT),                                # at the strike
    (1.80, 110, DAY.replace(hour=15, minute=45), Signal.EXIT),    # clock
    (1.80, 110, NOON, Signal.MANAGE),
    (None, 110, NOON, Signal.MANAGE),                             # no quote
])
def test_position_signal(mark, spot, when, expected):
    assert position_signal(
        credit=2.0, mark=mark, spot=spot, strike=100, now=when,
    ).signal == expected
