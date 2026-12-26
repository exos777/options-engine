"""
Intraday picture from 5-minute bars — session VWAP, opening range, relative
volume, and whether a selloff has stopped falling.

Input is a DataFrame of 5-minute bars (Open, High, Low, Close, Volume) with
a naive New York-time index, covering today plus several prior sessions.
Pure functions only — no Streamlit, no network.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from indicators.technical import ema, rsi

BAR_MINUTES = 5
SESSION_OPEN = time(9, 30)
SESSION_CLOSE = time(16, 0)
OPENING_RANGE_END = time(10, 0)

# "Stopped falling" = no new session low for this many completed bars.
HOLD_BARS = 3
# Bars older than this during the session mean the feed is behind.
STALE_AFTER = timedelta(minutes=12)


@dataclass(frozen=True)
class IntradayView:
    as_of: datetime               # end of the last completed bar (ET)
    last: float
    vwap: float
    ema9: float
    rsi: Optional[float]
    rsi_prev: Optional[float]     # RSI three bars earlier
    day_high: float
    day_low: float
    bars_since_low: int
    recent_low: float             # lowest low of the last HOLD_BARS bars
    opening_high: Optional[float] # first 30 minutes; None until 10:00
    opening_low: Optional[float]
    prev_high: Optional[float]
    prev_low: Optional[float]
    prev_close: Optional[float]
    rel_volume: Optional[float]   # today vs same time on prior sessions
    selling_fading: Optional[bool]
    bars_today: int
    stale: bool

    @property
    def pullback(self) -> float:
        """Drop from the higher of today's high / yesterday's close, in $."""
        ref = max(self.day_high, self.prev_close or 0.0)
        return max(ref - self.last, 0.0)


def build_intraday_view(
    bars: pd.DataFrame, now: datetime,
) -> Optional[IntradayView]:
    """
    None when there are no completed bars for today. *now* must be New York
    time (naive or aware). The bar still forming is ignored, so a signal
    can't appear and vanish inside one bar.
    """
    if bars is None or bars.empty:
        return None
    now = now.replace(tzinfo=None)
    df = bars.sort_index()
    df = df[(df.index.time >= SESSION_OPEN) & (df.index.time < SESSION_CLOSE)]
    done = df[df.index + pd.Timedelta(minutes=BAR_MINUTES) <= pd.Timestamp(now)]
    today = done[done.index.date == now.date()]
    if today.empty:
        return None
    prior = done[done.index.date < now.date()]

    typical = (today["High"] + today["Low"] + today["Close"]) / 3
    volume = today["Volume"].astype(float)
    total_volume = float(volume.sum())
    vwap = (
        float((typical * volume).sum() / total_volume) if total_volume > 0
        else float(typical.mean())
    )

    closes = done["Close"].astype(float)
    ema9 = ema(closes, 9).iloc[-1]
    rsi_s = rsi(closes, 14)

    low_pos = int(np.argmin(today["Low"].to_numpy()[::-1]))  # bars since low
    or_bars = today[today.index.time < OPENING_RANGE_END]
    or_done = now.time() >= OPENING_RANGE_END and not or_bars.empty

    prev_high = prev_low = prev_close = None
    if not prior.empty:
        last_day = prior[prior.index.date == prior.index[-1].date()]
        prev_high = float(last_day["High"].max())
        prev_low = float(last_day["Low"].min())
        prev_close = float(last_day["Close"].iloc[-1])

    as_of = (today.index[-1] + pd.Timedelta(minutes=BAR_MINUTES)).to_pydatetime()
    in_session = SESSION_OPEN <= now.time() < SESSION_CLOSE

    return IntradayView(
        as_of=as_of,
        last=float(today["Close"].iloc[-1]),
        vwap=vwap,
        ema9=float(ema9) if pd.notna(ema9) else float(today["Close"].iloc[-1]),
        rsi=_value(rsi_s, -1),
        rsi_prev=_value(rsi_s, -1 - HOLD_BARS),
        day_high=float(today["High"].max()),
        day_low=float(today["Low"].min()),
        bars_since_low=low_pos,
        recent_low=float(today["Low"].tail(HOLD_BARS).min()),
        opening_high=float(or_bars["High"].max()) if or_done else None,
        opening_low=float(or_bars["Low"].min()) if or_done else None,
        prev_high=prev_high,
        prev_low=prev_low,
        prev_close=prev_close,
        rel_volume=_relative_volume(prior, total_volume, today.index[-1].time()),
        selling_fading=_selling_fading(today),
        bars_today=len(today),
        stale=in_session and (now - as_of) > STALE_AFTER,
    )


def _value(series: pd.Series, pos: int) -> Optional[float]:
    if len(series) < abs(pos):
        return None
    v = series.iloc[pos]
    return float(v) if pd.notna(v) else None


def _relative_volume(
    prior: pd.DataFrame, today_volume: float, upto: time,
) -> Optional[float]:
    """Today's volume so far ÷ the average by this time on prior sessions."""
    if prior.empty:
        return None
    same_time = prior[prior.index.time <= upto]
    per_day = same_time.groupby(same_time.index.date)["Volume"].sum()
    average = float(per_day.mean()) if len(per_day) else 0.0
    return today_volume / average if average > 0 else None


def _selling_fading(today: pd.DataFrame) -> Optional[bool]:
    """
    Down-bar volume over the last HOLD_BARS bars vs the down bars before
    them. None when there isn't enough of the session to compare.
    """
    if len(today) < HOLD_BARS * 2:
        return None
    down = today["Volume"].where(today["Close"] < today["Open"], 0.0).astype(float)
    recent = float(down.tail(HOLD_BARS).mean())
    earlier = down.iloc[:-HOLD_BARS]
    earlier = earlier[earlier > 0]
    if earlier.empty:
        return None
    return recent < float(earlier.mean()) * 0.75
