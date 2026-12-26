"""
Data provider module — wraps yfinance to deliver quotes, option chains,
expirations, and historical OHLCV data in the app's canonical types.

All public functions raise ValueError on bad tickers or data gaps so
callers can display friendly error messages.
"""

from __future__ import annotations

import logging
import os
import ssl
import warnings
from datetime import date, datetime, timedelta
from typing import Optional

# ---------------------------------------------------------------------------
# SSL bypass for corporate proxies with self-signed certificates.
# yfinance 1.x uses curl_cffi which validates SSL strictly by default.
# ---------------------------------------------------------------------------
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")

try:
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

# Patch curl_cffi sessions to disable cert verification before yfinance imports it.
# Store the original __init__ on the class itself so importlib.reload() cannot
# create a recursive wrapper chain (_patched -> _patched -> ... -> RecursionError).
try:
    import curl_cffi.requests as _cffi
    if not hasattr(_cffi.Session, "_orig_init_unpatched"):
        _cffi.Session._orig_init_unpatched = _cffi.Session.__init__

        def _patched_init(self, *args, **kwargs):
            kwargs.setdefault("verify", False)
            _cffi.Session._orig_init_unpatched(self, *args, **kwargs)

        _cffi.Session.__init__ = _patched_init
except Exception:
    pass

warnings.filterwarnings("ignore", message="Unverified HTTPS request")

import pandas as pd
import yfinance as yf

from greeks.black_scholes import backfill_greeks
from strategies.models import OptionContract, Quote
from data.common import (
    safe_float as _safe_float,
    safe_int as _safe_int,
    nearest_weekly_expiration as _nearest_weekly_expiration,
    days_to_expiration,
    earnings_warning,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ticker(symbol: str) -> yf.Ticker:
    return yf.Ticker(symbol.upper().strip())


def _force_yfinance() -> bool:
    """Allow app/main.py to bypass Tradier when the user picks Yahoo-only."""
    return os.environ.get("OPTIONS_FORCE_YFINANCE", "").strip() == "1"


def _try_tradier(fn_name: str, *args, **kwargs):
    """
    Attempt the equivalent function on data.tradier_provider. Returns the
    Tradier result on success, or None to signal "fall back to yfinance".
    """
    if _force_yfinance():
        return None
    try:
        from data import tradier_provider as tp
        if not tp.tradier_available():
            return None
        return getattr(tp, fn_name)(*args, **kwargs)
    except Exception as e:
        logger.warning("Tradier %s failed (%s); falling back to yfinance", fn_name, e)
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_quote(symbol: str) -> Quote:
    """
    Fetch real-time quote for *symbol*. Tradier-first, yfinance-fallback.

    Raises ValueError if the ticker is invalid or price data is unavailable.
    """
    tradier_result = _try_tradier("get_quote", symbol)
    if tradier_result is not None:
        return tradier_result

    t = _ticker(symbol)
    info = t.fast_info

    price = _safe_float(getattr(info, "last_price", None))
    if price == 0.0:
        # Fallback: grab last close from 2-day history
        hist = t.history(period="2d")
        if hist.empty:
            raise ValueError(f"No price data found for '{symbol}'. Check the ticker.")
        price = float(hist["Close"].iloc[-1])

    prev_close = _safe_float(getattr(info, "previous_close", None))
    if prev_close == 0.0:
        prev_close = price

    change = price - prev_close
    change_pct = change / prev_close if prev_close != 0 else 0.0
    volume = _safe_int(getattr(info, "last_volume", None))
    avg_vol = _safe_int(getattr(info, "three_month_average_volume", None))
    market_cap = _safe_float(getattr(info, "market_cap", None)) or None

    # Earnings date (best-effort)
    earnings_date = _yf_next_earnings(t)

    return Quote(
        ticker=symbol.upper(),
        price=price,
        prev_close=prev_close,
        change=change,
        change_pct=change_pct,
        volume=volume,
        avg_volume=avg_vol,
        market_cap=market_cap,
        earnings_date=earnings_date,
    )


def _yf_next_earnings(t, today: Optional[date] = None) -> Optional[str]:
    """
    Next earnings date (ISO) from yfinance's calendar, or None.

    yfinance ≥ 0.2.3x returns ``calendar`` as a dict whose "Earnings Date"
    is a list of dates (one, or a start/end range); older versions return
    a DataFrame. Both are handled; dates before today are ignored.
    """
    today = today or date.today()
    try:
        cal = t.calendar
    except Exception:
        return None
    if cal is None:
        return None
    try:
        raw = cal.get("Earnings Date") if isinstance(cal, dict) else (
            None if cal.empty else cal.get("Earnings Date")
        )
    except Exception:
        return None
    if raw is None:
        return None
    if isinstance(raw, pd.Series):
        raw = list(raw)
    elif not isinstance(raw, (list, tuple)):
        raw = [raw]
    dates = []
    for v in raw:
        try:
            dates.append(pd.Timestamp(v).date())
        except (TypeError, ValueError):
            continue
    upcoming = sorted(d for d in dates if d >= today)
    return upcoming[0].isoformat() if upcoming else None


def get_earnings_date(symbol: str) -> Optional[str]:
    """
    Next earnings date (ISO) — Tradier fundamentals first, then yfinance.
    None means "unknown", never "no earnings".
    """
    tradier_result = _try_tradier("get_earnings_date", symbol)
    if tradier_result:
        return tradier_result
    try:
        return _yf_next_earnings(_ticker(symbol))
    except Exception:
        return None


def get_expirations(symbol: str) -> tuple[str, ...]:
    """Return all available option expiration dates as ISO strings."""
    tradier_result = _try_tradier("get_expirations", symbol)
    if tradier_result is not None:
        return tradier_result

    t = _ticker(symbol)
    exps = t.options
    if not exps:
        raise ValueError(f"No option expirations found for '{symbol}'.")
    return exps  # yfinance already returns sorted ISO date strings


def get_nearest_weekly_expiration(symbol: str) -> str:
    """Return the nearest weekly (Friday) expiration for *symbol*."""
    return _nearest_weekly_expiration(get_expirations(symbol))


def get_option_chain(
    symbol: str,
    expiration: str,
) -> tuple[list[OptionContract], list[OptionContract]]:
    """
    Fetch the full option chain for *symbol* at *expiration*.

    Tradier-first (with full Greeks), yfinance-fallback.
    Returns (calls, puts) as lists of OptionContract.
    Raises ValueError on bad ticker or missing chain.
    """
    tradier_result = _try_tradier("get_option_chain", symbol, expiration)
    if tradier_result is not None:
        return tradier_result

    t = _ticker(symbol)
    try:
        chain = t.option_chain(expiration)
    except Exception as exc:
        raise ValueError(f"Could not fetch option chain for '{symbol}' at {expiration}: {exc}") from exc

    # Spot price and DTE for Black-Scholes backfill
    spot_price = _safe_float(getattr(t.fast_info, "last_price", None))
    if spot_price == 0.0:
        hist = t.history(period="2d")
        spot_price = float(hist["Close"].iloc[-1]) if not hist.empty else 0.0
    dte = days_to_expiration(expiration)

    def _parse_row(row: pd.Series, option_type: str) -> OptionContract:
        iv = _safe_float(row.get("impliedVolatility")) or None
        delta = _safe_float(row.get("delta")) or None
        gamma = _safe_float(row.get("gamma")) or None
        theta = _safe_float(row.get("theta")) or None
        vega = _safe_float(row.get("vega")) or None

        # Backfill missing Greeks via Black-Scholes when IV is available
        if iv and spot_price > 0 and any(g is None for g in (delta, gamma, theta, vega)):
            strike = _safe_float(row.get("strike"))
            bs = backfill_greeks(strike, spot_price, dte, iv, option_type)
            if bs is not None:
                delta = delta if delta is not None else bs.delta
                gamma = gamma if gamma is not None else bs.gamma
                theta = theta if theta is not None else bs.theta
                vega = vega if vega is not None else bs.vega

        return OptionContract(
            strike=_safe_float(row.get("strike")),
            expiration=expiration,
            option_type=option_type,
            bid=_safe_float(row.get("bid")),
            ask=_safe_float(row.get("ask")),
            last=_safe_float(row.get("lastPrice")),
            volume=_safe_int(row.get("volume")),
            open_interest=_safe_int(row.get("openInterest")),
            implied_volatility=iv,
            delta=delta,
            gamma=gamma,
            theta=theta,
            vega=vega,
        )

    calls = [_parse_row(row, "call") for _, row in chain.calls.iterrows()]
    puts = [_parse_row(row, "put") for _, row in chain.puts.iterrows()]
    return calls, puts


def get_historical(symbol: str, months: int = 6) -> pd.DataFrame:
    """
    Fetch historical daily OHLCV data for *symbol* going back *months* months.

    Tradier-first, yfinance-fallback.
    Returns a DataFrame with columns: Open, High, Low, Close, Volume.
    Index is a DatetimeIndex sorted ascending.
    Raises ValueError if insufficient data is returned.
    """
    tradier_result = _try_tradier("get_historical", symbol, months=months)
    if tradier_result is not None:
        return tradier_result

    period = f"{max(1, months)}mo"
    t = _ticker(symbol)
    df = t.history(period=period)
    if df.empty or len(df) < 20:
        raise ValueError(f"Insufficient historical data for '{symbol}'.")
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    return df


def get_intraday(symbol: str, days: int = 8) -> pd.DataFrame:
    """
    5-minute regular-session bars on a naive New York-time index.
    Tradier-first, yfinance-fallback (about 15 minutes behind, which the
    signal engine reports as stale rather than acting on).
    """
    tradier_result = _try_tradier("get_intraday", symbol, days=days)
    if tradier_result is not None:
        return tradier_result

    df = _ticker(symbol).history(period="5d", interval="5m", prepost=False)
    if df.empty:
        raise ValueError(f"No intraday data for '{symbol}'.")
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert("America/New_York").tz_localize(None)
    return df.sort_index()


# days_to_expiration and earnings_warning are imported from data.common
