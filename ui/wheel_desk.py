"""
Wheel desk — weekly puts on stocks worth owning, calls on shares you hold.

Both scans rank one best strike per ticker, 7–14 days out, priced at the
bid, with the full terms on every row. Position size comes from the
household limits when a positions file is loaded (Positions tab).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Optional

import pandas as pd
import streamlit as st

from data import store
from indicators.support_resistance import find_support_resistance
from indicators.technical import calculate_full_indicators
from portfolio.edge_rules import record_text
from portfolio.household import max_contracts
from portfolio.shorts import call_room, trading_week
from scoring.opportunity import (
    combine, market_factor, regime_factor, support_factor,
)
from scoring.regime import classify_regime
from scoring.weekly import WeeklyPick, WeeklyResult, best_weekly, pick_expiration
from ui import personal_data
from ui.day_desk import fetch_changes, load_settings
from ui.scanner import (
    _MARKET_TZ, DAY_TRADE_ONLY, _atm_iv, _cached_daily, _parse_watchlist,
    _resolve_earnings, _resolve_iv_rank,
)

# The trader's primary universe: profitable, liquid, worth owning.
WHEEL_WATCHLIST = [
    "AMD", "AMZN", "ANET", "ARM", "AVGO", "GOOG", "META", "MSFT", "MU",
    "NVDA", "QQQ", "SNDK", "SPY", "TSLA", "TSM", "WDC",
]
_PREF = "wheel.watchlist"


def _scan(dp, ticker: str, side: str, basis: Optional[float]) -> dict:
    """One ticker: the pick (or the reason there is none) plus score inputs."""
    out: dict = {"ticker": ticker, "result": WeeklyResult()}
    try:
        quote = dp.get_quote(ticker)
        today = datetime.now(_MARKET_TZ).date()
        exps = _cached_daily(dp, "expirations", ticker, lambda: dp.get_expirations(ticker))
        chosen = pick_expiration(exps, today)
        if chosen is None:
            out["result"] = WeeklyResult(no_trade="No expiration 5–21 days out")
            return out
        exp, dte = chosen
        calls, puts = dp.get_option_chain(ticker, exp)
        hist = _cached_daily(dp, "history", ticker, lambda: dp.get_historical(ticker, months=6))
        ind = calculate_full_indicators(hist).snapshot
        sup, res = find_support_resistance(hist, quote.price)
        regime = classify_regime(ind, sup, res)
        iv = _atm_iv(puts + calls, quote.price)
        em = (
            quote.price * iv * math.sqrt(dte / 365) if iv > 0
            else ind.atr_14 * math.sqrt(dte)
        )
        out.update(
            regime=regime.primary.value, downtrend=regime.trade_bias == "skip",
            iv=iv, iv_rank=_resolve_iv_rank(ticker, hist, iv)[0],
            em_pct=em / quote.price if quote.price else 0.0,
            result=best_weekly(
                ticker, side, puts if side == "put" else calls, quote.price,
                exp, dte, ind, regime, sup, res, expected_move=em,
                earnings_date=_resolve_earnings(dp, ticker, quote),
                cost_basis=basis,
            ),
        )
    except Exception as exc:  # noqa: BLE001 — shown as the row's reason
        out["result"] = WeeklyResult(no_trade=f"Data unavailable ({exc})")
    return out


def _scan_all(dp, side: str, tickers: dict[str, Optional[float]]) -> list[dict]:
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(lambda kv: _scan(dp, kv[0], side, kv[1]), tickers.items()))


def _score(d: dict, p: WeeklyPick, changes, history, weights) -> float:
    return combine({
        "technical": regime_factor(d["regime"], d["downtrend"]),
        "support": support_factor(p.otm_pct, d["em_pct"], p.near_level),
        "premium": 0.7 * min(p.annualized / 0.60, 1.0) * 100 + 0.3 * d["iv_rank"],
        "history": history.get(p.ticker),
        "market": market_factor(p.ticker, changes),
        "delta": p.prob_otm * 100 if p.prob_otm is not None else None,
        "liquidity": max(0.0, 1 - ((p.ask - p.bid) / ((p.ask + p.bid) / 2)) / 0.15) * 100,
    }, weights).score


_COLUMNS = {
    "Score": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
    "Stock": st.column_config.NumberColumn(format="$%.2f"),
    "Strike": st.column_config.NumberColumn(format="$%g"),
    "Bid": st.column_config.NumberColumn(format="$%.2f"),
    "OTM %": st.column_config.NumberColumn(format="%.1f"),
    "Delta": st.column_config.NumberColumn(format="%.2f"),
    "Chance OTM %": st.column_config.NumberColumn(format="%.0f"),
    "Annualized %": st.column_config.NumberColumn(format="%.0f"),
    "Basis if assigned": st.column_config.NumberColumn(format="$%.2f"),
    "Exit price if called": st.column_config.NumberColumn(format="$%.2f"),
    "Max risk / contract": st.column_config.NumberColumn(
        format="$%,.0f", help="Loss if the stock went to zero.",
    ),
    "Your record": st.column_config.TextColumn(
        help="Your closed trades of this kind in your activity files. Option "
        "premium only. \"Few\" means under 20 trades, too few to trust.",
    ),
    "Buy back at": st.column_config.NumberColumn(format="$%.2f", help="50% profit."),
}


def _show(rows: list[tuple[float, dict]], side: str, sizes: dict[str, tuple[Optional[int], str, str]]) -> None:
    table = []
    mine = personal_data.my_records("Wheel CSP" if side == "put" else "Covered call")
    for score, d in rows:
        p: WeeklyPick = d["result"].pick
        n, why, where = sizes.get(p.ticker, (None, "", ""))
        row = {
            "Ticker": p.ticker, "Score": score,
            **({"Your record": (
                record_text(mine[p.ticker]) if p.ticker in mine else "none yet"
            )} if mine else {}),
            "Stock": p.price,
            "Strike": p.strike, "Expires": p.expiration, "DTE": p.dte,
            "Bid": p.bid, "Contracts": n,
            "Annualized %": p.annualized * 100,
            "Chance OTM %": p.prob_otm * 100 if p.prob_otm is not None else None,
            ("Basis if assigned" if side == "put" else "Exit price if called"): p.basis,
            "Buy back at": p.buyback_at, "Delta": p.delta,
            "OTM %": p.otm_pct * 100,
        }
        if side == "put":
            row["Max risk / contract"] = p.max_risk
        row["Account"] = where
        row["Contracts limited by"] = why
        table.append(row)
    st.dataframe(
        pd.DataFrame(table), hide_index=True, use_container_width=True,
        column_config=_COLUMNS,
    )


def _results(key: str, side: str, sizes_for) -> None:
    data: Optional[dict] = st.session_state.get(key)
    if not data:
        return
    history = personal_data.history_scores(
        "Wheel CSP" if side == "put" else "Covered call"
    )
    weights = load_settings()["weights"]
    rows = sorted(
        ((_score(d, d["result"].pick, data["changes"], history, weights), d)
         for d in data["rows"] if d["result"].pick),
        key=lambda x: -x[0],
    )
    st.caption(f"Scanned {data['at']} ET. Prices are bids.")
    if rows:
        _show(rows, side, {d["ticker"]: sizes_for(d["result"].pick) for _, d in rows})
    else:
        st.info("Nothing passes the wheel filters right now.")
    skipped = [d for d in data["rows"] if not d["result"].pick]
    if skipped:
        st.caption("No trade: " + "  ·  ".join(
            f"**{d['ticker']}** {d['result'].no_trade}" for d in skipped
        ))


def _run(dp, key: str, side: str, tickers: dict[str, Optional[float]]) -> None:
    with st.spinner(f"Scanning {len(tickers)} tickers…"):
        st.session_state[key] = {
            "rows": _scan_all(dp, side, tickers), "changes": fetch_changes(dp),
            "at": datetime.now(_MARKET_TZ).strftime("%I:%M %p").lstrip("0"),
        }


def render_weekly_puts(dp) -> None:
    household = personal_data.household()
    if "wheel_watchlist_raw" not in st.session_state:
        try:
            saved = store.get_pref(_PREF)
        except Exception:  # noqa: BLE001
            saved = None
        st.session_state["wheel_watchlist_raw"] = ", ".join(saved or WHEEL_WATCHLIST)
    raw = st.text_input("Stocks you'd be glad to own", key="wheel_watchlist_raw")
    entered = _parse_watchlist(raw)
    watchlist = [t for t in entered if t not in DAY_TRADE_ONLY]
    blocked = [t for t in entered if t in DAY_TRADE_ONLY]
    if blocked:
        st.warning(f"{', '.join(blocked)}: day trade only, so left out of the wheel.")
    if st.button("Scan weekly puts", type="primary", disabled=not watchlist):
        try:
            store.set_pref(_PREF, watchlist)
        except Exception:  # noqa: BLE001
            pass
        _run(dp, "wheel_puts", "put", {t: None for t in watchlist})
    if household is None:
        st.caption("Load your positions on the Positions tab to see how many contracts fit.")

    def size(p: WeeklyPick):
        if household is None:
            return None, "", ""
        fit = max_contracts(household, p.ticker, p.strike)
        return fit.contracts, fit.limit, fit.account
    _results("wheel_puts", "put", size)


def render_covered_calls(dp) -> None:
    holdings, as_of = personal_data.holdings()
    if not holdings:
        st.info("Load your positions on the Positions tab to scan calls on your shares.")
        return
    _, friday = trading_week(datetime.now(_MARKET_TZ))
    c = st.columns(2)
    share = c[0].slider(
        "Write calls on at most this much of each holding", 10, 100, 50, step=10,
        format="%d%%", help="The rest keeps its full upside.",
    )
    soon = c[1].toggle(
        "Include shares whose calls expire this week", True,
        help=f"Counts calls expiring by {friday:%b %d} as gone. Close or let "
             "them expire before you sell the new one.",
    )
    held = call_room(holdings, friday if soon else None)
    if not held:
        st.info("Every 100-share lot already has a call on it.")
        return
    st.caption(
        f"From your positions as of {as_of or 'an unknown date'}. Strikes stay above "
        "your highest average cost across the accounts that hold the shares."
    )
    unknown = [t for t, r in held.items() if r.cost is None]
    if unknown:
        st.caption(
            f"No average cost in the file for {', '.join(unknown)}, so the "
            "below-cost check can't run for them. Check the strike yourself."
        )
    if st.button(f"Scan calls on {len(held)} holdings", type="primary"):
        _run(dp, "wheel_calls", "call", {t: r.cost for t, r in held.items()})

    def size(p: WeeklyPick):
        room = held.get(p.ticker)
        if room is None:
            return 0, "no free lots", ""
        lots = room.free + room.freeing
        why = f"{share}% of {lots} lots"
        if room.freeing:
            why += f", {room.freeing} still covered until this week's expiration"
        return int(lots * share / 100), why, ", ".join(room.accounts)
    _results("wheel_calls", "call", size)
