"""
Day Trade desk — sell a put into a dip, buy it back the same day.

Top to bottom, in the order a trading day runs:
    status strip     clock, market, today's P&L against the loss limit
    open trades      MANAGE / EXIT on puts sold today
    signal board     the best-scoring puts, each with a live entry signal
    full scan        every ticker, sortable

The scan (quotes, chains, scoring) runs on request. The signal board pulls
fresh 5-minute bars for the shortlist only, and can refresh every minute.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from html import escape
from typing import Optional

import pandas as pd
import streamlit as st

from data import store
from indicators.intraday import IntradayView, build_intraday_view
from portfolio.day_pnl import DayBook, OpenDayTrade, build_day_book, loss_limit_hit
from portfolio.edge import EdgeStats
from portfolio.edge_rules import record_text
from portfolio.household import HouseholdReport, max_contracts
from portfolio.models import Trade, TradeAction
from scoring.entry_signal import (
    MIN_PULLBACK_ATR, PROFIT_TARGET, STOP_MULTIPLE, Signal, SignalResult, entry_signal,
    position_signal,
)
from scoring.opportunity import (
    DEFAULT_WEIGHTS, FACTORS, OpportunityScore, combine, market_factor,
    regime_factor, support_factor,
)
from ui import personal_data
from ui.scanner import (
    _MARKET_TZ, DAY_TRADE_ONLY, DAY_WATCHLIST, ScanRow, _event_banner,
    _load_saved_watchlist, _parse_watchlist, _save_watchlist, _session_note,
    apply_iv_floor, render_alternatives, scan_watchlist,
)
from ui.style import AMBER, GREEN, GREY, RED, SIGNAL_COLOR, cell, pill, signed

_STRATEGY = "Day-trade CSP"
SHORTLIST = 10
MARKET_TICKERS = ("QQQ", "SPY", "SMH")
_SETTINGS_KEY = "day.settings"
_SCAN_STALE = timedelta(minutes=5)
_DEFAULTS = {
    "contracts": 10, "loss_limit": 10_000, "skip_0dte": True,
    "min_iv_rank": 30, "weights": dict(DEFAULT_WEIGHTS),
}
_SIGNAL_ORDER = {
    Signal.ENTRY: 0, Signal.WATCH: 1, Signal.WAIT: 2, Signal.INVALIDATED: 3,
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def now_et() -> datetime:
    return datetime.now(_MARKET_TZ)


def load_settings() -> dict:
    saved = st.session_state.get(_SETTINGS_KEY) or {}
    if not saved and personal_data.can_save():
        try:
            saved = store.get_pref(_SETTINGS_KEY, {}) or {}
        except Exception:  # noqa: BLE001
            saved = {}
    out = {**_DEFAULTS, **saved}
    out["weights"] = {**DEFAULT_WEIGHTS, **(saved.get("weights") or {})}
    return out


def fetch_views(
    dp, tickers: list[str], now: datetime,
) -> dict[str, Optional[IntradayView]]:
    """Intraday view per ticker, in parallel. None = no usable data."""
    def one(t: str) -> Optional[IntradayView]:
        try:
            return build_intraday_view(dp.get_intraday(t), now)
        except Exception:  # noqa: BLE001 — shown as "no intraday data"
            return None
    unique = list(dict.fromkeys(tickers))
    if not unique:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(unique))) as pool:
        return dict(zip(unique, pool.map(one, unique)))


def fetch_changes(dp) -> dict[str, float]:
    out = {}
    for t in MARKET_TICKERS:
        try:
            out[t] = dp.get_quote(t).change_pct
        except Exception:  # noqa: BLE001
            continue
    return out


def score_row(
    row: ScanRow, changes: dict[str, float], history: dict[str, float],
    weights: dict[str, float],
) -> OpportunityScore:
    """Seven-factor opportunity score from a finished scan row."""
    em_pct = row.expected_move / row.price if row.price else 0.0
    return combine({
        "technical": regime_factor(row.regime_label, row.downtrend),
        "support": support_factor(row.distance_pct, em_pct, row.support is not None),
        # Decay after the spread is what a same-day seller is paid for;
        # 0.5% of collateral in a session is full marks. IV rank shares it.
        "premium": 0.7 * min(row.edge_pct / 0.005, 1.0) * 100 + 0.3 * row.iv_rank,
        "history": history.get(row.ticker),
        "market": market_factor(row.ticker, changes),
        "delta": (1 - row.delta) * 100 if row.delta is not None else None,
        "liquidity": max(0.0, 1 - row.spread_pct / 0.10) * 100,
    }, weights)


def is_down_enough(row: ScanRow) -> bool:
    """Down on the day by about the pullback an entry needs."""
    drop = row.price - row.price / (1 + row.change_pct)
    return row.daily_atr > 0 and -drop >= MIN_PULLBACK_ATR * row.daily_atr


def shortlist(
    scored: list[tuple[ScanRow, OpportunityScore]], size: int = SHORTLIST,
) -> list[tuple[ScanRow, OpportunityScore]]:
    """
    Names to watch live: the best-scoring ones that have sold off, then the
    best of the rest. Score alone would fill the board with calm stocks,
    and an entry needs a dip. *scored* must be best first.
    """
    good = [p for p in scored if p[0].tradeable]
    down = [p for p in good if is_down_enough(p[0])]
    calm = [p for p in good if not is_down_enough(p[0])]
    return (down + calm)[:size]


def _live_book(dp, today: date) -> tuple[DayBook, dict[str, float], dict[str, float]]:
    """Tracked day trades with live marks and spots."""
    try:
        book = build_day_book(personal_data.day_fills(), today)
    except Exception:  # noqa: BLE001
        return DayBook(), {}, {}
    marks: dict[str, float] = {}
    spots: dict[str, float] = {}
    for o in book.open:
        try:
            spots[o.ticker] = dp.get_quote(o.ticker).price
            calls, puts = dp.get_option_chain(o.ticker, o.expiration.isoformat())
            chain = puts if o.option_type == "put" else calls
            match = next((c for c in chain if abs(c.strike - o.strike) < 1e-6), None)
            if match and match.ask > 0:
                marks[o.key] = match.ask        # what buying back costs
        except Exception:  # noqa: BLE001
            continue
    return book, marks, spots


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _render_settings(settings: dict) -> tuple[dict, list[str]]:
    with st.expander("Settings and watchlist"):
        c = st.columns(4)
        contracts = c[0].number_input(
            "Contracts per trade", 1, 500, int(settings["contracts"]), step=1,
            help="Every dollar figure on the cards uses this size.",
        )
        loss_limit = c[1].number_input(
            "Daily loss limit ($)", 0, 1_000_000, int(settings["loss_limit"]),
            step=1000,
            help="When the trades you track here lose this much today, every entry "
                 "signal turns to WAIT. 0 turns it off.",
        )
        min_iv = c[2].slider("Min IV rank", 0, 80, int(settings["min_iv_rank"]), step=5)
        skip = c[3].toggle(
            "Skip same-day expirations", bool(settings["skip_0dte"]),
            help="Uses the next expiration (usually 1–2 days) and still "
                 "closes today. Same-day puts go straight to full loss when "
                 "the stock drops late.",
        )
        st.markdown("**Score weights**")
        cols = st.columns(len(FACTORS))
        weights = {
            k: cols[i].number_input(
                label, 0, 100, int(settings["weights"][k]), step=5, key=f"day_w_{k}",
            )
            for i, (k, label) in enumerate(FACTORS.items())
        }
        st.caption("Starting weights from your platform spec. Not yet validated.")

        if "scanner_watchlist_raw" not in st.session_state:
            st.session_state["scanner_watchlist_raw"] = ", ".join(_load_saved_watchlist())
        raw = st.text_area("Watchlist", key="scanner_watchlist_raw", height=90)
        st.button(
            f"Restore the {len(DAY_WATCHLIST)}-name list",
            on_click=lambda: st.session_state.update(
                scanner_watchlist_raw=", ".join(DAY_WATCHLIST)
            ),
        )
    watchlist = _parse_watchlist(raw)
    if watchlist and watchlist != st.session_state.get("scanner_watchlist_saved"):
        _save_watchlist(watchlist)
        st.session_state["scanner_watchlist_saved"] = watchlist
    new = {
        "contracts": int(contracts), "loss_limit": int(loss_limit),
        "min_iv_rank": min_iv, "skip_0dte": skip, "weights": weights,
    }
    st.session_state[_SETTINGS_KEY] = new
    if new != settings and personal_data.can_save():
        try:
            store.set_pref(_SETTINGS_KEY, new)
        except Exception:  # noqa: BLE001
            pass
    return new, watchlist


def _render_status(
    changes: dict[str, float], book: DayBook, day_total: float, limit: float,
    now: datetime,
) -> None:
    c = st.columns([1.1, 1, 1, 1, 1.5])
    c[0].metric("New York time", now.strftime("%I:%M %p").lstrip("0"))
    for col, t in zip(c[1:4], MARKET_TICKERS):
        col.metric(t, f"{changes[t]:+.2%}" if t in changes else "no quote")
    c[4].metric(
        f"Tracked today (limit −${limit:,.0f})" if limit
        else "Tracked today (no loss limit)",
        signed(day_total),
    )
    if loss_limit_hit(day_total, limit):
        st.error(
            f"Daily loss limit reached ({signed(day_total)}). New entries are "
            "off for today. Close what's open; don't add and don't roll.",
            icon="🛑",
        )


def _render_open(
    book: DayBook, marks: dict[str, float], spots: dict[str, float], now: datetime,
) -> None:
    if not book.open:
        return
    st.markdown("#### Open day trades")
    for o in book.open:
        mark = marks.get(o.key)
        res = position_signal(
            credit=o.avg_credit, mark=mark, spot=spots.get(o.ticker),
            strike=o.strike, now=now,
        )
        if o.overnight:
            res = SignalResult(
                Signal.EXIT, "Held past the day you sold it. Close it, or "
                "decide you want the shares.",
            )
        pnl = o.open_pnl(mark) if mark is not None else None
        grid = "".join([
            cell("Sold at", f"${o.avg_credit:.2f}"),
            cell("Buy back now", f"${mark:.2f}" if mark is not None else "no quote"),
            cell("Open P&L", signed(pnl) if pnl is not None else "unknown",
                 "" if pnl is None else GREEN if pnl >= 0 else RED),
            cell("Take profit", f"${o.avg_credit * (1 - PROFIT_TARGET):.2f}"),
            cell("Stop", f"${o.avg_credit * STOP_MULTIPLE:.2f}"),
        ])
        warn = (
            f'<div class="desk-sub" style="color:{AMBER};margin-top:6px">'
            f"Added at a higher price {o.adds_at_higher_price} time(s). That is "
            "adding to a position moving against you.</div>"
            if o.adds_at_higher_price else ""
        )
        st.markdown(
            f'<div class="desk-card"><div class="desk-top">'
            f"{pill(res.signal.value, SIGNAL_COLOR[res.signal.value])}"
            f'<span class="desk-tkr">{escape(o.ticker)}</span>'
            f'<span class="desk-main">{o.contracts}× ${o.strike:g} '
            f"{o.option_type}, exp {o.expiration:%b %d}</span></div>"
            f'<div class="desk-why">{escape(res.reason)}</div>'
            f'<div class="desk-grid">{grid}</div>{warn}</div>',
            unsafe_allow_html=True,
        )
        _render_close(o, mark, now.date())


def _record(trade: Trade) -> None:
    try:
        personal_data.add_day_fill(trade)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Not saved: {exc}")
        return
    st.rerun(scope="fragment")


def _render_close(o: OpenDayTrade, mark: Optional[float], today: date) -> None:
    with st.popover("I closed it"):
        with st.form(f"day_close_{o.key}", border=False):
            qty = st.number_input("Contracts", 1, o.contracts, o.contracts)
            price = st.number_input(
                "Bought back at ($)", 0.0, value=round(mark or 0.0, 2), step=0.05,
                help="Use 0 if it expired worthless.",
            )
            if st.form_submit_button("Save", type="primary"):
                _record(Trade(
                    trade_date=today, ticker=o.ticker, action=TradeAction.BUY_TO_CLOSE,
                    quantity=int(qty), price=float(price), option_type=o.option_type,
                    strike=o.strike, expiration=o.expiration,
                ))


def _render_undo(slot) -> None:
    try:
        fills = personal_data.day_fills()
    except Exception:  # noqa: BLE001
        return
    if not fills:
        return
    t = fills[-1]
    verb = "sold" if t.action == TradeAction.SELL_TO_OPEN else "closed"
    if slot.button(
        f"Undo: {verb} {t.quantity}× {t.ticker} ${t.strike:g} at ${t.price:.2f}",
        key="day_undo", help="Removes the last entry you recorded.",
    ):
        personal_data.undo_day_fill()
        st.rerun(scope="fragment")


def _sold_form(
    key: str, today: date, contracts: int, ticker: str = "", strike: float = 0.0,
    expiration: Optional[date] = None, price: float = 0.0,
) -> None:
    """Record a put you sold at your broker, so the app can watch it."""
    with st.form(key, border=False):
        c = st.columns(2)
        ticker = c[0].text_input("Ticker", ticker).strip().upper()
        strike = c[1].number_input("Strike ($)", 0.0, value=float(strike), step=1.0)
        expiration = st.date_input("Expires", expiration or today, min_value=today)
        c = st.columns(2)
        qty = c[0].number_input("Contracts", 1, 1000, contracts)
        price = c[1].number_input("Sold at ($)", 0.0, value=float(price), step=0.05)
        if st.form_submit_button("Watch this trade", type="primary"):
            if not ticker or strike <= 0 or price <= 0:
                st.error("Enter the ticker, strike and price you sold at.")
                return
            _record(Trade(
                trade_date=today, ticker=ticker, action=TradeAction.SELL_TO_OPEN,
                quantity=int(qty), price=float(price), option_type="put",
                strike=float(strike), expiration=expiration,
            ))


def _render_card(
    row: ScanRow, res: SignalResult, score: OpportunityScore,
    view: Optional[IntradayView], contracts: int,
    household: Optional[HouseholdReport], scan_stale: bool, mine: str = "",
) -> None:
    n = contracts
    assignment = (row.strike or 0) * 100 * n
    signal = res.signal
    reason = res.reason
    if signal == Signal.ENTRY and scan_stale:
        signal = Signal.WATCH
        reason = "Entry looks confirmed, but the option price is over 5 minutes old. Rescan."

    share = (
        f" ({household.pct(assignment):.0%} of household)" if household else ""
    )
    chg_color = GREEN if row.change_pct >= 0 else RED
    tag = pill("day trade only", GREY) if row.ticker in DAY_TRADE_ONLY else ""
    grid = "".join([
        cell("Bid / ask", f"${row.bid:.2f} / ${row.ask:.2f}"),
        cell(f"Credit, {n} contracts", f"${row.bid * 100 * n:,.0f}"),
        cell("Take profit at", f"${row.bid * (1 - PROFIT_TARGET):.2f}"),
        cell("Stop at", f"${row.bid * STOP_MULTIPLE:.2f}"),
        cell("Loss at stop", f"−${row.bid * (STOP_MULTIPLE - 1) * 100 * n:,.0f}", RED),
        cell("Wrong if stock under",
             f"${res.invalidation:,.2f}" if res.invalidation else "no level"),
        cell("If assigned", f"${assignment:,.0f}{share}"),
        cell("Chance OTM", f"{1 - row.delta:.0%}" if row.delta is not None else "unknown"),
        cell("IV", f"{row.atm_iv:.0%}, rank {row.iv_rank:.0f}"
             + ("" if row.iv_rank_source == "iv" else " est.")),
        cell("Score", f"{score.score:.0f}"
             + (f" on {score.coverage:.0%} of data" if score.coverage < 0.995 else "")),
    ])
    checks = ""
    if res.confirmed or res.missing:
        checks = (
            '<div class="desk-sub" style="margin-top:8px">'
            + "  ".join(f'<span style="color:{GREEN}">✓ {escape(x)}</span>' for x in res.confirmed)
            + "  " + "  ".join(f"<span>○ {escape(x)}</span>" for x in res.missing)
            + "</div>"
        )
    st.markdown(
        f'<div class="desk-card">{_event_banner(row)}<div class="desk-top">'
        f"{pill(signal.value, SIGNAL_COLOR[signal.value])}"
        f'<span class="desk-tkr">{escape(row.ticker)}</span>'
        f'<span class="desk-main">Sell ${row.strike:g} put, exp '
        f"{date.fromisoformat(row.expiration):%a %b %d}</span>"
        f'<span class="desk-sub">stock ${row.price:,.2f} '
        f'<span style="color:{chg_color}">{row.change_pct:+.1%}</span>, '
        f"strike {row.distance_pct:.1%} below</span>{tag}</div>"
        f'<div class="desk-why">{escape(reason)}</div>'
        f'<div class="desk-grid">{grid}</div>{checks}{_mine_html(mine)}</div>',
        unsafe_allow_html=True,
    )
    left, right = st.columns([5, 1.2])
    with left.expander(f"Why {row.ticker}: strikes, score, chart levels"):
        _render_detail(row, score, view, household)
    with right.popover("I sold this", use_container_width=True):
        _sold_form(
            f"day_sold_{row.ticker}", now_et().date(), n, row.ticker, row.strike,
            date.fromisoformat(row.expiration), row.bid,
        )


def _my_record(mine: dict[str, EdgeStats], ticker: str) -> str:
    """Your own same-day results on this ticker; "" when none are loaded."""
    if not mine:
        return ""
    s = mine.get(ticker)
    return record_text(s, _STRATEGY) if s else "no same-day puts on this one yet"


def _mine_html(text: str) -> str:
    if not text:
        return ""
    return f'<div class="desk-sub" style="margin-top:8px"><b>You:</b> {escape(text)}</div>'


def _render_line(
    row: ScanRow, res: SignalResult, score: OpportunityScore, mine: str = "",
) -> None:
    """One line for a setup with nothing to do yet."""
    st.markdown(
        f'<div class="desk-line">{pill(res.signal.value, SIGNAL_COLOR[res.signal.value])}'
        f'<span class="desk-main">{escape(row.ticker)}</span>'
        f'<span class="desk-sub">${row.price:,.2f} {row.change_pct:+.1%}, '
        f"${row.strike:g} put at ${row.bid:.2f}, score {score.score:.0f}</span>"
        f'<span class="desk-main" style="font-size:14px;font-weight:400">'
        f"{escape(res.reason)}</span>"
        + (f'<span class="desk-sub"><b>You:</b> {escape(mine)}</span>' if mine else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def _render_detail(
    row: ScanRow, score: OpportunityScore, view: Optional[IntradayView],
    household: Optional[HouseholdReport],
) -> None:
    if row.alternatives:
        render_alternatives(row)
    st.markdown("**Score, factor by factor**  \n" + "  ·  ".join(
        f"{FACTORS[k]} {v:.0f}" if v is not None else f"{FACTORS[k]} no data"
        for k, v in score.factors.items()
    ))
    if view is not None:
        levels = {
            "VWAP": view.vwap, "Day low": view.day_low, "Day high": view.day_high,
            "Opening range low": view.opening_low,
            "Yesterday's low": view.prev_low, "Yesterday's high": view.prev_high,
        }
        text = "  ·  ".join(f"{k} {v:,.2f}" for k, v in levels.items() if v is not None)
        if view.rsi is not None:
            text += f"  ·  RSI {view.rsi:.0f}"
        if view.rel_volume is not None:
            text += f"  ·  Volume {view.rel_volume:.1f}× usual"
        st.markdown("**Intraday levels**  \n" + text)
    if row.put_prev_close:
        change = (row.bid + row.ask) / 2 / row.put_prev_close - 1
        high = f", high today ${row.put_day_high:.2f}" if row.put_day_high else ""
        st.markdown(
            f"**This put** is {change:+.0%} from yesterday's "
            f"${row.put_prev_close:.2f} close{high}."
        )
    if household is not None and row.strike:
        fit = max_contracts(household, row.ticker, row.strike)
        st.markdown(
            f"**Held to assignment**, your wheel limits would allow "
            f"{fit.contracts} contracts (limited by {fit.limit})."
        )


def _render_table(
    rows: list[tuple[ScanRow, OpportunityScore]], mine: dict[str, EdgeStats],
) -> None:
    good = [(r, s) for r, s in rows if r.tradeable]
    st.markdown("#### Full scan")
    st.dataframe(
        pd.DataFrame([{
            "Ticker": r.ticker, "Score": s.score,
            **({"Your record": (
                record_text(mine[r.ticker]) if r.ticker in mine else "none yet"
            )} if mine else {}),
            "Stock": r.price,
            "Chg %": r.change_pct * 100, "IV %": r.atm_iv * 100,
            "Strike": r.strike, "Expires": r.expiration, "OTM %": r.distance_pct * 100,
            "Bid": r.bid, "Ask": r.ask, "Spread %": r.spread_pct * 100,
            "Volume": r.volume, "Open int.": r.open_interest,
            "Decay today $": r.est_decay * 100, "Trend": r.regime_label,
            "Earnings": r.earnings_date if r.earnings_warning else "",
        } for r, s in good]),
        hide_index=True, use_container_width=True,
        column_config={
            "Score": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
            "Stock": st.column_config.NumberColumn(format="$%.2f"),
            "Chg %": st.column_config.NumberColumn(format="%.1f"),
            "IV %": st.column_config.NumberColumn(format="%.0f"),
            "Strike": st.column_config.NumberColumn(format="$%g"),
            "OTM %": st.column_config.NumberColumn(format="%.1f"),
            "Bid": st.column_config.NumberColumn(format="$%.2f"),
            "Ask": st.column_config.NumberColumn(format="$%.2f"),
            "Spread %": st.column_config.NumberColumn(format="%.0f"),
            "Decay today $": st.column_config.NumberColumn(format="$%,.0f"),
        },
    )
    rest = [r for r, _ in rows if not r.tradeable]
    if rest:
        with st.expander(f"{len(rest)} tickers with no trade"):
            st.dataframe(
                pd.DataFrame([{
                    "Ticker": r.ticker, "Reason": r.error or r.no_trade_reason,
                } for r in rest]),
                hide_index=True, use_container_width=True,
            )


# ---------------------------------------------------------------------------
# Live block
# ---------------------------------------------------------------------------

def _live_block(dp, settings: dict) -> None:
    now = now_et()
    changes = fetch_changes(dp)
    book, marks, spots = _live_book(dp, now.date())
    day_total = book.total(marks)
    _render_status(changes, book, day_total, settings["loss_limit"], now)
    _render_open(book, marks, spots, now)
    left, right, _ = st.columns([1.2, 2, 3])
    with left.popover("Track a put you sold", use_container_width=True):
        st.caption(
            "Adds it to Open day trades, with its exit alerts and loss limit."
            + ("" if personal_data.can_save() else
               " No password is set, so it's gone when you refresh the page.")
        )
        _sold_form("day_sold_any", now.date(), settings["contracts"])
    _render_undo(right)

    rows: Optional[list[ScanRow]] = st.session_state.get("scanner_results")
    if not rows:
        return
    scanned_at: datetime = st.session_state["scanner_scanned_at"]
    apply_iv_floor(rows, settings["min_iv_rank"])
    history = personal_data.history_scores(_STRATEGY)
    mine = personal_data.my_records(_STRATEGY)
    household = personal_data.household()
    scored = sorted(
        ((r, score_row(r, changes, history, settings["weights"])) for r in rows),
        key=lambda p: (not p[0].tradeable, -p[1].score),
    )
    short = shortlist(scored)
    views = fetch_views(dp, ["QQQ", *(r.ticker for r, _ in short)], now)
    limit_hit = loss_limit_hit(day_total, settings["loss_limit"])
    signals = [
        (r, s, entry_signal(
            views.get(r.ticker), now=now, daily_atr=r.daily_atr, strike=r.strike,
            market=views.get("QQQ"), loss_limit_hit=limit_hit,
        )) for r, s in short
    ]
    signals.sort(key=lambda p: (_SIGNAL_ORDER[p[2].signal], -p[1].score))

    ready = sum(1 for *_, res in signals if res.signal == Signal.ENTRY)
    st.markdown("#### Signal board")
    st.caption(
        f"{len(short)} of {len(rows)} names watched live, sold-off stocks first. "
        f"{ready} confirmed. "
        f"Options scanned {scanned_at.strftime('%I:%M %p').lstrip('0')} ET, "
        f"signals checked {now.strftime('%I:%M:%S %p').lstrip('0')} ET. "
        "Credits use the bid, which is what you'd actually get."
    )
    if not short:
        st.info("Nothing passes the filters right now. No trade is a valid answer.")
    # Full cards only where there is something to act on or watch.
    for r, s, res in signals:
        if res.signal in (Signal.ENTRY, Signal.WATCH):
            _render_card(
                r, res, s, views.get(r.ticker), settings["contracts"], household,
                scan_stale=now - scanned_at > _SCAN_STALE,
                mine=_my_record(mine, r.ticker),
            )
        else:
            _render_line(r, res, s, _my_record(mine, r.ticker))
    _render_table(scored, mine)


def render_day_desk(dp, live: bool = True) -> None:
    if not live:
        st.warning(
            "Tradier isn't connected, so prices are about 15 minutes late. "
            "Entry signals stay on WAIT until it is. See the sidebar."
        )
    if personal_data.can_save() and personal_data.storage_problem():
        st.warning(personal_data.storage_problem())
    settings, watchlist = _render_settings(load_settings())
    note, warn = _session_note()
    c = st.columns([1.4, 1.4, 4])
    scan = c[0].button(
        f"Scan {len(watchlist)} tickers", type="primary",
        use_container_width=True, disabled=not watchlist, key="scanner_scan_btn",
    )
    auto = c[1].toggle(
        "Refresh every minute", key="day_auto",
        help="Re-checks signals and open trades. Option prices update when you scan.",
    )
    (c[2].warning if warn else c[2].caption)(note)

    if scan:
        bar = st.progress(0.0, text="Scanning…")
        st.session_state["scanner_results"] = scan_watchlist(
            dp, watchlist, min_dte=1 if settings["skip_0dte"] else 0,
            progress_cb=lambda i, n: bar.progress(i / n, text=f"Scanned {i} of {n}"),
        )
        st.session_state["scanner_scanned_at"] = now_et()
        bar.empty()

    st.fragment(_live_block, run_every=60 if auto else None)(dp, settings)
    if not st.session_state.get("scanner_results"):
        st.info("Scan to fill the signal board.", icon="👆")
