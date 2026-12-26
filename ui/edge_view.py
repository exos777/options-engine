"""My Edge tab — what your own closed trades say, from Fidelity activity."""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from portfolio.edge import (
    MIN_SAMPLE, EdgeStats, MatchResult, RoundTrip, breakdown, dte_bucket, summarize,
)
from portfolio.edge_rules import rules, stop_comparison
from portfolio.fidelity_import import Fill
from scoring.entry_signal import STOP_MULTIPLE
from ui import personal_data
from ui.style import signed

_STRATEGIES = ["Day-trade CSP", "Wheel CSP", "Covered call"]


def _render_rules(trades: list[RoundTrip]) -> None:
    st.markdown("#### What your own trades say")
    found = rules(trades, STOP_MULTIPLE)
    if not found:
        st.info(f"Nothing stands out yet in {len(trades)} closed trades.")
        return
    for r in found:
        st.markdown(
            f'<div class="desk-card"><div class="desk-top">'
            f'<span class="desk-main">{escape(r.title)}</span>'
            f'<span class="desk-sub">{escape(r.evidence)}</span></div>'
            f'<div class="desk-why" style="margin-bottom:0">{escape(r.detail)}</div></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        f"From {len(trades)} trades closed {min(t.closed for t in trades):%b %d, %Y} "
        f"to {max(t.closed for t in trades):%b %d, %Y}. These describe the past. "
        "They aren't a tested edge."
    )


def nothing_to_score(fills: list[Fill], match: MatchResult) -> str:
    """Why loaded activity produced no results, and what to upload instead."""
    first, last = fills[0].trade_date, fills[-1].trade_date
    span = f"{first:%b %d}" if first == last else f"{first:%b %d} to {last:%b %d}"
    if match.unmatched_closes:
        why = (
            f"It shows {match.unmatched_closes} contracts ending, but not the sales "
            "that opened them, so there is no profit or loss to work out."
        )
    elif match.still_open:
        why = f"It shows {match.still_open} contracts sold, and none have ended yet."
    else:
        why = "It has no options you sold."
    return (
        f"**Your activity is loaded: {len(fills)} option entries, {span}.** {why} "
        "Download activity again with a longer date range, such as the past 90 "
        "days, and add it on the Positions tab. Files add up, and overlaps count once."
    )


def _table(stats: list[EdgeStats], first: str) -> None:
    st.dataframe(
        pd.DataFrame([{
            first: s.label, "Trades": s.trades, "Win %": s.win_rate * 100,
            "Win % to break even": (
                s.breakeven_win_rate * 100 if s.breakeven_win_rate else None
            ),
            "Net P&L": s.total_pnl, "Per trade": s.expectancy,
            "Avg win": s.avg_win, "Avg loss": s.avg_loss, "Worst": s.worst,
            "Profit factor": s.profit_factor,
            "Evidence": "usable" if s.enough_data else f"too few (under {MIN_SAMPLE})",
        } for s in stats]),
        hide_index=True, use_container_width=True,
        column_config={
            "Win %": st.column_config.NumberColumn(format="%.0f"),
            "Win % to break even": st.column_config.NumberColumn(
                format="%.0f", help="At this average win and loss.",
            ),
            **{k: st.column_config.NumberColumn(format="$%,.0f") for k in (
                "Net P&L", "Per trade", "Avg win", "Avg loss", "Worst")},
            "Profit factor": st.column_config.NumberColumn(
                format="%.2f", help="Dollars won per dollar lost. Blank = no losses yet.",
            ),
        },
    )


def render_edge() -> None:
    trades, match = personal_data.matched_history()
    if match is None:
        st.info(
            "Upload your Fidelity activity on the Positions tab to see which of "
            "your trades really pay."
        )
        return
    if not trades:
        st.warning(nothing_to_score(personal_data.fills(), match))
        return

    _render_rules(trades)
    st.markdown("#### By strategy")
    _table(breakdown(trades, lambda t: t.strategy), "Strategy")

    chosen = st.segmented_control(
        "Look closer at", _STRATEGIES, default=_STRATEGIES[0], key="edge_strategy",
    ) or _STRATEGIES[0]
    mine = [t for t in trades if t.strategy == chosen]
    if not mine:
        st.info(f"No {chosen} trades in these files.")
        return
    total = summarize(chosen, mine)
    c = st.columns(4)
    c[0].metric("Net P&L", signed(total.total_pnl))
    c[1].metric("Win rate", f"{total.win_rate:.0%}", f"{total.trades} trades", delta_color="off", delta_arrow="off")
    c[2].metric("Average win", f"${total.avg_win:,.0f}")
    c[3].metric("Average loss", f"${total.avg_loss:,.0f}")

    # Same-day puts have this as a rule above. A call's loss is partly the
    # stock's gain, so a stop comparison would mislead there.
    n, lost, capped = stop_comparison(mine, STOP_MULTIPLE)
    if n and chosen == "Wheel CSP":
        st.warning(
            f"**{n} trades were bought back for more than {STOP_MULTIPLE:g}× the "
            f"credit.** They lost ${lost:,.0f}. Clean fills at the stop would have "
            f"lost ${capped:,.0f}. This leaves out winners that might also have "
            "been stopped, which the export can't show.".replace("$", "\\$"),
            icon="🛑",
        )
    st.markdown("#### By ticker")
    _table(breakdown(mine, lambda t: t.ticker), "Ticker")
    st.markdown("#### By days to expiration when sold")
    _table(breakdown(mine, dte_bucket), "Sold at")

    st.markdown("#### Five worst trades")
    st.dataframe(
        pd.DataFrame([{
            "Sold": t.opened, "Closed": t.closed, "Ticker": t.ticker,
            "Strike": t.symbol.strike, "Expires": t.symbol.expiration,
            "Contracts": t.contracts, "Credit": t.credit, "Paid to close": t.debit,
            "P&L": t.pnl,
        } for t in sorted(mine, key=lambda t: t.pnl)[:5]]),
        hide_index=True, use_container_width=True,
        column_config={
            "Strike": st.column_config.NumberColumn(format="$%g"),
            **{k: st.column_config.NumberColumn(format="$%,.0f") for k in (
                "Credit", "Paid to close", "P&L")},
        },
    )
    st.caption(
        f"Left out: {match.still_open} contracts still open, "
        f"{match.unmatched_closes} closed contracts whose sale is older than these "
        f"files, {match.long_option_fills} bought-option fills. Assigned puts count "
        "premium only; the share gain or loss is separate. Fidelity gives dates, "
        "not times, so entry conditions and worst drawdown aren't available."
    )
