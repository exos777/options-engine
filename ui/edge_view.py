"""My Edge tab — what your own closed trades say, from Fidelity activity."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from portfolio.edge import (
    MIN_SAMPLE, EdgeStats, RoundTrip, breakdown, dte_bucket, summarize,
)
from portfolio.fidelity_import import decode
from scoring.entry_signal import STOP_MULTIPLE
from ui import personal_data
from ui.risk_view import privacy_note
from ui.style import signed

_STRATEGIES = ["Day-trade CSP", "Wheel CSP", "Covered call"]


def stop_comparison(trades: list[RoundTrip]) -> tuple[int, float, float]:
    """
    (trades past the stop, what they lost, what a clean fill at the stop
    would have lost). A trade is past the stop when it was bought back for
    more than STOP_MULTIPLE × its credit.
    """
    past = [t for t in trades if t.credit > 0 and t.debit > STOP_MULTIPLE * t.credit]
    return (
        len(past), sum(-t.pnl for t in past),
        sum((STOP_MULTIPLE - 1) * t.credit for t in past),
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


def _render_upload() -> None:
    files = personal_data.activity_files()
    with st.expander("Activity files", expanded=not files):
        c = st.columns([3, 2])
        ups = c[0].file_uploader(
            "Fidelity activity exports (CSV)", type="csv",
            accept_multiple_files=True, key="edge_upload",
        )
        account = c[1].text_input(
            "Account name, for a single-account file",
            help="Use the same name for files of the same account, so "
                 "overlapping exports aren't counted twice.",
        )
        if ups and st.button("Add to my history", type="primary"):
            for up in ups:
                try:
                    n = personal_data.add_activity(up.name, account, decode(up.getvalue()))
                    st.toast(f"{up.name}: {n} option fills")
                except ValueError as exc:
                    st.error(f"{up.name}: {exc}")
            st.rerun()
        for f in files:
            st.caption(f"Loaded: {f['name']}")
        privacy_note()
        if files and st.button("Remove my history"):
            personal_data.clear_activity()
            st.rerun()


def render_edge() -> None:
    _render_upload()
    trades, match = personal_data.matched_history()
    if not trades or match is None:
        st.info("Upload Fidelity activity to see which of your trades really pay.")
        return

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

    n, lost, capped = stop_comparison(mine)
    if n:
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
