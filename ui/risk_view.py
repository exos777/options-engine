"""Positions tab: Fidelity uploads, and the household if every short put were assigned."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from portfolio.fidelity_import import decode
from portfolio.household import HouseholdReport, max_contracts
from ui import personal_data

_MONEY = st.column_config.NumberColumn(format="$%,.0f")
_PCT = st.column_config.NumberColumn(format="%.1f%%")


def privacy_note() -> None:
    if personal_data.can_save():
        problem = personal_data.storage_problem()
        if problem:
            st.warning(problem)
        else:
            st.caption("Saved in this app's database, behind your password.")
    else:
        st.caption(
            "Kept in this browser session only and gone on refresh. Set "
            "APP_PASSWORD to lock the app, and uploads will be saved."
        )


def _render_files(names: list[str], as_of: str) -> None:
    files = personal_data.activity_files()
    ready = bool(names and files)
    with st.expander("Your Fidelity files", expanded=not ready):
        ups = st.file_uploader(
            "Drop in your positions and activity downloads (CSV)", type="csv",
            accept_multiple_files=True, key="fidelity_upload",
            help="The app works out which is which. New positions replace the "
                 "old ones. Activity files add up, and overlaps count once.",
        )
        account = st.text_input(
            "Account name, only if an activity file covers a single account",
            key="fidelity_account",
        )
        done = st.session_state.setdefault("fidelity_uploads_done", {})
        fresh = [u for u in ups or [] if u.file_id not in done]
        for up in fresh:
            try:
                done[up.file_id] = personal_data.add_file(
                    up.name, account, decode(up.getvalue()),
                )
            except ValueError as exc:
                done[up.file_id] = f"{up.name}: not loaded, {exc}"
            st.toast(done[up.file_id])
        if fresh:
            st.rerun()
        for up in ups or []:
            note = done[up.file_id]
            (st.error if "not loaded" in note else st.success)(note)
        st.caption(
            f"Positions: {as_of or 'date unknown'}" if names else "Positions: none yet"
        )
        st.caption("Activity: " + (", ".join(f["name"] for f in files) or "none yet"))
        privacy_note()
        c = st.columns([1, 1, 3])
        if names and c[0].button("Remove my positions"):
            personal_data.clear_positions()
            st.rerun()
        if files and c[1].button("Remove my activity"):
            personal_data.clear_activity()
            st.rerun()
    unplaced = personal_data.unplaced_files()
    if unplaced:
        st.warning(
            f"{', '.join(unplaced)} doesn't say which account it covers, so its "
            "trades may be counted twice. Remove your activity, then add the files "
            "again with that account's name typed in, exactly as Fidelity shows it."
        )
    newest = personal_data.stale_positions()
    if newest:
        st.warning(
            f"Your activity shows trades on {newest:%b %d}, after this positions "
            "file. Download positions again so Wheel and Roll match your account."
        )


def render_risk() -> None:
    names, as_of = personal_data.accounts()
    _render_files(names, as_of)
    if names:
        with st.expander("Limits and accounts"):
            s = personal_data.risk_settings()
            c = st.columns(2)
            wheel = c[0].slider(
                "All short puts, max % of household", 5, 50, round(s["wheel_cap"] * 100),
            )
            ticker = c[1].slider(
                "One ticker's puts, max % of household", 1, 20, round(s["ticker_cap"] * 100),
            )
            default = s["exclude"]
            if default is None:
                default = [a for a in names if a.startswith("529")]
            exclude = st.multiselect(
                "Leave these accounts out", names, [a for a in default if a in names],
            )
            personal_data.save_risk_settings({
                "wheel_cap": wheel / 100, "ticker_cap": ticker / 100, "exclude": exclude,
            })

    report = personal_data.household()
    if report is None:
        st.info("Upload your Fidelity positions to see household assignment risk.")
        return
    _render_report(report, as_of)


def _render_report(r: HouseholdReport, as_of: str) -> None:
    st.caption(f"Positions as of {as_of or 'an unknown date'}. Not live.")
    if r.calls_without_shares:
        st.warning(
            "This export has short calls but too few shares behind them for "
            f"{', '.join(r.calls_without_shares)}. Fidelity sometimes leaves "
            "covered shares out, which makes the household total here too low. "
            "Use the Portfolio Positions download instead.",
            icon="⚠️",
        )
    c = st.columns(4)
    c[0].metric("Household", f"${r.total:,.0f}")
    c[1].metric("Cash", f"${r.cash:,.0f}", f"{r.pct(r.cash):.1%}", delta_color="off", delta_arrow="off")
    c[2].metric(
        "Needed if all puts assigned", f"${r.put_obligation:,.0f}",
        f"{r.wheel_pct:.1%} of household, cap {r.wheel_cap:.0%}", delta_color="off",
        delta_arrow="off",
    )
    c[3].metric(
        "Room under the wheel cap",
        f"${max(r.total * r.wheel_cap - r.put_obligation, 0):,.0f}",
    )
    for b in r.breaches:
        st.error(b, icon="🛑")
    if not r.breaches:
        st.success("Every limit holds, even if all puts are assigned.")

    st.markdown("#### By ticker")
    st.dataframe(
        pd.DataFrame([{
            "Ticker": t.ticker, "Shares": t.shares, "Held": t.share_value,
            "Held %": r.pct(t.share_value) * 100,
            "Put obligation": t.put_obligation,
            "Puts %": r.pct(t.put_obligation) * 100,
            "% if assigned": r.pct(t.share_value + t.put_obligation) * 100,
            "Short calls": t.short_calls, "Free lots": t.uncovered_lots,
        } for t in r.tickers]),
        hide_index=True, use_container_width=True,
        column_config={
            "Shares": st.column_config.NumberColumn(format="%.0f"),
            "Held": _MONEY, "Held %": _PCT, "Put obligation": _MONEY, "Puts %": _PCT,
            "% if assigned": _PCT,
        },
    )
    st.markdown("#### By account")
    st.dataframe(
        pd.DataFrame([{
            "Account": a.account, "Value": a.value, "Cash": a.cash,
            "Put obligation": a.put_obligation, "Free cash": a.free_cash,
            "Short of cash by": a.shortfall,
        } for a in r.accounts]),
        hide_index=True, use_container_width=True,
        column_config={k: _MONEY for k in (
            "Value", "Cash", "Put obligation", "Free cash", "Short of cash by")},
    )

    st.markdown("#### Before you sell another put")
    c = st.columns(4)
    ticker = c[0].text_input("Ticker", "NVDA", key="risk_t").upper().strip()
    strike = c[1].number_input("Strike", 0.0, value=100.0, step=1.0, key="risk_k")
    n = c[2].number_input("Contracts", 1, value=10, step=1, key="risk_n")
    account = c[3].selectbox("Account", [a.account for a in r.accounts], key="risk_a")
    if ticker and strike > 0:
        cost = strike * 100 * n
        after = r.pct(r.ticker(ticker).share_value + r.ticker(ticker).put_obligation + cost)
        fit = max_contracts(r, ticker, strike, account)
        text = (
            f"{n} contracts commit **${cost:,.0f}**. If everything is assigned, "
            f"{ticker} is **{after:.1%}** of the household. "
            f"Your limits allow **{fit.contracts}** (limited by {fit.limit})."
        ).replace("$", "\\$")
        (st.success if n <= fit.contracts else st.error)(text)
