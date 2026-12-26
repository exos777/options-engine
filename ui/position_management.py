"""
Streamlit UI for the Roll vs Assign position management decision engine.
"""

from __future__ import annotations

from datetime import date, datetime
import json
import pathlib
from typing import Optional
from zoneinfo import ZoneInfo

import streamlit as st

import math

from data import store
from data.common import (
    days_to_expiration,
    get_next_weekly_expiration,
    get_selected_contract,
)
from indicators.support_resistance import find_support_resistance
from indicators.technical import calculate_indicators
from portfolio.shorts import (
    ShortOption, expiring, last_sold, short_options, trading_week,
)
from scoring.regime import classify_regime
from scoring.position_decision import (
    OpenPosition,
    RollCandidate,
    evaluate_position,
    find_best_roll_for_premium,
    new_effective_cost,
    new_exit_profit,
    roll_vs_assign_verdict,
    verdict_confidence,
)
from scoring.roll_events import (
    ROLL_MAX_DTE,
    EventContext,
    last_expiration_before,
    measure_event_move,
)
from scoring.roll_scoring import (
    RollPicks,
    RollScore,
    format_roll_recommendation,
    pick_top_rolls,
)
from strategies.models import (
    ChartRegime,
    RegimeResult,
    SupportResistanceLevel,
    TechnicalIndicators,
)
from ui import personal_data


# ---------------------------------------------------------------------------
# Form-state persistence (database-backed, survives Railway redeploys)
# ---------------------------------------------------------------------------

_PM_PREFS_KEY = "position_manager.form"

# Pre-database location — read once as a fallback so old entries carry over.
_PM_PREFS_PATH = (
    pathlib.Path(__file__).parent.parent / "data" / "pm_prefs.json"
)

# Keys that are saved across sessions (all pm_* widget keys).
_PM_PERSIST_KEYS: list[str] = [
    "pm_ticker",
    "pm_strategy",
    "pm_strike",
    "pm_premium",
    "pm_price",
    "pm_buy_price",
    "pm_cost_basis",
    "pm_wants_assign",
    "pm_keep_shares",
    "pm_earnings",
    "pm_leg1_sel",
    "pm_leg2_sel",
    "pm_leg1_txt",
    "pm_leg2_txt",
]


def _load_pm_prefs() -> None:
    """Restore saved form values into session_state on first page load."""
    if st.session_state.get("_pm_prefs_loaded"):
        return
    st.session_state["_pm_prefs_loaded"] = True
    if not personal_data.can_save():
        return      # the form holds a real position; never show it to strangers
    try:
        prefs = store.get_pref(_PM_PREFS_KEY)
    except Exception:
        prefs = None
    if prefs is None and _PM_PREFS_PATH.exists():
        try:
            prefs = json.loads(_PM_PREFS_PATH.read_text(encoding="utf-8"))
        except Exception:
            prefs = None
    for k, v in (prefs or {}).items():
        if k in _PM_PERSIST_KEYS and k not in st.session_state:
            st.session_state[k] = v


def _save_pm_prefs() -> None:
    """Persist current form values after every render (only when changed)."""
    if not personal_data.can_save():
        return
    prefs = {
        k: st.session_state[k]
        for k in _PM_PERSIST_KEYS
        if k in st.session_state
    }
    if prefs == st.session_state.get("_pm_prefs_saved"):
        return
    try:
        store.set_pref(_PM_PREFS_KEY, prefs)
        st.session_state["_pm_prefs_saved"] = prefs
    except Exception:
        pass


_REC_COLORS = {
    "assign": ("#d29922", "#3a3010"),
    "roll": ("#58a6ff", "#15304a"),
    "close": ("#3fb950", "#1a4a2e"),
    "wait": ("#8b949e", "#21262d"),
}


def _spread_color(pct: float) -> str:
    if pct <= 0.05:
        return "#3fb950"
    if pct <= 0.10:
        return "#d29922"
    return "#f85149"


def _fetch_chart_context(
    dp,
    ticker: str,
    current_price: float,
) -> tuple[
    "TechnicalIndicators | None",
    list[SupportResistanceLevel],
    list[SupportResistanceLevel],
]:
    """
    Fetch ~6 months of OHLCV and derive (indicators, supports, resistances)
    for the roll scoring engine.

    Cached in session_state per (ticker, today) so we don't refetch on
    every Streamlit rerun.
    """
    if dp is None or not ticker:
        return None, [], []

    cache_key = f"{ticker}_{date.today().isoformat()}"
    cache = st.session_state.get("pm_chart_cache", {})
    if cache_key in cache:
        return cache[cache_key]

    try:
        df = dp.get_historical(ticker, months=6)
    except Exception:
        cache[cache_key] = (None, [], [])
        st.session_state["pm_chart_cache"] = cache
        return None, [], []

    try:
        indicators = calculate_indicators(df)
    except Exception:
        indicators = None

    try:
        supports, resistances = find_support_resistance(df, current_price)
    except Exception:
        supports, resistances = [], []

    # 20-day realised vol: the "no event" baseline for roll event checks.
    try:
        close = df["Close"].astype(float)
        rets = (close / close.shift(1)).apply(math.log).dropna().tail(20)
        rv = float(rets.std() * math.sqrt(252))
        st.session_state[f"pm_rv_{cache_key}"] = rv if math.isfinite(rv) else 0.0
    except Exception:
        st.session_state[f"pm_rv_{cache_key}"] = 0.0

    result = (indicators, supports, resistances)
    cache[cache_key] = result
    st.session_state["pm_chart_cache"] = cache
    return result


def _fetch_roll_candidates(
    dp,
    ticker: str,
    pos: OpenPosition,
    leg2_exp: str,
) -> list[RollCandidate]:
    """Fetch the Leg 2 option chain and build RollCandidate list."""
    candidates: list[RollCandidate] = []
    if not leg2_exp:
        return candidates

    try:
        dte = days_to_expiration(leg2_exp)
    except Exception:
        return candidates

    try:
        calls, puts = dp.get_option_chain(ticker, leg2_exp)
    except Exception:
        return candidates

    chain_type = "puts" if pos.strategy == "CSP" else "calls"
    chain = puts if chain_type == "puts" else calls
    # Wider on the safer side (lower puts / higher calls) so the Safe pick
    # can reach strikes well out of the money.
    if pos.strategy == "CSP":
        strike_lo, strike_hi = pos.strike * 0.80, pos.strike * 1.10
    else:
        strike_lo, strike_hi = pos.strike * 0.90, pos.strike * 1.20
    buy_to_close = pos.current_ask  # pay the ask to close short

    for opt in chain:
        if not (strike_lo <= opt.strike <= strike_hi):
            continue
        if opt.mid <= 0:
            continue
        mid = opt.mid
        bid = opt.bid
        ask = opt.ask
        spread_pct = (ask - bid) / max(mid, 0.01)

        sell_to_open = bid  # receive the bid when opening the new short
        roll_credit = sell_to_open - buy_to_close

        if opt.strike < pos.strike:
            roll_type = "down"
        elif opt.strike > pos.strike:
            roll_type = "up"
        else:
            roll_type = "out"

        candidates.append(RollCandidate(
            strike=opt.strike,
            expiration=leg2_exp,
            dte=dte,
            bid=bid,
            ask=ask,
            mid=mid,
            delta=abs(opt.delta) if opt.delta is not None else 0.0,
            open_interest=opt.open_interest or 0,
            roll_credit=roll_credit,
            roll_type=roll_type,
            spread_pct=spread_pct,
            buy_to_close=buy_to_close,
            sell_to_open=sell_to_open,
            iv=opt.implied_volatility or 0.0,
        ))
    return candidates


def _lookup_earnings(dp, ticker: str, quote) -> str | None:
    """Next earnings date (ISO) — the provider's lookup, else the quote's."""
    found = None
    if hasattr(dp, "get_earnings_date"):
        try:
            found = dp.get_earnings_date(ticker)
        except Exception:
            found = None
    if not found:
        quoted = getattr(quote, "earnings_date", None)
        if quoted and str(quoted)[:10] >= date.today().isoformat():
            found = str(quoted)[:10]
    return found


def _do_fetch(dp, ticker: str, expiration: str, strike: float, strategy: str) -> None:
    """Fetch live quote + option data for the selected expiration/strike."""
    # Clear the previous contract's quote first: a failed lookup must never
    # leave another contract's bid/ask behind to be used as the close price.
    for k in ("pm_auto_bid", "pm_auto_ask", "pm_auto_iv", "pm_auto_delta"):
        st.session_state[k] = 0.0
    st.session_state["pm_btc"] = 0.0
    try:
        quote = dp.get_quote(ticker)
        st.session_state["pm_auto_price"] = quote.price
        # Write to the widget key directly so the field reflects live price.
        st.session_state["pm_price"] = quote.price

        st.session_state["pm_earnings_date"] = _lookup_earnings(dp, ticker, quote)

        selected = get_selected_contract(dp, ticker, expiration, strike, strategy)
        st.session_state["pm_auto_dte"] = selected.dte

        if selected.found:
            contract = selected.contract
            st.session_state["pm_auto_bid"] = contract.bid
            st.session_state["pm_auto_ask"] = contract.ask
            # Buying back a short pays the ask.
            st.session_state["pm_btc"] = float(contract.ask)
            st.session_state["pm_auto_iv"] = contract.implied_volatility or 0.0
            st.session_state["pm_auto_delta"] = (
                abs(contract.delta) if contract.delta else 0.0
            )
            st.session_state["pm_fetch_ok"] = True
            st.session_state["pm_fetch_err"] = ""
        else:
            st.session_state["pm_fetch_ok"] = False
            st.session_state["pm_fetch_err"] = (
                selected.error
                or "Strike not found for selected expiration."
            )
    except Exception as e:
        st.session_state["pm_fetch_ok"] = False
        st.session_state["pm_fetch_err"] = str(e)


def _btc_known(current_ask: float) -> bool:
    """Every roll nets against the buy-to-close price — refuse to guess it."""
    if current_ask > 0:
        return True
    st.error(
        "Buy-to-close price for Leg 1 is $0, so roll credits would leave out "
        "the cost of closing your current option. Click **🔄 Fetch Live "
        "Data**, or enter the Leg 1 ask from your broker.",
        icon="🚨",
    )
    return False


_FORM_DEFAULTS = {
    "pm_ticker": "TSLA", "pm_strike": 370.0, "pm_premium": 4.50,
    "pm_buy_price": 365.0, "pm_cost_basis": 365.0,
}
_BY_HAND = "Type one in myself"


def _load_position(p: ShortOption) -> None:
    """Fill the form from a position in the uploaded file."""
    o = p.option
    st.session_state.update({
        "pm_ticker": o.ticker,
        "pm_strategy": "CSP" if o.option_type == "put" else "CC",
        "pm_leg1_sel": o.expiration.isoformat(),
        "pm_leg1_txt": o.expiration.isoformat(),
        "pm_strike": float(o.strike),
        "pm_premium": round(p.credit, 2),
        "pm_cost_basis": round(p.share_cost or 0.0, 2),
        "pm_buy_price": float(o.strike),
    })
    st.session_state.pop("pm_leg1_prev", None)      # re-pick Leg 2


def _choose_position() -> Optional[ShortOption]:
    """
    Dropdown of short options from the positions file, largest assignment
    value first. None when there is no file or the trader types one in.
    """
    holdings, as_of = personal_data.holdings()
    if not holdings:
        st.info("Upload your positions on the Positions tab to pick from your own options.")
        return None
    first, last = trading_week(datetime.now(ZoneInfo("America/New_York")))
    live = [s for s in short_options(holdings) if s.option.expiration >= first]
    week = expiring(live, first, last)
    if not live:
        st.info("No open short options in your positions file.")
        return None
    left, right = st.columns([5, 1.6], vertical_alignment="bottom")
    everything = right.toggle(
        "Show later expirations", key="pm_show_all", disabled=not week,
    ) or not week
    choices = {s.label: s for s in (live if everything else week)}
    # A choice that dropped off the list falls back to the largest.
    if st.session_state.get("pm_pick") not in (*choices, _BY_HAND):
        st.session_state.pop("pm_pick", None)
    picked = left.selectbox(
        f"Option to roll, expiring by {last:%a %b %d}" if not everything
        else "Option to roll", [*choices, _BY_HAND], key="pm_pick",
        help="Largest assignment value first: strike × 100 × contracts.",
    )
    if not week:
        st.caption(f"Nothing expires by {last:%a %b %d}, so every open option is listed.")
    chosen = choices.get(picked)
    if st.session_state.get("_pm_loaded") != (picked, as_of):
        st.session_state["_pm_loaded"] = (picked, as_of)
        if chosen is not None:
            _load_position(chosen)
    if chosen is None:
        return None
    facts = [f"From your positions as of {as_of or 'an unknown date'}"]
    sold = last_sold(personal_data.fills(), chosen.account, chosen.option)
    if sold:
        facts.append(f"sold {sold:%b %d}")
    st.caption(", ".join(facts) + ".")
    if chosen.credit <= 0:
        st.warning("The file has no price for this sale. Enter what you sold it for.")
    if chosen.option.option_type == "call" and not chosen.share_cost:
        st.warning(
            f"No share cost for {chosen.option.ticker} in {chosen.account}. "
            "Enter your cost basis, or the assignment profit below is wrong."
        )
    return chosen


def _render_position_total(
    p: ShortOption, credit: float, ask: float, cost: float,
) -> None:
    """The whole position in dollars; the form itself works per share."""
    if ask <= 0 or credit <= 0:
        return
    result = (credit - ask) * 100 * p.contracts
    st.markdown((
        f"**All {p.contracts} contracts:** closing now costs "
        f"${ask * 100 * p.contracts:,.0f}, a "
        f"{'profit' if result >= 0 else 'loss'} of ${abs(result):,.0f} on this option. "
        f"Assignment is ${p.assignment_value:,.0f}."
    ).replace("$", "\\$"))
    if p.option.option_type == "call" and cost > 0:
        called = (p.option.strike + credit - cost) * 100 * p.contracts
        if called < 0:
            st.warning((
                f"This strike is below your ${cost:,.2f} cost. If the shares are "
                f"called away you lose ${-called:,.0f}, premium included."
            ).replace("$", "\\$"))


def render_position_manager(dp=None) -> None:
    _load_pm_prefs()

    st.subheader("\U0001f504 Roll vs Assign Decision Engine")
    st.caption(
        "Evaluate an open CSP or CC position and get a recommendation: "
        "assign, roll, close, or wait."
    )

    chosen = _choose_position()
    for k, v in _FORM_DEFAULTS.items():
        st.session_state.setdefault(k, v)

    # ── Ticker + Fetch row ─────────────────────────────
    col_ticker, col_leg1, col_leg2, col_fetch = st.columns([2, 2, 2, 1])
    with col_ticker:
        ticker = st.text_input(
            "Ticker", key="pm_ticker", disabled=chosen is not None,
        ).upper().strip()

    # Auto-populate spot price as soon as the ticker is entered.
    # This runs on every render but is cheap — one fast_info call —
    # and is guarded so it only fires when the ticker changes.
    if dp is not None and ticker:
        if st.session_state.get("_pm_spot_ticker") != ticker:
            try:
                _q = dp.get_quote(ticker)
                st.session_state["pm_auto_price"] = _q.price
                st.session_state["pm_price"] = _q.price
                st.session_state["_pm_spot_ticker"] = ticker
            except Exception:
                pass

    if dp is not None and ticker:
        try:
            exps = dp.get_expirations(ticker)
            exp_list = list(exps)
        except Exception:
            exp_list = []
    else:
        exp_list = []

    # The position's own expiration stays selectable even if the data
    # source has stopped listing it.
    if exp_list and chosen is not None:
        exp_list = sorted({*exp_list, chosen.option.expiration.isoformat()})
    for k in ("pm_leg1_sel", "pm_leg2_sel"):
        if exp_list and st.session_state.get(k) not in exp_list:
            st.session_state.pop(k, None)       # left over from another ticker
            st.session_state.pop("pm_leg1_prev", None)

    with col_leg1:
        if exp_list:
            expiration = st.selectbox(
                "Leg 1 Expiration Date (current)", options=exp_list,
                index=0, key="pm_leg1_sel",
            )
        else:
            expiration = st.text_input(
                "Leg 1 Expiration Date (current)", placeholder="YYYY-MM-DD",
                key="pm_leg1_txt",
            ).strip()

    # When Leg 1 changes, auto-default Leg 2 = next weekly >= Leg 1 + 7d.
    # User overrides to Leg 2 stick until Leg 1 changes again.
    if expiration:
        prev_leg1 = st.session_state.get("pm_leg1_prev")
        if prev_leg1 != expiration and exp_list:
            auto_leg2 = get_next_weekly_expiration(expiration, exp_list)
            if auto_leg2 is not None:
                st.session_state["pm_leg2_sel"] = auto_leg2
            st.session_state["pm_leg1_prev"] = expiration

    with col_leg2:
        if exp_list:
            leg2_expiration = st.selectbox(
                "Leg 2 Expiration Date (new)", options=exp_list,
                key="pm_leg2_sel",
            )
        else:
            leg2_expiration = st.text_input(
                "Leg 2 Expiration Date (new)", placeholder="YYYY-MM-DD",
                key="pm_leg2_txt",
            ).strip()

    with col_fetch:
        st.write("")
        fetch_btn = st.button(
            "\U0001f504 Fetch Live Data",
            use_container_width=True, key="pm_fetch_btn",
            disabled=(dp is None),
        )

    # ── Inputs ─────────────────────────────────────────
    col_left, col_mid, col_right = st.columns(3)

    with col_left:
        strategy = st.radio(
            "Position Type", ["CC", "CSP"],
            horizontal=True, key="pm_strategy",
        )
        strike = st.number_input(
            "Strike Price ($)", min_value=0.0,
            step=1.0, key="pm_strike",
        )
        original_premium = st.number_input(
            "Original Premium ($)", min_value=0.0,
            step=0.10, key="pm_premium",
            help="Premium collected when this short was opened",
        )
        times_rolled = 0

    # ── Fetch Leg 1's live quote ───────────────────────
    # On the button, and whenever the contract on screen hasn't been fetched
    # yet — including the first render after saved values
    # load. Otherwise its ask stays $0 and every roll looks like
    # closing the current leg is free.
    fetch_key = f"{ticker}_{expiration}_{strike}_{strategy}"
    if dp is not None and ticker and expiration and (
        fetch_btn or st.session_state.get("pm_fetched_key") != fetch_key
    ):
        with st.spinner(f"Fetching {ticker} {expiration} data…"):
            _do_fetch(dp, ticker, expiration, strike, strategy)
        st.session_state["pm_fetched_key"] = fetch_key

    # ── Live-data status ───────────────────────────────
    _has_auto = st.session_state.get("pm_fetch_ok", False)
    _fetch_err = st.session_state.get("pm_fetch_err", "")
    if _fetch_err:
        st.warning(
            f"Could not fetch live data: {_fetch_err}\n"
            "Please enter values manually.",
        )
    elif _has_auto:
        _ap = st.session_state.get("pm_auto_price", 0)
        _ab = st.session_state.get("pm_auto_bid", 0)
        _aa = st.session_state.get("pm_auto_ask", 0)
        _ai = st.session_state.get("pm_auto_iv", 0)
        st.caption(
            f"✅ Live data fetched — "
            f"Stock: ${_ap:.2f} · "
            f"Bid: ${_ab:.2f} · "
            f"Ask: ${_aa:.2f} · "
            f"IV: {_ai * 100:.1f}%"
        )

    with col_mid:
        current_bid = float(st.session_state.get("pm_auto_bid", 0.0))
        current_ask = st.number_input(
            "Buy to Close — Leg 1 ask ($)",
            min_value=0.0, step=0.01, key="pm_btc",
            help="What it costs to buy back the current short — its ask. "
                 "Filled from live data; override with your broker's quote.",
        )
        # A manual override has no matching bid: treat the ask as the mid.
        if current_bid <= 0 or current_bid > current_ask:
            current_bid = current_ask
        implied_vol = float(st.session_state.get("pm_auto_iv", 0.0))
        close_mode = "realistic"

        try:
            leg1_dte = days_to_expiration(expiration) if expiration else 0
        except Exception:
            leg1_dte = 0
        try:
            dte_remaining = (
                days_to_expiration(leg2_expiration) if leg2_expiration else 0
            )
        except Exception:
            dte_remaining = 0

        st.metric(
            "DTE Remaining",
            f"{dte_remaining} days",
            help="Calculated from the Leg 2 expiration (the new option).",
        )
        st.caption(f"Leg 1 (current): {leg1_dte} DTE")

    with col_right:
        current_price = st.number_input(
            "Current Stock Price ($)", min_value=0.0, step=0.01,
            value=st.session_state.get("pm_auto_price", 375.0),
            key="pm_price",
        )
        if strategy == "CSP":
            desired_buy = st.number_input(
                "Desired Buy Price ($)", min_value=0.0,
                step=1.0, key="pm_buy_price",
            )
            cost_basis = 0.0
            wants_assignment = st.checkbox(
                "I am willing to be assigned", value=True,
                key="pm_wants_assign",
                help="Check if you'd be happy owning shares at strike",
            )
            wants_to_keep = False
        else:
            desired_buy = 0.0
            cost_basis = st.number_input(
                "Cost Basis ($)", min_value=0.0,
                step=1.0, key="pm_cost_basis",
            )
            wants_assignment = True
            wants_to_keep = st.checkbox(
                "I want to keep my shares", value=False,
                key="pm_keep_shares",
            )

        earnings_iso = st.session_state.get("pm_earnings_date")
        earnings_dt = date.fromisoformat(earnings_iso) if earnings_iso else None
        if earnings_dt is not None:
            st.caption(f"📅 Next earnings: **{earnings_dt:%a %b %d, %Y}** (auto-detected)")
            manual_earnings = False
        else:
            manual_earnings = st.checkbox(
                "Earnings before Leg 2 expires",
                key="pm_earnings",
                help="No earnings date was found automatically. Tick this if "
                     "you know the company reports before the new expiration.",
            )

    if chosen is not None:
        _render_position_total(chosen, original_premium, current_ask, cost_basis)

    # ── Evaluate ───────────────────────────────────────
    if st.button(
        "\U0001f9e0 Evaluate Position",
        type="primary", use_container_width=True, key="pm_eval",
    ) and _btc_known(current_ask):
        pos = OpenPosition(
            strategy=strategy,
            strike=strike,
            original_premium=original_premium,
            current_bid=current_bid,
            current_ask=current_ask,
            close_price_mode=close_mode,
            times_rolled=times_rolled,
            total_premium_collected=original_premium,
            desired_buy_price=desired_buy,
            cost_basis=cost_basis,
        )

        safe_cands: list[RollCandidate] = []
        if dp is not None and ticker and leg2_expiration:
            with st.spinner(f"Fetching {leg2_expiration} roll candidates…"):
                roll_cands = _fetch_roll_candidates(
                    dp, ticker, pos, leg2_expiration,
                )
                # Going further out in time is how a farther-OTM roll still
                # pays a credit — offer those as Safe alternatives.
                for later in _later_expirations(exp_list, leg2_expiration):
                    safe_cands += _fetch_roll_candidates(dp, ticker, pos, later)
            indicators_obj, supports, resistances = _fetch_chart_context(
                dp, ticker, current_price,
            )
        else:
            roll_cands = []
            indicators_obj, supports, resistances = None, [], []

        if indicators_obj is not None:
            regime = classify_regime(indicators_obj, supports, resistances)
        else:
            regime = RegimeResult(
                primary=ChartRegime.NEUTRAL,
                secondary=None,
                description="Neutral (no chart data)",
                trade_bias="caution",
            )

        event_ctx = _build_event_context(
            ticker, expiration, leg2_expiration, current_price,
            implied_vol, earnings_dt, manual_earnings,
        )
        has_earnings = event_ctx is not None and (
            event_ctx.earnings_before_leg1 or event_ctx.earnings_before_leg2
        )

        # Expected move from Leg 2 IV * sqrt(Leg 2 DTE / 365) * spot
        if implied_vol > 0 and dte_remaining > 0 and current_price > 0:
            expected_move = (
                current_price * implied_vol * math.sqrt(dte_remaining / 365)
            )
        else:
            expected_move = 0.0

        decision = evaluate_position(
            pos=pos,
            current_price=current_price,
            regime=regime,
            support_levels=supports,
            resistance_levels=resistances,
            roll_candidates=roll_cands,
            next_cc_premium=0.0,
            has_earnings=has_earnings,
            implied_volatility=implied_vol,
            dte_remaining=dte_remaining,
            wants_assignment=wants_assignment,
            wants_to_keep_shares=wants_to_keep,
        )

        _render_decision(
            decision, pos, current_price, implied_vol, dte_remaining,
            dp=dp, ticker=ticker, wants_assignment=wants_assignment,
            indicators=indicators_obj,
            support_levels=supports,
            resistance_levels=resistances,
            expected_move=expected_move,
            has_earnings=has_earnings,
            event_ctx=event_ctx,
            expirations=exp_list,
            safe_candidates=safe_cands,
        )

    _save_pm_prefs()


def _later_expirations(
    expirations: list[str], leg2: str, max_dte: int = ROLL_MAX_DTE, limit: int = 3,
) -> list[str]:
    """The next *limit* expirations after Leg 2, within the roll window."""
    out: list[str] = []
    for exp in sorted(expirations or []):
        if exp <= leg2:
            continue
        try:
            if days_to_expiration(exp) > max_dte:
                break
        except Exception:
            continue
        out.append(exp)
        if len(out) == limit:
            break
    return out


def _build_event_context(
    ticker: str,
    leg1_exp: str,
    leg2_exp: str,
    spot: float,
    leg1_iv: float,
    earnings_dt: date | None,
    manual_earnings: bool,
) -> EventContext | None:
    """Everything the roll scorer needs to price events around this roll."""
    try:
        leg1 = date.fromisoformat(leg1_exp)
        leg2 = date.fromisoformat(leg2_exp)
    except (TypeError, ValueError):
        return None
    rv = float(st.session_state.get(f"pm_rv_{ticker}_{date.today().isoformat()}", 0.0))
    return EventContext(
        today=date.today(),
        leg1_expiration=leg1,
        leg2_expiration=leg2,
        spot=spot,
        leg1_iv=leg1_iv,
        realized_vol=rv,
        earnings_date=earnings_dt,
        earnings_flagged=manual_earnings,
    )


def _render_event_panel(
    ctx: EventContext | None,
    candidates: list[RollCandidate],
    expirations: list[str],
    strategy: str,
) -> None:
    """Explain how earnings / an IV-implied event shape this roll."""
    if ctx is None:
        return
    # Measure the event on the candidate nearest the money — the same way
    # the scorer measures each candidate, so the text matches the result.
    near = min(candidates, key=lambda c: abs(c.strike - ctx.spot), default=None)
    leg2_iv = near.iv if near is not None else 0.0
    base = ctx.base_iv
    move, basis = (
        measure_event_move(ctx, leg2_iv, near.dte) if near is not None
        else (0.0, "none")
    )
    side = "below" if strategy == "CSP" else "above"
    edge = "spot − move" if strategy == "CSP" else "spot + move"
    pct = f"±{move / ctx.spot:.1%}" if ctx.spot > 0 else ""
    if leg2_iv > base > 0:
        iv_line = (
            f" **IV: {leg2_iv:.0%} on Leg 2 vs {base:.0%} normal → "
            f"+{(leg2_iv - base) * 100:.0f} pts (+{(leg2_iv - base) / base:.0%}) "
            f"from the event.**"
        )
    elif leg2_iv > 0 and base > 0:
        iv_line = (
            f" IV: {leg2_iv:.0%} on Leg 2 vs {base:.0%} normal — no measurable "
            f"bump from the event yet."
        )
    else:
        iv_line = ""
    if basis == "event":
        rule = (
            f" The options price about **±${move:.2f} ({pct})** for the report. "
            f"All rolls are still shown: strikes {side} that move ({edge}) rank "
            f"higher; strikes inside it rank lower because the report may test "
            f"them. Credits are compared *without* the earnings premium."
        )
    elif basis == "full":
        rule = (
            f" The earnings bump can't be separated from normal volatility, so "
            f"Leg 2's **whole expected move of ±${move:.2f} ({pct})**, which "
            f"includes the report, is used: strikes {side} it rank higher, "
            f"strikes inside it rank lower. All rolls are still shown."
        )
    else:
        rule = (
            " There's no IV data to size the move, so rolls through the report "
            "are flagged and ranked a little lower. All rolls are still shown."
        )
    rule = iv_line + rule
    ed = ctx.earnings_date

    if ctx.earnings_before_leg1 and ed is not None:
        st.warning(
            f"📅 **Earnings {ed:%a %b %d} lands before your current option "
            f"expires ({ctx.leg1_expiration:%b %d}).** Buying it back now pays "
            f"for the earnings premium in Leg 1 — if the strike isn't under "
            f"pressure, waiting until after the report usually makes the "
            f"buy-back cheaper (IV crush). Rolling now keeps you exposed to "
            f"the report on Leg 2 anyway.{rule}",
        )
    elif ctx.earnings_before_leg2:
        when = f"{ed:%a %b %d}" if ed is not None else "before Leg 2 expires"
        if ed is not None:
            avoid = last_expiration_before(
                expirations, ed, ctx.leg1_expiration, today=ctx.today,
            )
            avoid_txt = (
                f" To stay clear of the report, pick Leg 2 = **{avoid}**."
                if avoid else
                " No roll expiration in the 7–30 day window ends before the "
                "report, so every roll here holds through earnings."
            )
        else:
            avoid_txt = ""
        st.warning(
            f"📅 **Earnings {when} falls before the new expiration "
            f"({ctx.leg2_expiration:%a %b %d}), so this roll holds through "
            f"the report.** Leg 2's credit includes earnings premium, which "
            f"pays for gap risk rather than decay.{rule}{avoid_txt}",
        )
    elif near is not None and ctx.term_spike(leg2_iv):
        st.info(
            f"⚡ **Leg 2 is priced at {leg2_iv:.0%} IV vs a {base:.0%} baseline** "
            f"— the market expects an event before {ctx.leg2_expiration:%b %d} "
            f"(earnings, product news, a Fed day…). It is treated like "
            f"earnings.{rule}",
            icon="⚡",
        )


def _render_safe_empty(picks: RollPicks, pos: OpenPosition) -> None:
    """Say exactly why there is no Safe pick — never guess."""
    kind = "P" if pos.strategy == "CSP" else "C"
    side = "below" if pos.strategy == "CSP" else "above"
    if picks.safe_blocked:
        lines = [
            f"{len(picks.safe_blocked)} roll(s) farther out still collect a "
            f"credit but failed a filter:"
        ]
        for c, reason in picks.safe_blocked[:4]:
            lines.append(
                f"• ${c.strike:g}{kind} {c.expiration} · "
                f"+${c.roll_credit:.2f} — {reason}"
            )
        st.caption("  \n".join(lines))
    elif picks.safe_farther_count == 0:
        st.caption(
            f"No strikes farther out than Balanced came back in range "
            f"(up to 20% {side} your strike, Leg 2 and the next two weeks)."
        )
    else:
        st.caption(
            f"All {picks.safe_farther_count} farther-out rolls are net debits "
            f"at real fill prices (sell the new leg at the bid, buy back the "
            f"current one at the ask). At mid prices some may look like a credit."
        )


def _render_event_badge(ev) -> None:
    """Per-card earnings / IV-spike summary."""
    is_earn = ev.kind == "earnings"
    icon, name = ("📅", "earnings") if is_earn else ("⚡", "IV spike")
    lines = [f"{icon} **Holds through {name}**"]
    if ev.iv_increase_pts > 0:
        lines.append(
            f"IV {ev.leg2_iv:.0%} vs {ev.base_iv:.0%} normal: "
            f"**+{ev.iv_increase_pts * 100:.0f} pts (+{ev.iv_increase_pct:.0%})**"
        )
    if ev.event_move > 0:
        lines.append(
            ("⚠️ strike **inside**" if ev.inside_move else "✅ strike outside")
            + f" the ±${ev.event_move:.2f} move"
        )
    if ev.event_premium > 0:
        sign = "+" if ev.adjusted_credit >= 0 else "−"
        lines.append(
            f"${ev.event_premium:.2f} of the credit is {name} premium "
            f"({sign}${abs(ev.adjusted_credit):.2f} without it)"
        )
    st.caption("  \n".join(lines))


def _conf_color(level: str) -> str:
    return {
        "High": "#3fb950",
        "Medium": "#d29922",
        "Low": "#f85149",
    }.get(level, "#8b949e")


def _render_decision(
    decision,
    pos: OpenPosition,
    current_price: float,
    implied_vol: float,
    dte_remaining: int,
    dp=None,
    ticker: str = "",
    wants_assignment: bool = False,
    indicators: TechnicalIndicators | None = None,
    support_levels: list[SupportResistanceLevel] | None = None,
    resistance_levels: list[SupportResistanceLevel] | None = None,
    expected_move: float = 0.0,
    has_earnings: bool = False,
    event_ctx: EventContext | None = None,
    expirations: list[str] | None = None,
    safe_candidates: list[RollCandidate] | None = None,
) -> None:
    _render_event_panel(
        event_ctx, decision.roll_candidates, expirations or [], pos.strategy,
    )
    picks = pick_top_rolls(
        decision.roll_candidates,
        pos,
        indicators=indicators,
        support_levels=support_levels or [],
        resistance_levels=resistance_levels or [],
        expected_move=expected_move,
        underlying_price=current_price,
        has_earnings=has_earnings,
        event_ctx=event_ctx,
        safe_candidates=safe_candidates or [],
    )
    best_roll = picks.balanced
    verdict = roll_vs_assign_verdict(pos, best_roll)
    confidence = verdict_confidence(pos, best_roll, verdict["recommendation"])

    # If we have a scored roll, replace the verdict's terse explanation
    # with the richer one that names the contributing factors.
    if best_roll is not None and verdict["recommendation"] == "ROLL":
        bal_score = picks.score_for(best_roll)
        if bal_score is not None:
            verdict["explanation"] = format_roll_recommendation(
                best_roll, pos, bal_score, bucket="balanced",
            )

    rec = verdict["recommendation"]
    # A call below cost with no roll: "assign, high confidence" would hide
    # that assignment locks in a loss, so give the choice, not a verdict.
    called_away = pos.strike + pos.original_premium - pos.cost_basis
    if best_roll is None and pos.strategy == "CC" and called_away < 0:
        rec = "NO GOOD ROLL"
        confidence = "Low"
        verdict["explanation"] = (
            f"Found no roll that pays a net credit at a strike above your ${pos.cost_basis:,.2f} "
            f"cost. If the shares are called away you lose ${-called_away:,.2f} a "
            f"share, premium included. Closing the call now loses "
            f"${max(pos.current_ask - pos.original_premium, 0):,.2f} a share and "
            "keeps the shares. Or wait: if the stock finishes below the strike, "
            "the call expires worthless."
        )
    if rec == "ROLL":
        color = "#58a6ff"
        icon = "\U0001f504"
    else:
        color = "#d29922"
        icon = "\U0001f4cc"

    st.markdown("---")
    st.markdown(
        (
            '<div style="'
            "background:#161b22;"
            "border:1px solid #30363d;"
            f"border-left:4px solid {color};"
            "border-radius:8px;"
            "padding:16px;"
            'margin:8px 0;">'
            f'<div style="font-size:20px;font-weight:700;color:{color};">'
            f"{icon} Recommendation: {rec}"
            "</div>"
            '<div style="font-size:14px;color:#e6edf3;margin-top:8px;">'
            f"{verdict['explanation'].replace('$', '&#36;')}"
            "</div>"
            '<div style="font-size:13px;color:#8b949e;margin-top:10px;">'
            f"Confidence: "
            f'<b style="color:{_conf_color(confidence)};">{confidence}</b>'
            "</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    if best_roll is None:
        if pos.strategy == "CC":
            st.metric(
                "Per share if called away, premium included",
                f"{called_away:+,.2f}" if pos.cost_basis > 0 else "no cost basis",
            )
        else:
            st.metric("Cost basis if assigned", f"${verdict['assignment_cost']:.2f}")
        return

    _render_roll_math_card(pos, best_roll, verdict["assignment_cost"])
    _render_roll_alternatives(picks, pos)


def _render_leg1_result(pos: OpenPosition, btc: float, sto: float) -> None:
    """
    What closing Leg 1 realizes, on its own. A roll's net credit can look
    like income while it locks in a loss, so the two are never blended.
    """
    result = pos.original_premium - btc
    if pos.original_premium <= 0:
        return
    if result >= 0:
        st.success(
            f"Leg 1 closes at a **profit of ${result:.2f}** per share "
            f"(sold {pos.original_premium:.2f}, buy back {btc:.2f})."
        )
        return
    st.error(
        f"Leg 1 closes at a **realized loss of ${-result:.2f}** per share, "
        f"${-result * 100:,.0f} per contract (sold {pos.original_premium:.2f}, "
        f"buy back {btc:.2f}). The new ${sto:.2f} credit is a separate trade "
        "with new risk; it doesn't cancel this loss. Roll only if you would "
        "sell the new contract today with no position open.",
        icon="⚠️",
    )


def _render_roll_math_card(
    pos: OpenPosition,
    best_roll: RollCandidate,
    assignment_cost: float,
) -> None:
    btc = best_roll.buy_to_close
    sto = best_roll.sell_to_open
    net = sto - btc

    kind = "P" if pos.strategy == "CSP" else "C"
    st.markdown("**Roll Math**")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Buy to Close · Leg 1", f"${btc:.2f}")
        st.caption(f"${pos.strike:g}{kind} — current short, pay the ask")
    with m2:
        st.metric("Sell to Open · Leg 2", f"${sto:.2f}")
        st.caption(
            f"${best_roll.strike:g}{kind} exp {best_roll.expiration} — receive the bid"
        )
    with m3:
        if net >= 0:
            st.metric("Net Credit", f"+${net:.2f}")
        else:
            st.metric("Net Debit", f"-${abs(net):.2f}")
        st.caption(
            f"${sto:.2f} − ${btc:.2f} = {'+' if net >= 0 else '−'}${abs(net):.2f} "
            f"per share (${abs(net) * 100:,.0f} per contract)"
        )

    _render_leg1_result(pos, btc, sto)

    # Outcome line
    st.markdown("**If rolled and later assigned:**")
    if pos.strategy == "CSP":
        new_cost = new_effective_cost(pos, best_roll)
        st.metric(
            "New Effective Cost",
            f"${new_cost:.2f}",
            f"vs assign ${assignment_cost:.2f}",
            delta_color="inverse" if new_cost > assignment_cost else "normal",
        )
    else:
        profit = new_exit_profit(pos, best_roll)
        st.metric(
            "New Exit Profit",
            f"${profit:.2f}",
            f"strike ${best_roll.strike:.2f} vs cost basis ${pos.cost_basis:.2f}",
        )


def _render_roll_alternatives(picks: RollPicks, pos: OpenPosition) -> None:
    """Render Safe / Balanced / Premium cards in a 3-column row."""
    if not (picks.safe or picks.balanced or picks.premium):
        return

    st.markdown("---")
    st.markdown("### \U0001f3af Top 3 Roll Alternatives")
    if pos.strategy == "CSP":
        st.caption(
            "Safe: lower delta / farther OTM · "
            "Balanced: best overall · "
            "Premium: higher credit but still acceptable"
        )
    else:
        st.caption(
            "Safe: farther OTM / lower call-away risk · "
            "Balanced: best overall · "
            "Premium: higher credit but still acceptable"
        )

    cols = st.columns(3)
    bucket_specs = [
        ("safe", "\U0001f6e1️ Safe", picks.safe, "#3fb950"),
        ("balanced", "⚖️ Balanced", picks.balanced, "#58a6ff"),
        ("premium", "\U0001f4b0 Premium", picks.premium, "#f85149"),
    ]
    for col, (bucket, label, cand, color) in zip(cols, bucket_specs):
        with col:
            if cand is None:
                st.markdown(f"**{label}**")
                if bucket == "safe" and picks.balanced is not None:
                    _render_safe_empty(picks, pos)
                else:
                    st.caption("No qualifying candidate.")
                continue

            score = picks.score_for(cand)
            score_val = score.score if score else 0.0
            credit_sign = "+" if cand.roll_credit >= 0 else "-"

            st.markdown(
                (
                    '<div style="'
                    "background:#161b22;"
                    "border:1px solid #30363d;"
                    f"border-left:4px solid {color};"
                    "border-radius:8px;"
                    'padding:12px 14px;margin-bottom:6px;">'
                    f'<div style="font-weight:700;color:{color};">'
                    f"{label}"
                    "</div>"
                    '<div style="font-size:13px;color:#8b949e;'
                    'margin-top:4px;">Score '
                    f"{score_val:.1f}/100"
                    "</div>"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
            st.metric(
                "Strike / DTE",
                f"${cand.strike:.2f}",
                f"{cand.dte} DTE · |Δ| {cand.delta:.2f}",
            )
            if picks.balanced is not None and cand.expiration != picks.balanced.expiration:
                st.caption(
                    f"🗓️ Expires **{cand.expiration}** — further out than "
                    f"Leg 2 ({picks.balanced.expiration}) so the lower strike "
                    f"still pays a credit."
                )
            st.metric(
                "Net " + ("Credit" if cand.roll_credit >= 0 else "Debit"),
                f"{credit_sign}${abs(cand.roll_credit):.2f}",
                f"STO ${cand.sell_to_open:.2f} · BTC ${cand.buy_to_close:.2f}",
            )
            ev = score.event if score else None
            if ev is not None and ev.spans_event:
                _render_event_badge(ev)
            if pos.strategy == "CSP":
                st.metric(
                    "New Effective Cost",
                    f"${new_effective_cost(pos, cand):.2f}",
                )
            else:
                st.metric(
                    "New Exit Profit",
                    f"${new_exit_profit(pos, cand):.2f}",
                )
            if score and score.explanation:
                st.caption(score.explanation)
