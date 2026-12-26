"""
Your private data: uploaded Fidelity files and the puts you say you sold.

Saved to the app's database only when a password protects the app
(APP_PASSWORD); otherwise it lives in the browser session and is gone on
refresh. Raw CSV text is what's stored: main.py reloads modules after a
deploy, and parsed objects from before a reload don't compare equal to new
ones, so everything is re-parsed from text.
"""

from __future__ import annotations

import json
import os
from datetime import date
from typing import Optional

import streamlit as st

from data import store
from portfolio.edge import EdgeStats, MatchResult, RoundTrip, edge_scores, group_trades, match_round_trips
from portfolio.edge_rules import records
from portfolio.fidelity_import import (
    Fill, Holding, merge_fills, name_accounts, parse_activity, parse_positions, positions_date,
)
from portfolio.household import (
    DEFAULT_TICKER_CAP, DEFAULT_WHEEL_CAP, HouseholdReport, build_household,
)
from portfolio.models import Trade
from ui.auth import app_password

_POSITIONS = "personal.positions_csv"
_ACTIVITY = "personal.activity_csv"
_RISK_SETTINGS = "personal.risk_settings"
_DAY_FILLS = "personal.day_fills"        # session copy, used without a password
DAY_NOTE = "day desk"                    # marks fills recorded on the Day Trade tab


def can_save() -> bool:
    return bool(app_password())


def storage_problem() -> str:
    """Why saved data would be lost on the next deploy, or ""."""
    on_railway = os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("RAILWAY_PROJECT_ID")
    if not on_railway or os.getenv("OPTIONS_DB_URL") or os.getenv("DATABASE_URL"):
        return ""
    return (
        "Railway erases this app's data on every deploy. Add a Postgres "
        "database and reference its `DATABASE_URL`, or attach a volume at "
        "`/data` and set `OPTIONS_DB_URL=sqlite:////data/options_engine.db`."
    )


# ── Day-trade fills ───────────────────────────────────────────────────

def day_fills() -> list[Trade]:
    """Fills recorded on the Day Trade tab, oldest first."""
    if not can_save():
        return list(st.session_state.get(_DAY_FILLS, []))
    return [t for t in store.list_trades() if t.notes.startswith(DAY_NOTE)]


def add_day_fill(trade: Trade) -> None:
    trade.notes = DAY_NOTE
    if can_save():
        store.add_trade(trade)
    else:
        st.session_state[_DAY_FILLS] = [*day_fills(), trade]


def undo_day_fill() -> None:
    """Remove the last fill recorded."""
    fills = day_fills()
    if not fills:
        return
    if can_save():
        store.delete_trade(fills[-1].id)
    else:
        st.session_state[_DAY_FILLS] = fills[:-1]


def _load(key: str, default):
    if key not in st.session_state:
        saved = None
        if can_save():
            try:
                saved = store.get_pref(key)
            except Exception:  # noqa: BLE001
                saved = None
        st.session_state[key] = saved if saved is not None else default
    return st.session_state[key]


def _save(key: str, value) -> None:
    st.session_state[key] = value
    if can_save():
        try:
            store.set_pref(key, value)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Loaded for now, but not saved: {exc}")


# ── Positions ─────────────────────────────────────────────────────────

def set_positions(text: str) -> None:
    parse_positions(text)            # raises ValueError on a wrong file
    _save(_POSITIONS, text)


def clear_positions() -> None:
    _save(_POSITIONS, "")


def risk_settings() -> dict:
    return {
        "wheel_cap": DEFAULT_WHEEL_CAP, "ticker_cap": DEFAULT_TICKER_CAP,
        "exclude": None,             # None = leave out 529 plans
        **(_load(_RISK_SETTINGS, {}) or {}),
    }


def save_risk_settings(settings: dict) -> None:
    if settings != risk_settings():
        _save(_RISK_SETTINGS, settings)


@st.cache_data(show_spinner=False, max_entries=4)
def _accounts_and_stamp(text: str) -> tuple[list[str], str]:
    parsed = parse_positions(text)
    return sorted({h.account for h in parsed.holdings}), parsed.as_of


def accounts() -> tuple[list[str], str]:
    text = _load(_POSITIONS, "")
    return _accounts_and_stamp(text) if text else ([], "")


def add_file(name: str, account: str, text: str) -> str:
    """Store a Fidelity export of either kind; says what it turned out to be."""
    try:
        found = len(parse_positions(text).holdings)
    except ValueError:
        try:
            return f"{name}: activity, {add_activity(name, account, text)} option trades"
        except ValueError as exc:
            if "No option trades" in str(exc):
                raise
            raise ValueError("not a Fidelity positions or activity download") from exc
    set_positions(text)
    return f"{name}: positions, {found} holdings"


def _excluded(names: list[str]) -> list[str]:
    exclude = risk_settings()["exclude"]
    if exclude is None:
        return [a for a in names if a.startswith("529")]
    return exclude


def holdings() -> tuple[list[Holding], str]:
    """(every position in the accounts you track, the file's date stamp)."""
    text = _load(_POSITIONS, "")
    if not text:
        return [], ""
    parsed = parse_positions(text)
    skip = set(_excluded(accounts()[0]))
    return [h for h in parsed.holdings if h.account not in skip], parsed.as_of


def _batches() -> tuple[list[list[Fill]], list[str]]:
    positions = _load(_POSITIONS, "")
    return name_accounts(
        [(f["name"], parse_activity(f["text"], f["account"])) for f in activity_files()],
        parse_positions(positions).numbers if positions else {},
    )


def fills() -> list[Fill]:
    """Option trades from every activity file, oldest first."""
    return merge_fills(_batches()[0])


def unplaced_files() -> list[str]:
    """Activity files whose account is unknown, so overlaps may count twice."""
    return _batches()[1]


def stale_positions() -> Optional[date]:
    """The newest trade date, when it is later than the positions file."""
    day = positions_date(accounts()[1])
    trades = fills()
    newest = max((f.trade_date for f in trades), default=None)
    return newest if day and newest and newest > day else None


def household() -> Optional[HouseholdReport]:
    """None until a positions file has been uploaded."""
    text = _load(_POSITIONS, "")
    if not text:
        return None
    s = risk_settings()
    return build_household(
        holdings()[0],
        wheel_cap=s["wheel_cap"], ticker_cap=s["ticker_cap"],
    )


# ── Activity ──────────────────────────────────────────────────────────

def activity_files() -> list[dict]:
    """[{'name', 'account', 'text'}] in upload order."""
    raw = _load(_ACTIVITY, "[]")
    return json.loads(raw or "[]")


def add_activity(name: str, account: str, text: str) -> int:
    """Store one export; returns how many option fills it holds."""
    fills = parse_activity(text, account).fills
    if not fills:
        raise ValueError("No option trades found in that file.")
    files = [f for f in activity_files() if f["text"] != text]
    files.append({"name": name, "account": account, "text": text})
    _save(_ACTIVITY, json.dumps(files))
    return len(fills)


def clear_activity() -> None:
    _save(_ACTIVITY, "[]")


def matched_history() -> tuple[list[RoundTrip], Optional[MatchResult]]:
    if not activity_files():
        return [], None
    result = match_round_trips(fills())
    return group_trades(result.trips), result


def my_records(strategy: str) -> dict[str, EdgeStats]:
    """Your closed trades per ticker, from the activity files."""
    return records(matched_history()[0], strategy)


def history_scores(strategy: str) -> dict[str, float]:
    """0–100 per ticker from your own trades; empty when none uploaded."""
    trades, _ = matched_history()
    return edge_scores(trades, strategy)
