"""Tracked trades and settings: saved behind a password, hidden without one."""

from datetime import date

import pytest
import streamlit as st

from data import store
from portfolio.day_pnl import build_day_book
from portfolio.models import Trade, TradeAction
from ui import day_desk, personal_data
from ui import position_management as pm

STO, BTC = TradeAction.SELL_TO_OPEN, TradeAction.BUY_TO_CLOSE
TODAY, EXP = date(2026, 12, 22), date(2026, 12, 24)


@pytest.fixture(autouse=True)
def session(monkeypatch):
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    monkeypatch.setattr(st, "session_state", {})


def trade(action, qty, price, day=TODAY, exp=EXP):
    return Trade(day, "XYZ", action, qty, price, "put", 95.0, exp)


def test_without_a_password_nothing_is_saved_or_shown():
    store.add_trade(Trade(TODAY, "OLD", STO, 1, 1.0, "put", 50.0, EXP, notes="day desk"))
    store.set_pref("day.settings", {"loss_limit": 77})
    store.set_pref(pm._PM_PREFS_KEY, {"pm_premium": 9.0})
    store.set_pref("personal.positions_csv", "secret")

    pm._load_pm_prefs()
    assert "pm_premium" not in st.session_state
    assert day_desk.load_settings()["loss_limit"] != 77
    assert personal_data.accounts() == ([], "")
    assert personal_data.day_fills() == []

    personal_data.add_day_fill(trade(STO, 5, 2.0))
    assert [t.ticker for t in personal_data.day_fills()] == ["XYZ"]
    assert [t.ticker for t in store.list_trades()] == ["OLD"]


def test_with_a_password_fills_are_saved_and_can_be_undone(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "x")
    store.add_trade(Trade(TODAY, "OLD", STO, 1, 1.0, "put", 50.0, EXP))   # not from this tab
    personal_data.add_day_fill(trade(STO, 5, 2.0))
    personal_data.add_day_fill(trade(BTC, 5, 1.0))
    st.session_state.clear()                       # a new visit
    assert [t.action for t in personal_data.day_fills()] == [STO, BTC]
    personal_data.undo_day_fill()
    assert [t.action for t in personal_data.day_fills()] == [STO]


def test_storage_warning_only_when_railway_would_erase_data(monkeypatch):
    monkeypatch.delenv("OPTIONS_DB_URL", raising=False)
    assert personal_data.storage_problem() == ""
    monkeypatch.setenv("RAILWAY_ENVIRONMENT", "production")
    assert "DATABASE_URL" in personal_data.storage_problem()
    monkeypatch.setenv("DATABASE_URL", "postgresql://x/y")
    assert personal_data.storage_problem() == ""


def test_selling_the_same_put_again_starts_a_fresh_trade():
    book = build_day_book([
        trade(STO, 10, 1.0), trade(BTC, 10, 0.5), trade(STO, 10, 2.0),
    ], TODAY)
    o, = book.open
    assert (o.avg_credit, o.adds_at_higher_price) == (2.0, 0)
    assert book.realized == pytest.approx(500)


def test_a_forgotten_put_carries_over_and_its_close_counts_today():
    sold = trade(STO, 10, 1.0, day=date(2026, 12, 21))
    o, = build_day_book([sold], TODAY).open
    assert o.overnight
    assert build_day_book([sold, trade(BTC, 10, 3.0)], TODAY).realized == pytest.approx(-2000)
    assert build_day_book([sold], date(2026, 12, 26)).open == []


def test_uploads_are_sorted_by_kind_and_newer_trades_are_flagged():
    positions = ("Account number,Account name,Symbol,Quantity,Current value\n"
                 "1,MY IRA,AAA,100,$5000\n\nDate downloaded Dec-21-2026 9:00 a.m ET\n")
    activity = ("Date,Activity Description,Symbol,Quantity,Price,Amount,Account\n"
                "Dec-22-2026,YOU SOLD OPENING TRANSACTION,AAA261231C100,-1,1,99,MY IRA\n")
    assert "positions" in personal_data.add_file("a.csv", "", positions)
    assert personal_data.stale_positions() is None
    assert "activity" in personal_data.add_file("b.csv", "", activity)
    assert personal_data.stale_positions() == TODAY
    assert [h.ticker for h in personal_data.holdings()[0]] == ["AAA"]
    with pytest.raises(ValueError, match="not a Fidelity"):
        personal_data.add_file("c.csv", "", "hello,world\n1,2\n")
