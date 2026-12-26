"""Household risk, the day book, the opportunity score and weekly picks."""

from datetime import date

import pytest

from data import store
from portfolio.day_pnl import build_day_book, loss_limit_hit
from portfolio.fidelity_import import parse_positions
from portfolio.household import build_household, max_contracts
from portfolio.models import Trade, TradeAction
from scoring.opportunity import combine, market_factor, support_factor
from scoring.weekly import best_weekly, pick_expiration
from strategies.models import ChartRegime, OptionContract, RegimeResult
from tests.test_fidelity_edge import POSITIONS

TODAY = date(2026, 12, 22)


def household(**kw):
    return build_household(
        parse_positions(POSITIONS).holdings, exclude_accounts=["529 KID"], **kw)


def test_household_adds_obligations_and_flags_the_shortfall():
    r = household()
    assert r.total == pytest.approx(79_700)
    assert r.put_obligation == 80_000
    assert r.accounts[0].shortfall == 30_000
    assert r.ticker("AAA").uncovered_lots == 2 and r.ticker("AAA").avg_cost == 80
    assert len(r.breaches) == 3 and not r.calls_without_shares


def test_export_missing_its_shares_is_called_out():
    text = "\n".join(l for l in POSITIONS.splitlines() if "AAA INC" not in l)
    r = build_household(parse_positions(text).holdings)
    assert r.calls_without_shares == ["AAA"]


def test_max_contracts_uses_the_tightest_limit():
    r = household(wheel_cap=5.0, ticker_cap=5.0)
    assert max_contracts(r, "CCC", 100).limit == "account cash"
    r = household(wheel_cap=5.0, ticker_cap=0.30)
    fit = max_contracts(r, "CCC", 100)
    assert fit.contracts == 0                       # cash is already spoken for
    assert max_contracts(r, "CCC", 0).contracts == 0


def trade(action, qty, price, strike=100.0, day=TODAY):
    return Trade(day, "MU", action, qty, price, "put", strike, date(2026, 12, 23))


STO, BTC = TradeAction.SELL_TO_OPEN, TradeAction.BUY_TO_CLOSE


def test_day_book_realized_open_and_adds():
    book = build_day_book([
        trade(STO, 10, 2.0), trade(STO, 10, 4.0), trade(BTC, 5, 1.0),
        trade(STO, 3, 1.0, strike=90, day=date(2026, 12, 21)),
        trade(BTC, 3, 9.0, strike=90),              # closes yesterday's put
    ], TODAY)
    assert book.realized == pytest.approx((3.0 - 1.0) * 100 * 5)
    o, = book.open
    assert (o.contracts, o.avg_credit, o.adds_at_higher_price) == (15, 3.0, 1)
    assert book.total({o.key: 6.0}) == pytest.approx(1000 - 4500)
    assert loss_limit_hit(-3500, 3000) and not loss_limit_hit(-3500, 0)


def test_opportunity_score_reports_missing_data():
    full = {k: 80 for k in (
        "technical", "support", "premium", "history", "market", "delta", "liquidity")}
    s = combine(full)
    assert s.score == pytest.approx(80) and s.coverage == pytest.approx(1)
    s = combine({**full, "history": None})
    assert s.score == pytest.approx(80) and s.coverage == pytest.approx(0.85)
    assert combine({}).score == 0


def test_factors():
    assert market_factor("NVDA", {"SMH": -0.02, "QQQ": 0.01}) == 0
    assert market_factor("META", {"SMH": -0.02, "QQQ": 0.0}) == 60
    assert market_factor("META", {}) is None
    assert support_factor(0.06, 0.04, True) == pytest.approx(100)


def test_weekly_expiration_prefers_one_to_two_weeks():
    exps = ["2026-12-24", "2026-12-28", "2026-12-31", "2027-01-15"]
    assert pick_expiration(exps, TODAY) == ("2026-12-31", 9)
    assert pick_expiration(["2026-12-28"], TODAY) == ("2026-12-28", 6)
    assert pick_expiration(["2026-12-24", "2027-03-19"], TODAY) is None


def opt(kind, strike, bid, delta):
    return OptionContract(
        strike=strike, expiration="2026-12-31", option_type=kind, bid=bid,
        ask=bid + 0.05, last=bid, volume=500, open_interest=2000,
        implied_volatility=0.4, delta=delta, theta=-0.05,
    )


def weekly(side, chain, sample_indicators, bias="go", **kw):
    regime = RegimeResult(ChartRegime.NEUTRAL, None, "", bias)
    return best_weekly(
        "TST", side, chain, 100.0, "2026-12-31", 9, sample_indicators, regime,
        [], [], expected_move=5.0, **kw)


@pytest.fixture
def ind():
    from strategies.models import TechnicalIndicators
    return TechnicalIndicators(98, 95, 52, 2.0, 1e6, 100.0, 4.5)


def test_weekly_put_is_otm_and_priced_at_the_bid(ind):
    p = weekly("put", [opt("put", 95, 1.0, -0.2), opt("put", 101, 3.0, -0.3)], ind).pick
    assert p.strike == 95 and p.basis == 94.0 and p.max_risk == 9400
    assert p.annualized == pytest.approx(1 / 95 * 365 / 9)
    assert p.prob_otm == pytest.approx(0.8) and p.buyback_at == 0.5


def test_weekly_hard_filters(ind):
    chain = [opt("put", 95, 1.0, -0.2)]
    assert "Earnings" in weekly("put", chain, ind, earnings_date="2026-12-29").no_trade
    assert "downtrend" in weekly("put", chain, ind, bias="skip").no_trade
    calls = [opt("call", 105, 1.0, 0.2)]
    assert weekly("call", calls, ind, cost_basis=90).pick.basis == 106
    assert weekly("call", calls, ind, cost_basis=120).pick is None


def test_uploads_stay_out_of_the_database_without_a_password(monkeypatch):
    from ui import personal_data
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    monkeypatch.setattr(personal_data.st, "session_state", {})
    personal_data.set_positions(POSITIONS)
    assert store.get_pref("personal.positions_csv") is None
    monkeypatch.setenv("APP_PASSWORD", "x")
    personal_data.set_positions(POSITIONS)
    assert store.get_pref("personal.positions_csv") == POSITIONS


def test_shortlist_puts_sold_off_names_ahead_of_calm_ones():
    from ui.day_desk import shortlist
    from ui.scanner import ScanRow

    def scanned(t, change):
        return ScanRow(ticker=t, price=100.0, change_pct=change, strike=95.0, daily_atr=4.0)
    s = combine({"premium": 50})
    rows = [(scanned("CALM", -0.002), s), (scanned("UP", 0.03), s),
            (scanned("DIP", -0.03), s), (ScanRow(ticker="ERR", error="x"), s)]
    assert [r.ticker for r, _ in shortlist(rows, 2)] == ["DIP", "CALM"]


def test_mutual_funds_have_no_calls_to_write():
    from portfolio.household import TickerRisk
    assert TickerRisk("FXAIX", shares=500).uncovered_lots == 0
    assert TickerRisk("NVDA", shares=500, short_calls=2).uncovered_lots == 3
