"""Fidelity import → matched trades → edge stats. Fixtures are invented."""

from dataclasses import replace
from datetime import date

import pytest

from portfolio.edge import (
    breakdown, edge_scores, group_trades, match_round_trips, summarize,
)
from portfolio.fidelity_import import (
    merge_fills, parse_activity, parse_positions, parse_symbol,
)
from ui.edge_view import nothing_to_score, stop_comparison

HEAD = (
    "\ufeff\n\nRun Date,Action,Symbol,Description,Type,Price ($),Quantity,"
    "Commission ($),Fees ($),Accrued Interest ($),Amount ($),Cash Balance ($),"
    "Settlement Date\n"
)


def row(day, action, sym, qty, price, amount):
    return f'{day},{action} (Margin)," -{sym}",x,Margin,{price},"{qty}",,,"","{amount}",0,\n'


# Newest first, as Fidelity writes it.
WEB = HEAD + "".join([
    row("11/23/2026", "EXPIRED PUT (AAA) as of 2026-11-20 PUT (AAA)", "AAA261120P90", 2, "", "0.00"),
    row("11/20/2026", "YOU BOUGHT CLOSING TRANSACTION PUT (AAA)", "AAA261120P100", 3, "5.00", "-1501.00"),
    row("11/20/2026", "YOU SOLD OPENING TRANSACTION PUT (AAA)", "AAA261120P100", -1, "2.00", "199.00"),
    row("11/20/2026", "YOU SOLD OPENING TRANSACTION PUT (AAA)", "AAA261120P100", -2, "1.00", "198.00"),
    row("11/18/2026", "YOU SOLD OPENING TRANSACTION PUT (AAA)", "AAA261120P90", -2, "1.00", "199.00"),
    '11/17/2026,DIVIDEND RECEIVED FUND (Cash),FUND,x,Cash,"",0,,,"",5.00,0,\n',
    '"Brokerage services are provided by Fidelity"\n',
])

ATP = (
    '\ufeff"Activity \nAll Accounts \nas of 12/22/2026"\n\n'
    "Date,Activity Description,Symbol,Quantity,Price,Amount,Account,Commission,"
    "Fees,Description,Cash Balance\n"
    'Dec-22-2026,YOU BOUGHT CLOSING TRANSACTION,BBB261223P450,"1,000",1.70,"-170,010.00",IRA *1,,,x,0\n'
    'Dec-22-2026,YOU SOLD OPENING TRANSACTION,BBB261223P450,"-1,000",2.50,"249,990.00",IRA *1,,,x,0\n'
    ",,Totals,,,1.00,,,,,\n"
)


def test_parse_symbol():
    s = parse_symbol(" -BRKB261211P572.5")
    assert (s.ticker, s.expiration, s.option_type, s.strike) == (
        "BRKB", date(2026, 12, 11), "put", 572.5)
    assert parse_symbol("FXAIX") is None


def test_web_export_reads_fills_oldest_first_and_dates_expirations_correctly():
    r = parse_activity(WEB, "BKG")
    assert [f.action for f in r.fills] == ["STO", "STO", "STO", "BTC", "EXPIRED"]
    assert r.fills[-1].trade_date == date(2026, 11, 20)     # not the 23rd
    assert r.skipped == 1 and not r.unreadable


def test_atp_export_reads_thousands_and_account():
    fills = parse_activity(ATP).fills
    assert fills[0].contracts == 1000 and fills[0].account == "IRA"
    t, = group_trades(match_round_trips(fills).trips)
    assert t.same_day and t.pnl == pytest.approx(79_980)


def test_wrong_file_is_refused():
    with pytest.raises(ValueError):
        parse_activity("a,b\n1,2\n")
    with pytest.raises(ValueError):
        parse_positions("a,b\n1,2\n")


def test_partial_fills_are_one_trade_and_amounts_are_net():
    trades = group_trades(match_round_trips(parse_activity(WEB, "BKG").fills).trips)
    day = next(t for t in trades if t.strategy == "Day-trade CSP")
    assert day.contracts == 3
    assert day.pnl == pytest.approx(397 - 1501)
    expired = next(t for t in trades if t.outcome == "expired")
    assert expired.strategy == "Wheel CSP" and expired.pnl == pytest.approx(199)


def test_overlapping_exports_count_once_but_repeat_fills_survive():
    fills = parse_activity(WEB, "BKG").fills
    assert len(merge_fills([fills, fills])) == len(fills)
    twin = [fills[0], fills[0]]
    assert len(merge_fills([twin])) == 2
    assert len(merge_fills([twin, [fills[0]]])) == 2
    cent_off = [replace(fills[0], amount=fills[0].amount + 0.01)]
    assert len(merge_fills([[fills[0]], cent_off])) == 1


def test_close_without_an_open_is_reported_not_guessed():
    only_close = [f for f in parse_activity(WEB, "BKG").fills if f.action == "BTC"]
    r = match_round_trips(only_close)
    assert not r.trips and r.unmatched_closes == 3


def test_loaded_activity_without_openings_says_so():
    only_close = [f for f in parse_activity(WEB, "BKG").fills if f.action == "BTC"]
    note = nothing_to_score(only_close, match_round_trips(only_close))
    assert "is loaded" in note and "3 contracts ending" in note
    only_open = [f for f in parse_activity(WEB, "BKG").fills if f.action == "STO"]
    assert "none have ended" in nothing_to_score(only_open, match_round_trips(only_open))


def test_stats_and_scores():
    trades = group_trades(match_round_trips(parse_activity(WEB, "BKG").fills).trips)
    s = summarize("all", trades)
    assert (s.trades, s.wins) == (2, 1) and not s.enough_data
    assert s.breakeven_win_rate == pytest.approx(1104 / (1104 + 199))
    assert {b.label for b in breakdown(trades, lambda t: t.ticker)} == {"AAA"}
    # One losing trade nudges below neutral; it doesn't zero the ticker.
    assert 45 < edge_scores(trades, "Day-trade CSP")["AAA"] < 50
    n, lost, capped = stop_comparison(trades)
    assert (n, lost, capped) == (1, pytest.approx(1104), pytest.approx(397))


POSITIONS = (
    "\ufeffAccount number,Account name,Symbol,Description,Quantity,Last price,"
    "Last price change,Current value,Average cost basis,Type\n"
    "1,BKG,SPAXX**,MONEY MARKET,,,,$50000.00,,Cash,\n"
    "1,BKG,AAA,AAA INC,300,$100.00,,$30000.00,$80.00,Cash,\n"
    "1,BKG, -AAA270115C120,AAA CALL,-1,$1.00,,-$100.00,$2.00,Cash,\n"
    "1,BKG, -BBB270115P400,BBB PUT,-2,$1.00,,-$200.00,$2.00,Cash,\n"
    "2,529 KID,FUND,FUND,10,$10.00,,$100.00,,Cash,\n"
    "\nDate downloaded Dec-06-2026 10:12 a.m ET\n"
)


def test_positions_export():
    p = parse_positions(POSITIONS)
    assert p.as_of.startswith("Dec-06-2026") and len(p.holdings) == 5
    assert p.holdings[0].is_cash and p.holdings[0].value == 50_000
    assert p.holdings[1].avg_cost == 80
    assert p.holdings[3].option.strike == 400 and p.holdings[3].quantity == -2
