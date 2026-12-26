"""Fidelity import → matched trades → edge stats. Fixtures are invented."""

from dataclasses import replace
from datetime import date, timedelta

import pytest

from portfolio.edge import (
    RoundTrip, breakdown, edge_scores, group_trades, match_round_trips, summarize,
)
from portfolio.fidelity_import import (
    OptionSymbol, merge_fills, name_accounts, parse_activity, parse_positions,
    parse_symbol,
)
from portfolio.edge_rules import record_text, records, rules, stop_comparison
from ui.edge_view import nothing_to_score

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
    n, lost, capped = stop_comparison(trades, 2)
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


def _trip(ticker, credit, debit, n=1, dte=0, held=0, outcome="closed", day=1):
    opened = date(2026, 3, day)
    return RoundTrip(
        "A", OptionSymbol(ticker, opened + timedelta(days=dte), "put", 100.0), n,
        opened, opened + timedelta(days=held), credit, debit, outcome,
    )


def test_a_loser_made_by_one_trade_says_keep_it_small():
    trades = [_trip("AAA", 100, 20) for _ in range(6)] + [_trip("AAA", 500, 3000)]
    stop, ticker = rules(trades, 2)
    assert "1 of 7" in stop.detail and stop.evidence.startswith("Early sign")
    assert ticker.title == "Keep AAA same-day puts small"
    assert "without it you'd be at +$480" in ticker.detail
    steady = [_trip("BBB", 100, 150) for _ in range(6)]
    assert rules(steady, 2)[0].title == "Stop selling BBB same-day puts"


def test_days_out_rule_needs_samples_and_adjusts_for_time_held():
    short = [_trip("AAA", 20, 0, dte=1, held=1, outcome="expired") for _ in range(20)]
    week = [_trip("AAA", 300, 0, dte=5, held=5, outcome="assigned") for _ in range(20)]
    r, = rules(short + week, 2)
    assert r.title == "Favor puts at 3–7 DTE over 1–2 DTE"
    assert "20 of the 3–7 DTE puts were assigned" in r.detail
    assert not rules(short[:19] + week, 2)
    # Three times the credit over three times the days is the same rate.
    same = [_trip("AAA", 60, 0, dte=5, held=5, outcome="expired") for _ in range(20)]
    assert not rules(short + same, 2)


def test_record_flags_small_samples():
    r = records([_trip("AAA", 100, 300)], "Day-trade CSP")["AAA"]
    assert record_text(r, "Day-trade CSP") == (
        "1 same-day put, 0% wins, −$200, worst −$200 (few trades)"
    )


ATP_HEAD = "Date,Activity Description,Symbol,Quantity,Price,Amount,Account,Cash Balance\n"


def test_cancelled_and_still_settling_rows_do_not_count_twice():
    sold = "Mar-4-2026,YOU SOLD OPENING TRANSACTION,AAA260313C105,-3,1.00,299.00,IRA,{}\n"
    cancel = "Mar-5-2026,SELL CANCEL OPENING TRANSACTION CXL,AAA260313C105,3,1.00,-299.00,IRA,1\n"
    assert parse_activity(ATP_HEAD + cancel + sold.format("1")).fills == []
    twice = ATP_HEAD + sold.format("Processing") + sold.format("1")
    assert len(parse_activity(twice).fills) == 1
    both_pending = ATP_HEAD + sold.format("Processing") * 2
    assert len(parse_activity(both_pending).fills) == 2


def test_assignment_dated_a_day_apart_counts_once():
    row = "{},ASSIGNED{},AAA260313P100,2,--,--,IRA,1\n"
    a = parse_activity(ATP_HEAD + row.format("Mar-13-2026", "")).fills
    b = parse_activity(ATP_HEAD + row.format("Mar-12-2026", " as of 2026-03-12")).fills
    assert a[0].trade_date != b[0].trade_date and len(merge_fills([a, b])) == 1


def test_a_bought_option_expiring_is_not_an_unmatched_close():
    text = (ATP_HEAD + "Mar-13-2026,EXPIRED CALL,AAA260313C100,5,--,--,IRA,1\n"
            "Mar-13-2026,YOU BOUGHT OPENING TRANSACTION,AAA260313C100,5,1.00,-500,IRA,1\n")
    r = match_round_trips(parse_activity(text).fills)
    assert r.unmatched_closes == 0 and not r.trips


def _single_and_all(rows):
    """The same trades as a one-account export and an all-accounts export."""
    single = parse_activity(HEAD + "".join(row(*r) for r in rows))
    lines = "".join(
        f'{d},IRA A,Z1111234,{a} (Margin)," -{s}",x,Margin,{p},"{q}",,,"","{amt}",\n'
        for d, a, s, q, p, amt in rows
    )
    both = parse_activity(
        "Run Date,Account,Account Number,Action,Symbol,Description,Type,Price ($),"
        "Quantity,Commission ($),Fees ($),Accrued Interest ($),Amount ($),Settlement Date\n"
        + lines
        + '03/02/2026,IRA B,Z1115678,YOU SOLD OPENING TRANSACTION," -AAA260306P90",x,'
          'Margin,1,"-1",,,"","99",\n'
    )
    return single, both


ROWS = [
    ("03/05/2026", "YOU BOUGHT CLOSING TRANSACTION", "AAA260306P90", 1, 0.5, -50),
    ("03/03/2026", "YOU SOLD OPENING TRANSACTION", "BBB260306P80", -2, 2, 199),
    ("03/02/2026", "YOU SOLD OPENING TRANSACTION", "AAA260306P90", -1, 1, 99),
]


@pytest.mark.parametrize("name", ["History_for_Account_Z1111234.csv", "history.csv"])
@pytest.mark.parametrize("flip", [False, True])
def test_a_file_that_does_not_name_its_account_is_not_counted_twice(name, flip):
    single, both = _single_and_all(ROWS)
    files = [(name, single), ("all.csv", both)][:: -1 if flip else 1]
    batches, unplaced = name_accounts(files, {})
    merged = merge_fills(batches)
    assert len(merged) == 4 and {f.account for f in merged} == {"IRA A", "IRA B"}
    assert not unplaced


def test_a_file_that_cannot_be_placed_is_reported():
    single, both = _single_and_all(ROWS)
    lone = parse_activity(HEAD + row(
        "02/02/2026", "YOU SOLD OPENING TRANSACTION", "CCC260206P50", -1, 1, 99))
    assert name_accounts([("x.csv", lone), ("all.csv", both)], {})[1] == ["x.csv"]
    assert name_accounts([("x.csv", lone)], {})[1] == []
    placed, none = name_accounts([("x_1111234.csv", lone)], {"1234": "IRA A"})
    assert placed[0][0].account == "IRA A" and not none


def test_rules_mention_the_put_sold_after_the_loss():
    loss = _trip("AAA", 100, 400)
    after = _trip("AAA", 500, 50, dte=5, held=3)
    assert "after 1 of them, and those made +$450" in rules([loss, after], 2)[0].detail
