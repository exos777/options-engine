"""Short options, the trading week and shares free for calls (invented data)."""

from datetime import date, datetime

import pytest

from portfolio.fidelity_import import (
    BTC, STO, Fill, Holding, OptionSymbol, parse_activity, parse_positions, positions_date,
)
from portfolio.shorts import (
    call_room, expiring, is_fund, last_sold, short_options, trading_week,
)

THU, LATER = date(2026, 12, 31), date(2027, 1, 15)


def opt(ticker, exp, kind, strike):
    return OptionSymbol(ticker, exp, kind, strike)


def short(account, option, n, credit=1.0):
    return Holding(account, option.ticker, -n, -100.0, option=option, avg_cost=credit)


def stock(account, ticker, n, cost):
    return Holding(account, ticker, n, n * 100.0, avg_cost=cost)


CALL, PUT = opt("AAA", THU, "call", 100), opt("BBB", THU, "put", 50)
BOOK = [
    stock("IRA", "AAA", 300, 80), stock("BKG", "AAA", 260, 90),
    short("IRA", CALL, 2, 1.0), short("IRA", CALL, 1, 4.0),     # margin + cash rows
    short("BKG", CALL, 1), short("BKG", PUT, 7),
    short("BKG", opt("AAA", LATER, "call", 120), 1),
    Holding("BKG", "CCC", 5, 100, option=opt("CCC", THU, "put", 10)),   # long, ignored
]


def test_short_options_stay_per_account_largest_first():
    rows = short_options(BOOK)
    assert [(s.account, s.option.ticker, s.contracts, s.assignment_value) for s in rows] == [
        ("BKG", "BBB", 7, 35_000), ("IRA", "AAA", 3, 30_000),
        ("BKG", "AAA", 1, 12_000), ("BKG", "AAA", 1, 10_000),
    ]
    assert rows[1].credit == pytest.approx(2.0) and rows[1].share_cost == 80
    assert rows[0].share_cost is None
    assert len(expiring(rows, date(2026, 12, 28), date(2027, 1, 1))) == 3
    assert not any(s.account == "BKG" for s in short_options(BOOK, ["BKG"]))


@pytest.mark.parametrize("now, first, last", [
    (datetime(2026, 12, 26, 12), date(2026, 12, 28), date(2027, 1, 1)),   # Saturday
    (datetime(2026, 12, 30, 12), date(2026, 12, 30), date(2027, 1, 1)),   # Wednesday
    (datetime(2026, 12, 30, 17), date(2026, 12, 31), date(2027, 1, 1)),   # after its close
    (datetime(2027, 1, 8, 15), date(2027, 1, 8), date(2027, 1, 8)),       # Friday, open
    (datetime(2027, 1, 8, 16), date(2027, 1, 11), date(2027, 1, 15)),     # Friday, closed
])
def test_trading_week(now, first, last):
    assert trading_week(now) == (first, last)


def test_call_room_is_counted_inside_each_account():
    assert "AAA" not in call_room(BOOK)             # IRA 3 of 3, BKG 2 of 2 covered
    room = call_room(BOOK, THU)["AAA"]
    assert (room.free, room.freeing, room.cost) == (0, 4, 90)
    split = [stock("A", "AAA", 60, 10), stock("B", "AAA", 60, 10)]
    assert call_room(split) == {}
    no_cost = [stock("A", "AAA", 100, 0), stock("B", "AAA", 100, 10)]
    assert call_room(no_cost)["AAA"].cost is None


def test_funds_have_no_options():
    assert is_fund("FXAIX") and is_fund("NHFSMKX98")
    assert not is_fund("NVDA") and not is_fund("BRKB")


def test_last_sold_restarts_after_the_position_was_flat():
    def fill(day, action, n):
        return Fill(date(2026, 12, day), "IRA", action, CALL, n, 1.0, 100.0)
    fills = [fill(1, STO, 2), fill(2, BTC, 2), fill(8, STO, 2), fill(9, STO, 1)]
    assert last_sold(fills, "IRA", CALL) == date(2026, 12, 8)
    assert last_sold(fills[:2], "IRA", CALL) is None
    assert last_sold(fills, "BKG", CALL) is None


def test_account_names_match_across_fidelity_layouts():
    text = (
        '"Activity\nAll Accounts\nas of 12/22/2026"\n\n'
        "Date,Activity Description,Symbol,Quantity,Price,Amount,Account\n"
        "Dec-22-2026,YOU SOLD OPENING TRANSACTION,AAA261231C100,-1,1.00,99.00,MY IRA-1 *1234\n"
    )
    assert parse_activity(text).fills[0].account == "MY IRA-1"
    rows = parse_positions("Account number,Account name,Symbol,Quantity,Current value\n"
                           "1,MY IRA-1,AAA,100,$5000\n").holdings
    assert rows[0].account == "MY IRA-1"
    assert positions_date("Dec-26-2026 11:33 a.m ET") == date(2026, 12, 26)
    assert positions_date("") is None
