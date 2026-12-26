"""
Fidelity CSV importer — activity (fills) and positions.

Reads the exports as downloaded, in any of the layouts Fidelity produces:

  Activity   · Accounts & Trade → Activity → Download ("Run Date, Action…")
             · Active Trader Pro activity ("Date, Activity Description…")
  Positions  · Portfolio Positions ("Account number, Account name…")
             · Active Trader Pro positions ("Symbol, Expiration, …")

Fidelity exports carry a DATE for each fill, never a time, and nothing
about market conditions. Nothing here invents them: fields that aren't in
the file stay absent, and callers must say so.

Amounts are Fidelity's own net cash (commission and fees already taken
out), so downstream P&L must not subtract fees again.

Pure functions only — no Streamlit, no database.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Optional

# "-AMD261127P425", "IBIT261224C27.5"
_OCC = re.compile(r"^-?([A-Z][A-Z.]*?)\d?(\d{2})(\d{2})(\d{2})([CP])(\d+(?:\.\d+)?)$")
_AS_OF = re.compile(r"as of (\d{4}-\d{2}-\d{2})", re.I)
# "SELL CANCEL OPENING TRANSACTION CXL …" takes back an earlier trade
_CANCEL = re.compile(r"^(SELL|BUY) CANCEL\b", re.I)
_CASH = re.compile(r"^(SPAXX|FDRXX|FCASH|FZFXX|CORE|CASH)\b", re.I)

STO, BTC, BTO, STC = "STO", "BTC", "BTO", "STC"
EXPIRED, ASSIGNED = "EXPIRED", "ASSIGNED"


@dataclass(frozen=True)
class OptionSymbol:
    ticker: str
    expiration: date
    option_type: str      # "put" / "call"
    strike: float


@dataclass(frozen=True)
class Fill:
    """One option fill or lifecycle event."""
    trade_date: date
    account: str
    action: str           # STO / BTC / BTO / STC / EXPIRED / ASSIGNED
    symbol: OptionSymbol
    contracts: int
    price: float          # per share; 0 for expired / assigned
    amount: float         # net cash after commission and fees
    seq: int = 0          # position in the file, oldest first

    @property
    def identity(self) -> tuple:
        """
        Used to spot overlapping exports. The amount is left out: Fidelity's
        two layouts round fees differently, so it can be a cent apart. An
        expiration or assignment goes by its expiration date, because one
        layout dates some assignments a day earlier than the other.
        """
        ended = self.action in (EXPIRED, ASSIGNED)
        return (self.symbol.expiration if ended else self.trade_date, self.account, self.action, self.symbol,
                self.contracts, self.price)


    @property
    def unnamed(self) -> tuple:
        """identity without the account."""
        when, _, *rest = self.identity
        return (when, *rest)


@dataclass
class ActivityImport:
    fills: list[Fill] = field(default_factory=list)
    skipped: int = 0                  # non-option rows (dividends, stock…)
    unreadable: list[str] = field(default_factory=list)
    labelled: bool = False            # rows name their account
    numbers: dict[str, str] = field(default_factory=dict)  # last 4 → account


@dataclass(frozen=True)
class Holding:
    account: str
    ticker: str
    quantity: float
    value: float                      # market value, signed
    last: float = 0.0
    option: Optional[OptionSymbol] = None
    is_cash: bool = False
    avg_cost: float = 0.0             # per share; 0 when not in the file


@dataclass
class PositionsImport:
    holdings: list[Holding] = field(default_factory=list)
    as_of: str = ""
    unreadable: list[str] = field(default_factory=list)
    numbers: dict[str, str] = field(default_factory=dict)  # last 4 → account


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _num(raw) -> float:
    """'$1,234.50' / '--' / '(12.00)' / '' → float (0.0 when blank)."""
    s = str(raw or "").strip().replace("$", "").replace(",", "").replace("+", "")
    if s in ("", "--", "-", "n/a", "N/A"):
        return 0.0
    negative = s.startswith("(") and s.endswith(")")
    s = s.strip("()").rstrip("%")
    try:
        value = float(s)
    except ValueError:
        return 0.0
    return -value if negative else value


def parse_symbol(raw) -> Optional[OptionSymbol]:
    m = _OCC.match(str(raw or "").strip().replace(" ", ""))
    if not m:
        return None
    ticker, yy, mm, dd, cp, strike = m.groups()
    try:
        exp = date(2000 + int(yy), int(mm), int(dd))
    except ValueError:
        return None
    return OptionSymbol(ticker, exp, "put" if cp == "P" else "call", float(strike))


def _date(raw) -> Optional[date]:
    s = str(raw or "").strip()
    for fmt in ("%m/%d/%Y", "%b-%d-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _account(raw) -> str:
    """'IRA-1 *1234' and 'IRA-1' are one account in two layouts."""
    return re.sub(r"\s*\*\d+$", "", str(raw or "").strip())


def _note_number(numbers: dict[str, str], raw_name, raw_number="") -> None:
    """Remember which account a number belongs to ('IRA *1234' or its own column)."""
    m = re.search(r"\*(\d{4})$", str(raw_name or "").strip()) or re.search(
        r"(\d{4})$", str(raw_number or "").strip())
    if m and _account(raw_name):
        numbers[m[1]] = _account(raw_name)


def _table(text: str, starts: tuple[str, ...]) -> list[dict]:
    """Rows of the CSV table whose header begins with one of *starts*."""
    lines = text.lstrip("\ufeff").splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.lstrip("\ufeff").lstrip('"').startswith(starts):
            return list(csv.DictReader(io.StringIO("".join(lines[i:]))))
    return []


def decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


# ---------------------------------------------------------------------------
# Activity
# ---------------------------------------------------------------------------

def _classify(action: str) -> Optional[str]:
    a = action.upper()
    if "SOLD OPENING" in a:
        return STO
    if "BOUGHT CLOSING" in a:
        return BTC
    if "BOUGHT OPENING" in a:
        return BTO
    if "SOLD CLOSING" in a:
        return STC
    if a.startswith("EXPIRED"):
        return EXPIRED
    if a.startswith("ASSIGNED"):
        return ASSIGNED
    return None


def parse_activity(text: str, account: str = "") -> ActivityImport:
    """
    Option fills from a Fidelity activity export, oldest first.

    *account* labels rows of a single-account export, which has no account
    column. Expirations and assignments use the "as of" date (the actual
    expiration) rather than the date Fidelity posted them.
    """
    rows = _table(text, ("Run Date", "Date,"))
    if not rows:
        raise ValueError(
            "This doesn't look like a Fidelity activity export — no "
            "'Run Date' or 'Date' header found."
        )
    out = ActivityImport()
    parsed: list[Fill] = []
    pending: list[bool] = []                 # row still marked "Processing"
    cancelled: list[Fill] = []
    for row in rows:
        when = _date(row.get("Run Date") or row.get("Date"))
        if when is None:
            continue                         # footer / disclaimer
        if row.get("Account"):
            out.labelled = True
            _note_number(out.numbers, row["Account"], row.get("Account Number"))
        action_text = row.get("Action") or row.get("Activity Description") or ""
        action_text = action_text.strip()
        cancel = bool(_CANCEL.match(action_text))
        action = _classify(_CANCEL.sub(
            lambda m: "SOLD" if m[1].upper() == "SELL" else "BOUGHT", action_text,
        ))
        if action is None:
            out.skipped += 1
            continue
        symbol = parse_symbol(row.get("Symbol"))
        contracts = int(abs(_num(row.get("Quantity"))))
        if symbol is None or contracts == 0:
            out.unreadable.append(action_text[:90])
            continue
        if action in (EXPIRED, ASSIGNED):
            posted = _AS_OF.search(action_text)
            when = date.fromisoformat(posted.group(1)) if posted else min(
                when, symbol.expiration,
            )
        fill = Fill(
            trade_date=when,
            account=_account(row.get("Account") or account or "Fidelity"),
            action=action,
            symbol=symbol,
            contracts=contracts,
            price=_num(row.get("Price ($)", row.get("Price"))),
            amount=_num(row.get("Amount ($)", row.get("Amount"))),
        )
        if cancel:
            cancelled.append(fill)
            continue
        parsed.append(fill)
        cash = row.get("Cash Balance ($)", row.get("Cash Balance"))
        pending.append(str(cash or "").strip() == "Processing")
    # A trade can be listed twice while it settles: once done, once pending.
    settled = {f.identity for f, p in zip(parsed, pending) if not p}
    parsed = [f for f, p in zip(parsed, pending) if not (p and f.identity in settled)]
    for c in cancelled:
        undone = next((
            f for f in parsed
            if (f.account, f.action, f.symbol, f.contracts, f.price)
            == (c.account, c.action, c.symbol, c.contracts, c.price)
            and f.trade_date <= c.trade_date
        ), None)
        if undone is None:
            out.unreadable.append(f"Cancelled trade with no original: {c.symbol.ticker}")
        else:
            parsed.remove(undone)
    # Exports list the newest row first.
    parsed.reverse()
    out.fills = [replace(f, seq=i) for i, f in enumerate(parsed)]
    return out


def name_accounts(
    files: list[tuple[str, ActivityImport]], numbers: dict[str, str],
) -> tuple[list[list[Fill]], list[str]]:
    """
    Give single-account exports, which don't name their account, the name
    the other files use. Without it the same trade looks like two.

    The number in the file name ("History_for_Account_X12341234.csv")
    settles it; otherwise the account whose trades match does. Returns the
    fills per file, and the names of files that couldn't be placed.
    """
    known = dict(numbers)
    for _, a in files:
        known.update(a.numbers)
    named: dict[str, Counter] = {}
    for _, a in files:
        if a.labelled:
            for account in {f.account for f in a.fills}:
                mine = Counter(f.unnamed for f in a.fills if f.account == account)
                named[account] = named.get(account, Counter()) | mine

    out, unplaced = [], []
    for name, a in files:
        if a.labelled:
            out.append(a.fills)
            continue
        m = re.search(r"\d(\d{4})(?!\d)", name)
        account = known.get(m[1]) if m else None
        if account is None and named:
            mine = Counter(f.unnamed for f in a.fills)
            shared = {k: (mine & v).total() for k, v in named.items()}
            best = max(shared, key=shared.get)
            others = sum(n for k, n in shared.items() if k != best)
            # Accounts often hold the same contract, so ask for a clear lead.
            if shared[best] >= 3 and shared[best] > 2 * others:
                account = best
        if account is None:
            if named and a.fills and a.fills[0].account not in named:
                unplaced.append(name)
            out.append(a.fills)
        else:
            out.append([replace(f, account=account) for f in a.fills])
    return out, unplaced


def merge_fills(batches: list[list[Fill]]) -> list[Fill]:
    """
    Combine exports that may overlap. Two identical fills inside ONE file
    are real partial fills and both stay; the same fill seen in two files
    is counted once — so each fill appears as often as in the file that
    shows it most.
    """
    keep: Counter = Counter()
    merged: list[Fill] = []
    for batch in batches:
        seen: Counter = Counter()
        for f in batch:
            seen[f.identity] += 1
            if seen[f.identity] > keep[f.identity]:
                merged.append(f)
        for k, n in seen.items():
            keep[k] = max(keep[k], n)
    merged.sort(key=lambda f: f.trade_date)     # stable: keeps file order
    return [replace(f, seq=i) for i, f in enumerate(merged)]


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

def positions_date(as_of: str) -> Optional[date]:
    """The day of an "as of" stamp such as 'Dec-26-2026 11:33 a.m ET'."""
    return _date(as_of.split(" ")[0]) if as_of else None


def parse_positions(text: str) -> PositionsImport:
    """Holdings (stock, funds, cash, options) from a positions export."""
    rows = _table(text, ("Account number", "Account Number", "Symbol,"))
    if not rows:
        raise ValueError(
            "This doesn't look like a Fidelity positions export — no "
            "'Symbol' or 'Account number' header found."
        )
    out = PositionsImport()
    stamp = re.search(r"as of ([^\n\"]+)", text[:400])
    if stamp:
        out.as_of = stamp.group(1).strip()
    else:
        downloaded = re.search(r"Date downloaded ([^\n\"]+)", text)
        out.as_of = downloaded.group(1).strip() if downloaded else ""

    for raw in rows:
        row = {(k or "").strip().lower(): v for k, v in raw.items() if k}
        symbol = str(row.get("symbol") or "").strip()
        account = _account(row.get("account name") or row.get("account"))
        if not symbol or not account:
            continue
        _note_number(out.numbers, account, row.get("account number"))
        value = _num(row.get("current value", row.get("value")))
        quantity = _num(row.get("quantity"))
        last = _num(row.get("last price", row.get("last")))
        option = parse_symbol(symbol)
        bare = symbol.replace("*", "").strip()
        if option is None and (_CASH.match(bare) or "SPAXX" in bare or "FDRXX" in bare):
            out.holdings.append(Holding(account, "CASH", value, value, 1.0, None, True))
            continue
        if "PENDING" in bare.upper():
            out.holdings.append(Holding(account, "CASH", value, value, 1.0, None, True))
            continue
        if option is None and quantity == 0 and value == 0:
            continue
        out.holdings.append(Holding(
            account=account,
            ticker=option.ticker if option else bare,
            quantity=quantity,
            value=value,
            last=last,
            option=option,
            avg_cost=_num(row.get("average cost basis", row.get("$ avg cost"))),
        ))
    if not out.holdings:
        raise ValueError("No positions found in the file.")
    return out
