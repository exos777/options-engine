# Options Engine — Claude Guidelines

This app is designed for a disciplined wheel strategy trader who
systematically sells cash-secured puts (CSPs) and covered calls (CCs)
to generate consistent income over short timeframes (7–14 DTE).

## Core Product Rule

"Recommend the best strike to sell premium this week that either
expires worthless for income, or results in an assignment or exit
price aligned with my long-term willingness to own or sell the stock."

## Primary Objective

Maximize risk-adjusted income while ensuring all assignments occur
at prices the user is comfortable holding or exiting.

## Wheel Strategy Phases

### Phase 1 — Cash-Secured Put (Entry)

Goal: Collect premium OR acquire shares at a desirable price.
Core Question: "Would I confidently buy this stock at this strike?"
Hard Requirement: Strike must be at or below user-defined desired
ownership price.

Optimize for:
- Strike aligned with desired buy price
- Strong support confluence
- Outside expected move preferred
- 7-14 DTE default window
- High theta decay relative to time
- Attractive premium relative to capital at risk
- Favorable break-even vs support
- High liquidity (tight spreads, strong OI)

Penalize:
- Strike above desired buy price
- Weak or no support structure
- Inside expected move
- Earnings within expiration window
- IV percentile < 25 (premium too thin)
- Excessive vega risk before events

### Phase 2 — Covered Call (Exit)

Goal: Generate income while reducing cost basis OR exit at a profit.
Core Question: "Does this strike provide income AND allow profitable exit?"
Hard Requirement: Strike MUST be above cost basis.

Optimize for:
- Strike above cost basis with profit margin
- Resistance alignment
- Premium meaningfully reduces cost basis
- 7-14 DTE preferred
- Consistent income generation over cycles
- Balanced assignment probability vs upside capture

Penalize:
- Any strike below cost basis (hard filter)
- Selling calls too close in strong uptrends
- Poor liquidity or wide spreads
- Low premium environments

## Multi-Timeframe Regime

Weekly = Ownership decision ("Should I own this?")
Daily  = Entry timing ("Is now the right time?")

### Regime-Based Actions

CSP:
- Weekly Bullish + Daily Pullback → Best setup.
  Allow delta 0.25-0.30, full size.
- Weekly Bullish + Daily Overextended →
  Sell farther OTM, reduce size.
- Weekly Bearish → Avoid CSP unless:
  far OTM + strong support + exceptional premium.

CC:
- Weekly Bullish → Sell farther OTM (preserve upside).
- Weekly Bearish → Sell closer OTM (maximize income).
- Weekly + Daily Bearish → High probability CC cycles.

## Scoring Weights

### CSP Phase (Balanced)

| Factor              | Weight |
|---------------------|--------|
| Premium/Theta       | 25%    |
| Assignment quality  | 20%    |
| Delta/assignment    | 15%    |
| Expected move       | 15%    |
| Liquidity           | 10%    |
| Support alignment   | 10%    |
| Regime alignment    |  5%    |

### CC Phase (Balanced)

| Factor              | Weight |
|---------------------|--------|
| Premium/Theta       | 25%    |
| Cost basis          | 25%    |
| Delta/assignment    | 15%    |
| Expected move       | 10%    |
| Liquidity           | 10%    |
| Resistance          | 10%    |
| Regime alignment    |  5%    |

## Hard Trade Filters (No Exceptions)

- CSP strike above desired buy price → NO TRADE
- CC strike below cost basis → NO TRADE
- Earnings inside DTE window → NO TRADE
- Spread > 15% of premium → NO TRADE
- DTE < 5 → NO TRADE
- DTE > 21 → NO TRADE
- Weekly regime strongly bearish (CSP) → NO TRADE

## Screener — Max Premium · Low Assignment

The Screener (Wheel → One ticker in depth) compares BOTH sides for the selected expiration
(`scoring/assignment.py`, `ui/assignment_view.py`) and answers: "which
side pays most while keeping assignment under my limit?"

- Probability of assignment is built step by step and shown as drivers.
  Over one week, distance in weekly ranges and the levels in between
  matter more than direction, so trend is a small input:
  1. Options market: P(ITM) from the option's IV, no drift.
  2. Realised vs implied vol: σ = 0.6·IV + 0.4·RV20 (≥ 0.7·IV); skipped
     when earnings land before expiration or a TTM squeeze is on.
  3. Drift from the chart (annualised, capped ±40%): trend vs SMA20/50
     scaled by ADX (±25%), MACD histogram (±6%), RSI ≥70 / ≤30 (∓20%),
     RSI 60s / 30s (±4%), outside Bollinger bands (∓15%).
  4. Every level between price and strike — swing support/resistance
     (weight 0.3 + 0.5 × strength), SMA50 0.60, SMA20 0.45, EMA21 0.40,
     VWAP 0.40, Bollinger band 0.50, last week's low/high 0.50, 20-day
     low/high 0.60. Levels within 0.1% of each other are one price point
     (no double counting). Each level cuts 20% × weight; levels within
     0.25 ATR of a zone's first level form a zone whose cut is its members'
     combined cut + 3% per extra level (a cluster is never weaker than the
     same levels apart); a zone within 0.2 ATR of price counts half; total
     cap 40%. "Last week" = the last 5 completed sessions.
- Each pick shows its distance in weekly ranges (ATR × √5) and the
  levels standing in front of the strike.
- Expiration is ALWAYS this week's Friday close, counted from when the
  scan runs (New York time): Mon–Fri → that Friday (Friday before 4 pm =
  0 DTE); after Friday's close or on the weekend → next Friday; in a
  holiday week, the last expiration on or before Friday
  (`pick_weekly_expiration`). By the trader's choice this panel trades
  0–7 DTE (overrides "DTE < 5 → NO TRADE" here only).
- Other wheel hard filters still apply: earnings before expiration →
  "No trade (wheel rule)" and no picks; confirmed downtrend (regime
  trade_bias "skip") → no CSPs.
- Chart bias (bullish/bearish, for the CC-vs-CSP tie-break) comes from
  trend + MACD only; RSI/Bollinger snap-backs move odds, not direction.
- Picks per side: OTM, bid ≥ $0.05, spread ≤ 15%, OI ≥ 50, CSP ≤
  desired buy price, CC ≥ cost basis; probability ≤ the "Max chance of
  assignment" slider; most premium first, top 3.
- The slider is set automatically per ticker/expiration to the best
  premium for the risk: every strike up to 30% is scored edge = premium −
  2 × expected assignment cost (E[(K−S)+] for puts, E[(S−K)+] for calls,
  same model as the probability; losses count double), per $ of
  collateral; the best strike's probability, kept within 10–30%, becomes
  the limit. A trader's own slider move sticks until the ticker or
  expiration changes. Cards show premium vs expected assignment cost → edge.
- Verdict: the side with the higher premium yield on collateral wins;
  within 15% of each other the chart's bias decides (bullish → CSP,
  bearish → CC).
- Nothing guarantees zero assignment; earnings before expiry are flagged.

## Roll Events (Roll tab)

Roll search is 7–30 DTE, 7–14 preferred. (Overrides "DTE > 21 → NO TRADE"
for rolls only.) Leg 1's realized profit or loss is always shown on its
own, never blended into the roll's net credit.

Rolls are priced with events in mind (`scoring/roll_events.py`). By the
trader's choice, events NEVER remove a roll — the app always shows the
three picks (Safe / Balanced / Premium) and explains the event instead.
(Overrides "Earnings inside DTE window → NO TRADE" for rolls only.)

- Earnings date is auto-detected (Tradier → yfinance) and checked
  against each candidate's expiration. Earnings before Leg 1 expires:
  buying back now pays event premium — prefer waiting for the IV crush
  unless tested.
- Baseline "normal IV": Leg 1's IV if it ends before the event with ≥ 5
  days left, else 20-day realised vol × 1.2 (normal IV-over-RV premium).
- An event with no known date is detected from the term structure: Leg 2
  IV ≥ 1.3× the baseline.
- Every card and the panel report how much the event raised IV
  (e.g. "IV 62% vs 35% normal: +27 pts (+77%)"), the expected event move,
  whether the strike is inside it, and how much of the credit is event
  premium.
- Event move = spot × √((IV₂² − base²) × DTE₂/365); if the event can't be
  separated from normal vol, Leg 2's whole expected move is used.
- Scoring: spanning an event −10; strike inside the move −25; the premium
  sub-score uses the credit with the event premium stripped out.
- Picks are always distinct: Balanced = best score; Safe = farther OTM
  that still pays (Leg 2 or the next two weeks); if none, the top roll
  becomes Safe and the next best Balanced; Premium = most credit of the
  rest.
- The panel names the last valid (7–30 DTE) expiration before the report,
  or says every roll spans it.

## Tabs

Positions | Day Trade | Wheel (Weekly puts / Covered calls / One ticker in
depth) | Roll | My Edge. Positions is the home tab. Day trades and the wheel have different
rules: never apply one side's filters to the other. There is no Journal
tab: the trader removed it, so don't add one back.

## Day Trade Tab — Same-Day CSP Mode

For selling a put and buying it back THE SAME DAY. Assignment is only the
worst case if the trade can't be closed. Its rules override the wheel
filters above for this tab only:

- CSP only (no covered calls). The app never places orders.
- Universe is broad (`DAY_WATCHLIST`: high premium, IV and volume,
  recent IPOs included). Names in `DAY_TRADE_ONLY` get a badge and never
  appear in the wheel list.
- Nearest expiration from tomorrow on, never more than 7 DTE. "Skip
  same-day expirations" is on by default; the trader can turn it off.
  (Overrides "DTE < 5 → NO TRADE".)
- Two steps: the scan picks a strike per ticker, then up to 10 names are
  watched live. Stocks down enough to qualify come first, then by score.
- Signals (`scoring/entry_signal.py`): WAIT, WATCH, ENTRY CONFIRMED,
  MANAGE POSITION, EXIT, INVALIDATED. "Oversold" alone never confirms.
  ENTRY CONFIRMED needs all of:
  - 9:45 am–2:30 pm ET, fresh bars (12 minutes or newer)
  - down on the day, a pullback of at least 0.35 daily ATR
  - 15 minutes without a new low, and 3 of 5 confirmations (higher low,
    above the 9-bar EMA, above VWAP, RSI turning up, selling volume fading)
  - QQQ not breaking down, and the daily loss limit not reached
- Exits: 50% of the credit, stop at 2× credit, stock at the strike, or
  3:45 pm ET. These are alerts; the app can't close anything.
- Exit alerts and the loss limit cover puts the trader records here ("I
  sold this", "Track a put you sold", "I closed it"). A put never marked
  closed stays on screen as EXIT until it expires.
- Strike pick (`scoring/csp_premium.py`): net edge = decay today − spread;
  OTM only, |delta| 0.05–0.35, bid ≥ $0.05, spread ≤ 10% of mid, OI or
  volume ≥ 100. Earnings are allowed but flagged.
- The ranking score (`scoring/opportunity.py`) has seven factors with
  weights the trader can edit. A missing factor is left out and the
  coverage is shown; never fill it with a guess.
- Credits use the bid. Adding at a higher price is flagged.
- Thresholds and weights are unvalidated starting points, not a tested
  edge. Say so wherever they are explained.

## Uploaded Positions Drive Wheel and Roll

The trader uploads Fidelity positions and activity once, on the Positions tab
(one box, either file, either layout). `portfolio/shorts.py` reads them:

- Roll opens on a dropdown of short options expiring this week,
  one line per ACCOUNT, sorted by assignment value (strike × 100 ×
  contracts), largest selected. "This week" runs through Friday; from
  Friday's close it means the coming week. "Show later expirations" lists
  the rest, and "Type one in myself" keeps the manual form.
- Picking one fills the form: premium from the positions file, cost basis
  from that account's shares, sold date from activity.
- Covered calls count free 100-share lots inside each account and use the
  highest average cost among them. Calls expiring this week can count as
  gone.
- A call below cost with no roll shows NO GOOD ROLL with the dollar loss,
  never a confident ASSIGN.
- Activity newer than the positions file raises a warning.

## Weekly Wheel Scan

`scoring/weekly.py`: 7–14 DTE preferred, 5–21 allowed, priced at the bid,
all wheel hard filters apply. Contracts are the most that fit the
household caps; 0 means the cap is already used up.

## Household Risk

`portfolio/household.py` reads a Fidelity positions export. Defaults:
all short-put obligations ≤ 10% of the household, one ticker ≤ 3%.
Margin buying power never counts as cash. Files are a snapshot, so
always show their date.

## My Edge

`portfolio/edge.py` matches Fidelity fills FIFO, groups them into trades,
and compares by strategy, ticker and DTE. Under 20 trades is labelled
"too few". Unmatched closes are counted and shown, never guessed. When a
loaded file has no finished trade, the tab says what it did load and that
a longer date range is needed; "upload" is only for when nothing is loaded.

`portfolio/edge_rules.py` puts up to three plain rules at the top: same-day
puts bought back past the 2× stop, the put ticker that cost the most, and the
days-out window that paid best per dollar of collateral per day held. Each
rule shows its trade count, says "Early sign" under 20, and says when one
trade made the difference. The same file gives your record per ticker, shown
on Day Trade (same-day puts) and Wheel (wheel puts, covered calls). Assigned
puts count premium only, so say so wherever windows are compared.

Fidelity file quirks handled in the parser: a cancelled trade removes its
original, a trade listed as both settled and "Processing" counts once, and an
assignment dated a day apart in two layouts counts once. A single-account export doesn't name its
account, so `name_accounts` works it out from the number in the file name or
from matching trades; if it can't, the Positions tab says so. Done on every
read, so files already stored are covered.

## Privacy

The repo is public. Never commit account data, real trades or P&L, not
even in tests or screenshots. Uploads, tracked trades, day-trade settings
and the Roll form stay in the browser session unless
`APP_PASSWORD` is set. Without a password, never save them to the database
or show what is already saved there.

## Position Sizing

| Score   | Size          |
|---------|---------------|
| >= 75   | Full Size ✅  |
| >= 60   | Half Size ⚡  |
| >= 45   | Quarter ⚠️    |
| < 45    | No Trade ⛔   |

## Final Decision Engine

App must always answer:
1. Should I sell this option?
2. At what strike?
3. At what size?
4. What happens next in the wheel?

## Architecture

- `data/provider.py` — yfinance wrapper, SSL bypass for corporate proxy
- `data/common.py` — shared data utilities (expiration, earnings, helpers)
- `data/store.py` — persistence (SQLite locally, Postgres via `DATABASE_URL` on Railway): prefs, trades, IV history
- `indicators/technical.py` — SMA, EMA, Bollinger Bands, MACD, RSI, ATR
- `indicators/support_resistance.py` — pivot-based S/R detection
- `scoring/regime.py` — 6-regime classifier
- `scoring/common.py` — shared scoring utilities
- `scoring/covered_call.py` — CC scoring engine
- `scoring/cash_secured_put.py` — CSP scoring engine
- `scoring/engine.py` — recommendation selection + explanations
- `ui/chart.py` — Plotly 3-panel chart
- `ui/recommendations.py` — Streamlit card rendering
- `scoring/assignment.py` — chart-aware probability of assignment, CC-vs-CSP picks (Screener)
- `ui/assignment_view.py` — Screener "Max Premium · Low Assignment" panel
- `scoring/csp_premium.py` — same-day CSP scorer (Daily Scanner)
- `ui/scanner.py` — same-day CSP scan (records ATM IV daily for true IV rank)
- `ui/day_desk.py` — Day Trade tab: signal board, open day trades
- `ui/wheel_desk.py` — Wheel tab: weekly puts and covered calls
- `ui/risk_view.py`, `ui/edge_view.py` — Positions and My Edge tabs
- `ui/auth.py` — optional `APP_PASSWORD` gate
- `ui/personal_data.py` — private data: Fidelity files, tracked day trades (session, or DB with a password)
- `ui/style.py` — shared CSS and card helpers
- `indicators/intraday.py` — VWAP, 9 EMA, RSI, opening range from 5-minute bars
- `scoring/entry_signal.py` — entry and exit signals
- `scoring/opportunity.py` — seven-factor ranking score
- `scoring/weekly.py` — best weekly put or call per ticker
- `portfolio/fidelity_import.py` — Fidelity activity and positions parsers
- `portfolio/shorts.py` — short options per account, trading week, shares free for calls
- `portfolio/edge.py` — trade matching and results by strategy
- `portfolio/edge_rules.py` — plain rules and per-ticker record from your trades
- `portfolio/household.py` — household caps and contract sizing
- `portfolio/day_pnl.py` — today's trades, loss limit
- `scoring/roll_events.py` — earnings / IV-event awareness for rolls (event move, event-adjusted credit)
- `app/main.py` — Streamlit entry point
- `config.py` — secrets loader (dotenv)

## Python Environment

- Python 3.14.3 via uv at `C:\Users\leeha\AppData\Roaming\uv\python\cpython-3.14.3-windows-x86_64-none\python.exe`
- Always use `.venv\Scripts\python.exe` (never bare `python` or `streamlit`)
- Run app: `.venv\Scripts\python.exe -m streamlit run app/main.py`
- Run tests: `.venv\Scripts\pytest tests/ -q`
