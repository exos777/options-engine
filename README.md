# Options Desk

A Streamlit app for selling options premium two ways: same-day cash-secured
puts, and the weekly wheel. It finds and tracks trades. It never places orders.

---

## Tabs

| Tab | What it does |
|---|---|
| **Risk** | Home tab. Upload Fidelity positions and activity once; shows household put obligations against your caps and feeds the other tabs |
| **Day Trade** | Scans high-premium names, then watches up to 10 live and marks each WAIT, WATCH, ENTRY CONFIRMED or INVALIDATED. Tracks open day trades against a 50% target, 2× stop and 3:45 pm close |
| **Wheel** | Best 7–14 day put per ticker, covered calls on shares you hold, and the single-ticker screener with charts |
| **Manage & Roll** | Pick from your own options expiring this week, largest assignment first. Roll, assign or close, with the current option's result shown separately |
| **My Edge** | Your real results by strategy, ticker and days to expiration, from Fidelity activity exports |

Signal thresholds and score weights are starting points. They have not been
backtested.

**Scoring weights:** Premium · Delta · Liquidity · Chart Alignment · Cost Basis / Buy Price.
All weights shift by risk profile (Conservative / Balanced / Aggressive).

---

## Requirements

- Python 3.11+
- Internet connection
- `TRADIER_TOKEN` for live quotes. Without it the app falls back to delayed
  Yahoo data and never confirms a day-trade entry

---

## Setup

```bash
# 1. Clone / open the project folder
cd options-engine

# 2. Create a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Run the App

```bash
streamlit run app/main.py
```

The app opens at `http://localhost:8501` in your browser.

---

## Storage (tracked trades, watchlist, preferences)

Everything the app remembers lives in one database:

| Where | Backend |
|---|---|
| Local | SQLite file `data/options_engine.db` (created automatically, gitignored) |
| Railway (cheapest) | SQLite on a Railway Volume, via `OPTIONS_DB_URL` |
| Railway (alternative) | Postgres, via `DATABASE_URL` |

Railway wipes the container on every deploy, so pick one (one-time setup):

- **Volume:** right-click the app service → **Attach Volume**, mount path `/data`.
  Then add the variable `OPTIONS_DB_URL` = `sqlite:////data/options_engine.db`
  (four slashes) and deploy.
- **Postgres:** **+ Create → Database → PostgreSQL**, then on the app service
  **Variables → Add Reference →** the Postgres service's `DATABASE_URL`.

The Day Trade tab warns you if saved data would be lost on the next deploy.

---

## Privacy

Set `APP_PASSWORD` before you host this anywhere public. Without it, anyone
with the link can open the app. Uploaded files, tracked trades and the
Manage & Roll form are then kept in the browser session only and never saved
or shown to others. With a password they are saved in the database.

---

## Run Tests

```bash
# From the project root
pytest tests/ -v
```

All tests are pure unit tests — no network calls required.

---

## Project Structure

See the Architecture section of [CLAUDE.md](CLAUDE.md).

---

## How the Scoring Works

### Covered Calls

| Component | Weight (Balanced) | Notes |
|---|---|---|
| Premium / Ann. Return | 20% | Logistic curve; target ~25% APY for Balanced |
| Delta | 25% | Lower delta → higher score; hard filter above max |
| Liquidity (OI + spread) | 20% | Log-scaled OI + linear spread penalty |
| Chart Alignment | 20% | Regime multiplier × sweet-spot OTM distance |
| Cost Basis | 15% | Full score above basis; zero if below break-even (unless allowed) |

### Cash-Secured Puts

| Component | Weight (Balanced) | Notes |
|---|---|---|
| Premium / Ann. Return | 20% | Same logistic curve |
| Delta | 25% | Low abs(delta) preferred |
| Liquidity | 20% | Same as above |
| Chart Alignment | 20% | Bonus for strikes at/below support |
| Buy Price Proximity | 15% | Net cost vs. desired acquisition price |

### Chart Regime Rules

| Regime | CC Trade Bias | CSP Trade Bias |
|---|---|---|
| Bullish | Go — favor farther OTM | Go |
| Neutral | Caution — closer OTM OK | Caution |
| Near Resistance | Caution — strikes just above R score well | Neutral |
| Near Support | Go | Go — strikes near support score highest |
| Overextended | Caution | Caution |
| Bearish | **Skip** — scores reduced 65% | **Skip** |

### Risk Profiles

| Profile | Max Delta | Weight Shift |
|---|---|---|
| Conservative | 0.30 | More weight on delta + chart |
| Balanced | 0.40 | Even distribution |
| Aggressive | 0.50 | More weight on premium |

---

## Data Source

Tradier supplies quotes, chains, greeks and 5-minute bars when `TRADIER_TOKEN`
is set. Yahoo Finance is the fallback, about 15 minutes delayed.
