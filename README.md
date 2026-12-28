# Ryuuk

An adaptive, self-training trading bot that predicts **EUR/USD** 1-minute and 3-minute
candles **before** the trade window opens, and sends instant high-quality signals
for binary-options trading (Pocket Option / Quotex).

**Signals only — no live order placement.** Data, signals, trades, models and
metrics all live in your **Supabase** Postgres database (SQLite fallback offline).

## What it does

- Streams live EUR/USD candles from **Twelve Data** (WebSocket — no polling lag)
- Runs **all trading methods** as non-lagging indicators: trend, momentum,
  mean reversion, breakout, volatility, scalping
- **Majority voting**: each indicator votes LONG/SHORT/ABSTAIN, weighted by
  historical performance; split vote = no trade
- **Model prediction** blends vote direction with learned probability
- **Adaptive**: auto regime detection (trending / ranging / volatile / dead)
  adjusts confidence thresholds and strategy weights automatically
- **Quality gates**: 10–20 signals/day, London/NY session only, **news filter**
  (no trades 10 min around high-impact releases), max 1 loss in 20 (rolling) —
  count flexes down, quality never does
- **Full auto lifecycle**: database storage → backtest → forward test →
  continuous retraining → promotion → maintenance & waste cleanup
- **Instant alerts**: Telegram + live web dashboard

## Setup (simple)

No GitHub, no cloud setup by you — the **Supabase** database is already created
(project `ryuuk`), and the schema is already in place.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
```

Open `.env` and set:

```
TWELVEDATA_API_KEY=your_key      # free tier at twelvedata.com
TELEGRAM_BOT_TOKEN=...           # optional
TELEGRAM_CHAT_ID=...             # optional
PAYOUT_PERCENT=80                # your platform's payout

# Supabase connection (pre-filled for the ryuuk project)
SUPABASE_DB_URL=postgresql://postgres:ryuukdb2026pass@db.pelmamzhuntczwsodzwn.supabase.co:5432/postgres
SUPABASE_PROJECT_REF=pelmamzhuntczwsodzwn
```

The connection string is pre-filled; if Supabase rotates it, copy a fresh one from
**Project Settings → Database → Connection string**. Without a Twelve Data key the
bot runs in **DEMO mode** (synthetic data), and without the Supabase URL it falls
back to local SQLite — everything still works.

## Commands

```bash
python -m ryuuk.main demo       # quick end-to-end run on synthetic data
python -m ryuuk.main train      # train + validate + register a model
python -m ryuuk.main backtest   # backtest 1m and 3m on real history
python -m ryuuk.main live       # live stream + dashboard + auto-retrain loop
```

The dashboard opens at `http://localhost:8787` when running `live`.

## How to use it

1. Run `backtest` — check the win rate and expectancy on real history.
2. Run `live` — the bot streams, predicts, and alerts (Telegram + dashboard).
3. It retrains itself every hour, promotes only better models, and prunes waste.

**The win-rate target (max 1 loss in 20) is enforced live** — if the rolling
budget is breached, the bot stops sending signals until the next retrain
re-validates. Signals only fire in the London/NY window (08:00–16:00 GMT).

## Config

Everything lives in `ryuuk/config.py` (defaults) and `config.yaml` (optional overrides).
