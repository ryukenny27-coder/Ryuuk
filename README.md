# 🐉 Ryuuk — EUR/USD paper-trading control room

**Fake money only. No broker login, no real order placement.**

Ryuuk watches EUR/USD, looks for setups every five minutes, records paper results,
and tests new models in the background. **19 wins in 20 and at most 2 AVOIDs are
aspirational training targets, not guarantees or enforced statistics.** Losses
and AVOIDs are never hidden. Weak setups are never forced.

## Telegram menu

| Button / command | What it does |
|---|---|
| Start `/start` | Open the control room |
| Signals `/signals` | View session progress and latest historical signals |
| ▶ Generate 20 | Start a session aiming for 20 completed paper trades |
| ⏹ Stop | Stop new session signals; still publish the pending result |
| Account `/account` | User profile and recent paper results, not a broker account |
| Model `/model` | Loaded model, validation results, and learning status |
| Fix issues `/fix` | Retry data/news, check storage, reload a valid model, report remaining issues |

Only the configured **numeric owner ID in the configured private chat** can use
controls. Unauthorized updates are ignored. Old queued commands are discarded on
first startup; send `/start` after the process is running. Use one bot token per
service; remove any existing Telegram webhook before using long polling.

### Signal sessions

1. Press **Generate 20**.
2. On each five-minute boundary, evaluate fresh, completed candles.
3. Send **LONG**, **SHORT**, or **AVOID**. Default expiry: **1 minute**.
4. After LONG/SHORT, wait for its exact expiry candle and save the paper result.
5. Publish that result **before any new prediction**. Failed delivery blocks new
   signals and is retried. Messages may be duplicated after an ambiguous network
   failure; trade results are recorded only once. Expired alerts are marked historical.
6. Finish after 20 completed paper trades, or press Stop. AVOIDs and missing-data
   VOID results do not count toward the 20. One loss or two AVOIDs do **not** stop
   the session or relax checks. A session can take much longer than 100 minutes.

Stop affects the visible session, **not background paper practice or learning**.
To stop everything, shut down the process/container. Restart recovers saved state.
Do not delete the database while a paper trade is pending.

## Quick local test (no credentials)

Requires Python 3.10+; the continuous service's SQLite process lock requires Linux/macOS
(the supplied Docker setup uses Linux).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ryuuk.main demo
```

`demo` always uses synthetic data and a disposable SQLite database, even if your
local environment contains production credentials. Demo results prove no real-market edge.

## Configure Telegram and data

```bash
cp .env.example .env
```

Fill these values **locally, never in chat or Git**:

- `TELEGRAM_BOT_TOKEN`: token from Telegram's BotFather.
- `TELEGRAM_OWNER_ID`: your numeric Telegram user ID.
- `TELEGRAM_CHAT_ID`: your numeric private-chat ID. Open your bot and send `/start`.
- `TWELVEDATA_API_KEY`: a market-data key; empty means **DEMO**, not live market data.
- `PAPER_TIMEFRAME`: `1m` (default) or `3m`. Five-minute checks use 1m;
  UTC-aligned 3m candles are eligible on common 15-minute boundaries instead.

Then run:

```bash
python -m ryuuk.main live
```

The service does **not** start the old unauthenticated web dashboard or open any
HTTP ports. Telegram controls use outbound polling. Without complete Telegram
configuration it runs background paper practice only.

Market data uses Twelve Data's **REST time-series polling**, not assumed WebSocket
candle messages. It requests UTC `1min` / `3min` data and ignores forming, malformed,
duplicate, stale, or discontinuous inputs. Check your provider's current plan,
rate limits, interval support, and candle finalization. There is no automatic
switch from failed live data to synthetic data.

### Connection fixes and diagnostics

```bash
python -m ryuuk.main doctor
```

This prints a credential-safe report without opening the database, polling Telegram,
or creating paper trades. It does make network calls and consume market API credits.
It reads `.env` explicitly through the normal config loader, including on Termux.

**News:** the former Twelve Data `/economic_calendar` route returned 404. It has
been removed. Live news gating now requests the public weekly scheduled-events
JSON at `https://nfs.faireconomy.media/ff_calendar_thisweek.json` separately, without
sending the Twelve Data key or any other credentials. The adapter selects EUR/USD
high-impact events and blocks relevant holiday dates for the whole exported day.
Offset-aware timestamps are converted to UTC. Empty/malformed responses, ambiguous
impacts, old/mixed weeks, expired coverage, stale cache and HTTP errors **block new
signals**, not silently return an empty calendar. A week with no relevant releases
can be clear only if the nonempty full weekly feed passed validation.

Successful responses are cached for 15 minutes; failed requests also back off for
at least 15 minutes (bounded 429 Retry-After support). The cache is process-local;
avoid repeated restarts or running `doctor` immediately before starting `live`,
which can trigger publisher rate limits. A cached read does not reset
its original download time. This is a **third-party public feed**, not a complete
or guaranteed news service: coverage is inferred from its `thisweek` contract and
event dates. Follow the publisher's terms and rate limits. Unscheduled news and
missing/rescheduled releases remain limitations. Live access from this environment
was not tested; the adapter is tested with controlled responses based on the public
schema used by other integrations. Run `doctor` on your phone to verify actual access.

**Prices:** candle timestamps denote the **open**, not the close. A 1-minute
candle whose open is 134 seconds old closed 74 seconds ago. The entry limit remains
**30 seconds after close**; it has not been loosened. At eligible five-minute
boundaries, live polling can make up to three attempts, ten seconds apart, to catch
a just-published candle. Attempts are bounded by the original entry window; a slow
HTTP response can finish later but cannot authorize a late signal. These retries
consume additional credits. Outside eligible boundaries only one poll is made.

Health reports distinguish a normal late-in-the-minute entry-window closure from
a feed that is a whole candle behind. If the provider keeps delivering candles
more than 30 seconds after close, **1-minute signals remain blocked**. Code cannot
turn delayed market data into real-time data; a suitable timely feed is still needed.

## Continuous learning

- Data/results and learning scheduler wake roughly every minute while running.
- Expensive retraining runs hourly, off the event loop, with one training job at a time.
- Features end at candle T; the label is candle T+1. Gaps are excluded.
- Older 75% trains; newer 25% validates. Minimum sample counts and positive simulated
  holdout expectancy are required. Candidates are compared on the **same holdout**.
- Initial model: holdout-qualified, paper-only probation. If none qualifies, stay untrained.
- Upgrades: additionally beat the incumbent on at least 100 **forward shadow predictions**
  recorded before their target candle exists, with positive simulated expectancy.
- Accepted upgrades load into the running predictor. Demo/live models and 1m/3m
  models are not mixed. Use separate databases and state directories when changing modes.
- Shadow evaluation measures direction predictions, not the full filtered signal strategy.
  Small gains are not statistical proof; repeated validation selection can overfit.
- Current safeguards check weekday/session (default 08:00–16:00 UTC), fresh data,
  known news, market regime, indicator voting, and model agreement/confidence.
- No promise of a minimum signal count, calibrated probability, profitable strategy,
  or automatic recovery from every failure. **There is no automatic performance rollback yet.**

Six indicator groups vote: trend, momentum, mean reversion, breakout, volatility,
and scalping. The implemented model is pure-Python logistic regression. Its blend
with vote strength is a **score**, not a verified win probability.

Paper settlement compares the target candle's close with its open. Stake is 1
simulated unit; default win payout is 0.8 units, loss is -1. Flat candles are losses.
Missing expiry candles become VOID, never invented wins. Prices from a data feed
can differ from your broker; this does not reproduce actual execution.

## Storage and security

Default: local `ryuuk.db` for candles, paper records, models metadata, user profile,
session state, Telegram update offset, and durable notification outbox.
Model JSON files and health heartbeat: `.ryuuk/`. Keep both on persistent storage.
Only one service may use a database/bot at a time (SQLite file lock / Postgres advisory lock).

Optional Supabase: set `SUPABASE_DB_URL` with an appropriately restricted Postgres
connection string, provision `sql/schema.sql`, then run. Use a direct or **session-pooler**
connection, not transaction pooling (the service uses session advisory locks).
The application can create its runtime-state table/index but not the entire schema.
Postgres integration requires a separate deployment test; automated tests cover SQLite.
Existing duplicate `trades.signal_id` values must be reviewed before adding the
unique index. No historical records are automatically deleted to make migration succeed.
Old pickle model files are deliberately rejected; retrain to produce versioned JSON.

**Earlier repository revisions contained a database password. Rotate it in Supabase
before using that database, update deployments, and review access logs. Removing it
from current files does not revoke it or erase history.**

Fix issues never rotates credentials, wipes data, resets losses, changes strategy
thresholds, or bypasses news checks. Missing keys, unsupported APIs, broken schemas,
and unavailable infrastructure can require manual action.

## Run continuously with Docker

Create `.env` first, then:

```bash
docker compose up -d --build
docker compose logs -f
# Stop everything:
docker compose down
```

One service, persistent named volume, non-root user, restart policy, no published
ports. A heartbeat health check detects a stalled process, not profitable predictions
or guaranteed market-data health. Docker restart policies restart exited containers,
not merely unhealthy ones. An always-on host with outbound Telegram/Twelve Data access
is still required. Forex is not open all weekend; learning cannot create missing data.
Deployment has been supplied, not performed or tested against live services.

## Developer checks

```bash
pip install -r requirements-dev.txt
ruff check ryuuk tests --select F
python -m unittest discover -s tests -v
python -m compileall -q ryuuk tests
pip check
```

Tests use temporary SQLite databases, synthetic data, fake clocks, and mocked
network calls. CI runs on Python 3.10–3.13.

Other commands:

```bash
python -m ryuuk.main train
python -m ryuuk.main backtest
```

`backtest` is an explicitly labelled historical replay that may overlap training;
it is **not independent validation**. Historical replay temporarily disables live
session/cap/loss/news gates and restores them afterwards. Paper service treats the
95% goal and low AVOID count as targets, not live loss-budget or daily-cap stops.
Default strategy parameters can be overridden in local, ignored `config.yaml`;
copy `config.example.yaml` as a starting point. Do not loosen gates to manufacture wins.
