"""Lightweight live dashboard — shows recent signals, trade results, and
live status (signal count today, loss budget, active model).
Runs locally, no cloud, no accounts.
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from .config import get_config


def create_app(db) -> FastAPI:
    cfg = get_config()
    app = FastAPI(title="Ryuuk")
    signals_store: list[dict] = []

    @app.post("/api/signal")
    def push_signal(sig: dict):
        signals_store.insert(0, sig)
        signals_store.sort(key=lambda s: s["ts"], reverse=True)
        del signals_store[100:]
        return {"ok": True}

    @app.get("/api/state")
    def state():
        trades = db.recent_trades(cfg.pair)
        wins = sum(1 for t in trades if t["result"] == "win")
        budget = db.loss_budget_status(cfg.pair)
        return {
            "pair": cfg.pair,
            "signals_today": db.signals_today(cfg.pair),
            "signals_min": cfg.signals_per_day_min,
            "signals_max": cfg.signals_per_day_max,
            "recent_trades": trades[:20],
            "trade_wins": wins,
            "trade_total": len(trades),
            "win_rate": round(wins / len(trades), 4) if trades else 0.0,
            "loss_budget": budget,
            "active_model": db.active_model(),
        }

    @app.get("/api/signals")
    def signals():
        return db.get_recent_signals(cfg.pair, limit=50)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse("""
<!doctype html><html><head><meta charset="utf-8"><title>Ryuuk</title>
<style>
 body{font-family:monospace;background:#0f1419;color:#d7e0e8;margin:2rem}
 h1{color:#4ec9b0} .card{background:#1a2129;border-radius:8px;padding:1rem;margin:1rem 0}
 .win{color:#6ec07a} .loss{color:#e06c75} .muted{color:#7a8a96}
 table{border-collapse:collapse} td,th{padding:.3rem .8rem;border-bottom:1px solid #2a3440}
</style></head><body>
<h1>Ryuuk — EUR/USD 1m/3m Signals</h1>
<div id="status" class="card">Loading…</div>
<div id="signals"></div>
<script>
async function tick(){
  const s = await (await fetch('/api/state')).json();
  const b = s.loss_budget;
  document.getElementById('status').innerHTML =
    `<b>Signals today:</b> ${s.signals_today} / ${s.signals_max} (min ${s.signals_min})<br>
     <b>Trades:</b> ${s.trade_total} | Wins: ${s.trade_wins} | Win rate: <span class="${s.win_rate>=0.95?'win':'loss'}">${(s.win_rate*100).toFixed(1)}%</span><br>
     <b>Loss budget (last 20):</b> ${b.losses} loss / ${b.trades} trades
     <span class="${b.breached?'loss':'win'}">${b.breached?'BREACHED — stand down':'OK'}</span>`;
}
setInterval(tick, 2000); tick();
</script></body></html>""")

    return app
