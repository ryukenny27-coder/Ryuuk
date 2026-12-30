"""Historical replay, not proof of profitability. Restores live predictor gates."""
from .settlement import paper_result


def backtest(predictor, candles, timeframe, payout_percent=None):
    payout = predictor.cfg.payout_percent if payout_percent is None else payout_percent
    flags = (predictor.respect_session, predictor.respect_budget, predictor.respect_cap)
    news = predictor.news
    trades = []
    try:
        predictor.respect_session = predictor.respect_budget = predictor.respect_cap = False
        predictor.news = None  # current calendar cannot represent historical news
        step = 60 if timeframe == '1m' else 180
        for i in range(35, len(candles) - 1):
            if candles[i + 1]['ts'] - candles[i]['ts'] != step:
                continue
            signal = predictor.predict(candles[:i + 1], timeframe)
            if signal:
                trades.append(paper_result(vars(signal), candles[i + 1], payout))
    finally:
        predictor.respect_session, predictor.respect_budget, predictor.respect_cap = flags
        predictor.news = news
    wins = sum(t['result'] == 'win' for t in trades)
    losses = len(trades) - wins
    expectancy = sum(t['pnl'] for t in trades) / len(trades) if trades else 0.
    result = dict(phase='backtest', timeframe=timeframe, signals=len(trades), trades=len(trades),
                  wins=wins, losses=losses, win_rate=wins/len(trades) if trades else 0.,
                  expectancy=expectancy, warning='Historical replay; current model may have trained on this history. Not independent validation.')
    predictor.db.log_metrics('backtest', len(trades), wins, losses, expectancy, result)
    return result
