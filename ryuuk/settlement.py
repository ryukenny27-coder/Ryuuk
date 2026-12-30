"""Explicit paper-only expiry rules. A flat candle is a loss (conservative)."""


def paper_result(signal, candle, payout_percent):
    direction = 1 if signal['direction'] in (1, '1', 'LONG', 'long') else -1
    move = candle['close'] - candle['open']
    won = move * direction > 0
    return dict(signal_id=signal.get('id'), ts=candle['ts'], pair=signal['pair'],
                direction='LONG' if direction > 0 else 'SHORT', stake=1.0,
                payout=payout_percent, result='win' if won else 'loss',
                pnl=payout_percent / 100 if won else -1.0,
                entry=candle['open'], exit=candle['close'])
