"""Legacy paper-settlement adapter; live sessions use the transactional PaperEngine."""
from .config import get_config
from .settlement import paper_result


class ForwardTester:
    def __init__(self, db, alerter=None):
        self.cfg = get_config()
        self.db, self.alerter = db, alerter

    def settle_signal(self, signal_id, candles_after):
        if self.db.has_trade_for_signal(signal_id):
            return None
        signal = self.db.get_signal_by_id(signal_id)
        if not signal:
            return None
        target = next((c for c in candles_after if c['ts'] == signal['ts']), None)
        if not target:
            return None
        signal['id'] = signal_id
        trade = paper_result(signal, target, self.cfg.payout_percent)
        self.db.save_trade(trade)
        return trade
