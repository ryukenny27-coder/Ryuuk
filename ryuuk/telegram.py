"""Owner-only Telegram control room. No broker integration or real order APIs."""
import time
import requests


MAIN_MENU = {'inline_keyboard': [
    [{'text': '🎯 Signals', 'callback_data': 'signals'}, {'text': '👤 Account', 'callback_data': 'account'}],
    [{'text': '🧠 Model', 'callback_data': 'model'}, {'text': '🔧 Fix issues', 'callback_data': 'fix'}]]}
SIGNALS_MENU = {'inline_keyboard': [
    [{'text': '▶ Generate 20', 'callback_data': 'generate'}, {'text': '⏹ Stop', 'callback_data': 'stop'}],
    [{'text': '🏠 Main menu', 'callback_data': 'start'}]]}


class TelegramClient:
    def __init__(self, token, chat_id):
        self._base = f'https://api.telegram.org/bot{token}/'
        self.chat_id = chat_id

    def call(self, method, payload):
        # Never print HTTP exception messages: URLs include the bot token.
        try:
            response = requests.post(self._base + method, json=payload, timeout=(5, 35))
            response.raise_for_status()
            result = response.json()
            if not result.get('ok'):
                if method == 'editMessageText' and 'message is not modified' in result.get('description', '').lower():
                    return True
                raise RuntimeError('Telegram rejected request')
            return result['result']
        except (requests.RequestException, ValueError, KeyError) as exc:
            raise RuntimeError(f'Telegram unavailable ({type(exc).__name__})') from None

    def updates(self, offset):
        return self.call('getUpdates', {'offset': offset, 'timeout': 25,
                                       'allowed_updates': ['message', 'callback_query']})

    def send(self, text, menu=None):
        payload = dict(chat_id=self.chat_id, text=text)
        if menu:
            payload['reply_markup'] = menu
        return self.call('sendMessage', payload)

    def edit(self, message_id, text, menu=None):
        payload = dict(chat_id=self.chat_id, message_id=message_id, text=text)
        if menu:
            payload['reply_markup'] = menu
        return self.call('editMessageText', payload)

    def register(self):
        return self.call('setMyCommands', {'commands': [
            {'command': 'start', 'description': 'Open control room'},
            {'command': 'signals', 'description': 'Generate / stop paper signals'},
            {'command': 'account', 'description': 'Your bot profile'},
            {'command': 'model', 'description': 'Learning and test results'},
            {'command': 'fix', 'description': 'Check health and attempt safe recovery'}]})


class ControlRoom:
    def __init__(self, engine, trainer, cfg, repair):
        self.engine, self.trainer, self.cfg, self.repair = engine, trainer, cfg, repair

    def authorized(self, update):
        callback = update.get('callback_query')
        message = callback.get('message', {}) if callback else update.get('message', {})
        sender = callback.get('from', {}) if callback else message.get('from', {})
        return (bool(self.cfg.telegram_owner_id) and bool(self.cfg.telegram_chat_id)
                and str(sender.get('id')) == str(self.cfg.telegram_owner_id)
                and str(message.get('chat', {}).get('id')) == str(self.cfg.telegram_chat_id)
                and message.get('chat', {}).get('type') == 'private')

    def handle(self, update):
        """Return response + keyboard, or None for unauthorized updates."""
        if not self.authorized(update):
            return None
        callback = update.get('callback_query')
        message = callback['message'] if callback else update['message']
        if not callback and time.time() - message.get('date', 0) > 120:
            return 'Old command ignored. Open /start again.', MAIN_MENU
        sender = callback['from'] if callback else message['from']
        self.engine.state['profile'] = dict(id=sender['id'], name=sender.get('first_name', 'Owner'))
        self.engine.save()
        command = callback.get('data', '') if callback else message.get('text', '').split(' ')[0].lstrip('/').split('@')[0]
        state = self.engine.state
        if command == 'generate':
            return self.engine.start(), SIGNALS_MENU
        if command == 'stop':
            return self.engine.stop(), SIGNALS_MENU
        if command == 'signals':
            recent = self.engine.db.get_recent_signals(self.cfg.pair, limit=5)
            lines = [f"Session: {'Running' if state['active'] else 'Stopped'} · {state['completed']}/{self.cfg.session_trade_target}",
                     f"Wins: {state['wins']} · Losses: {state['losses']} · AVOIDs: {state['avoids']}",
                     'Pending result: ' + ('Yes' if state['pending'] else 'No'),
                     'Latest paper signals (historical, not entries now):']
            for signal in recent:
                direction = 'LONG' if signal['direction'] in (1, '1', 'LONG') else 'SHORT'
                lines.append(f"#{signal['id']} {direction} {signal['timeframe']} · "
                             f"{time.strftime('%d %b %H:%M UTC', time.gmtime(signal['ts']))}")
            return '\n'.join(lines), SIGNALS_MENU
        if command == 'account':
            mode = 'DEMO — synthetic' if self.cfg.use_demo_data else 'LIVE DATA'
            trades = self.engine.db.recent_trades(self.cfg.pair, limit=1000)
            wins = sum(t['result'] == 'win' for t in trades)
            losses = sum(t['result'] == 'loss' for t in trades)
            return (f"👤 {state['profile']['name']} · ID {sender['id']}\nEUR/USD · {mode}\n"
                    f"Last {len(trades)} paper records: {wins} wins / {losses} losses\n"
                    f"Simulated P&L: {sum(t['pnl'] or 0 for t in trades):+.2f} units\n"
                    'No broker account. No real money.'), MAIN_MENU
        if command == 'model':
            import json
            model = self.trainer.load_active()
            record = self.engine.db.active_model()
            metrics = json.loads(record['metrics_json']) if record and model else {}
            status = self.trainer.last_status
            return (f"🧠 Model: {'Loaded' if model else 'Not ready — no forced signals'}\n"
                    f"Version: {model.trained_at if model else 'None'}\n"
                    f"Holdout samples: {metrics.get('holdout_samples', 0)}\n"
                    f"Holdout accuracy: {metrics.get('holdout_accuracy', 0):.1%}\n"
                    f"Shadow candidate: {'Testing' if self.trainer.candidate_path.exists() else 'None'}\n"
                    f"{status}\n95% wins is a goal, not a guarantee. Demo results prove no live edge."), MAIN_MENU
        if command == 'fix':
            self.repair()
            return '🔧 Health check queued. I will retry data/news, check storage, and reload a valid model. No data deletion or safety bypass.', MAIN_MENU
        mode = 'DEMO — synthetic' if self.cfg.use_demo_data else 'LIVE DATA'
        return (f"🐉 RYUUK · EUR/USD\n{mode} · Paper only\n"
                f"Session: {'Running' if state['active'] else 'Stopped'} · {state['completed']}/{self.cfg.session_trade_target}\n"
                f"Wins: {state['wins']} · Losses: {state['losses']} · AVOIDs: {state['avoids']}\n"
                f'Checks every {self.engine.cadence // 60} minutes. One pending trade at a time.\n'
                'Background learning checks each minute. Choose an option below.'), MAIN_MENU
