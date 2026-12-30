"""Transactional state + paper orders, shared by SQLite and Postgres."""
from contextlib import contextmanager
import json


class PaperStateMixin:
    @contextmanager
    def _paper_connection(self):
        with self._lock:
            if hasattr(self, 'path'):
                with self._conn() as connection:
                    yield connection
            else:
                with self._conn.transaction():
                    yield self._conn

    def load_paper_state(self):
        with self._paper_connection() as connection:
            row = connection.execute("SELECT value FROM runtime_state WHERE key='paper'").fetchone()
        return json.loads(row[0]) if row else None

    def save_paper_state(self, state, signal=None, trade=None):
        """Order/result and corresponding state transition commit together."""
        def sql(text):
            return text if hasattr(self, 'path') else text.replace('?', '%s')
        with self._paper_connection() as connection:
            if signal is not None:
                row = connection.execute(sql(
                    'INSERT INTO signals (ts,pair,timeframe,direction,confidence,entry,target,stop,'
                    'regime,vote_json,model_prob) VALUES (?,?,?,?,?,?,?,?,?,?,?) RETURNING id'),
                    (signal['ts'], signal['pair'], signal['timeframe'], str(signal['direction']),
                     signal['confidence'], signal['entry'], signal['target'], signal['stop'],
                     signal['regime'], json.dumps(signal.get('votes', {})), signal.get('model_prob'))
                ).fetchone()
                state['pending']['id'] = row[0]
                for event in state['outbox']:
                    if event['kind'] == 'signal':
                        event['text'] = event['text'].replace('{signal_id}', str(row[0]))
            if trade is not None:
                connection.execute(sql(
                    'INSERT INTO trades (signal_id,ts,pair,direction,stake,payout,result,pnl,entry,exit) '
                    'VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT (signal_id) DO NOTHING'),
                    tuple(trade.get(k) for k in ('signal_id','ts','pair','direction','stake',
                                               'payout','result','pnl','entry','exit')))
            connection.execute(sql(
                "INSERT INTO runtime_state (key,value) VALUES ('paper',?) "
                'ON CONFLICT (key) DO UPDATE SET value=excluded.value'),
                (json.dumps(state, allow_nan=False),))
