import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ryuuk.config import Config
from ryuuk.db import SQLiteDatabase
from ryuuk.paper import PaperEngine
from ryuuk.telegram import ControlRoom, TelegramClient, SIGNALS_MENU
from ryuuk.trainer import Trainer
from ryuuk.data import DemoDataSource
from test_paper import FakePredictor


class TelegramTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with patch.dict(os.environ, {'RYUUK_ENV_FILE': '/nonexistent'}, clear=True):
            self.cfg = Config(telegram_owner_id='123', telegram_chat_id='123', state_dir=directory.name)
        self.engine = PaperEngine(SQLiteDatabase(str(Path(directory.name)/'test.db')), FakePredictor(), self.cfg)
        self.trainer = Trainer(self.engine.db, DemoDataSource(), self.cfg)
        self.repair = Mock()
        self.room = ControlRoom(self.engine, self.trainer, self.cfg, self.repair)

    def update(self, text='/start', user=123, chat=123, kind='private'):
        return {'update_id': 1, 'message': {'date': int(time.time()), 'text': text,
                'from': {'id': user, 'first_name': 'Owner'}, 'chat': {'id': chat, 'type': kind}}}

    def test_unauthorized_users_and_groups_cannot_control(self):
        for update in (self.update('/generate', user=999), self.update('/generate', chat=999),
                       self.update('/generate', kind='group')):
            self.assertIsNone(self.room.handle(update))
        self.assertFalse(self.engine.state['active'])
        self.assertEqual(self.engine.state['profile'], {})

    def test_start_stop_buttons_and_account(self):
        self.assertIn('PAPER', self.room.handle(self.update())[0].upper())
        update = self.update()
        callback = {'callback_query': {'id': 'callback', 'from': {'id': 123},
                                      'message': update['message'], 'data': 'generate'}}
        text, keyboard = self.room.handle(callback)
        self.assertTrue(self.engine.state['active'])
        self.assertEqual(keyboard, SIGNALS_MENU)
        self.assertIn('No real money', self.room.handle(self.update('/account'))[0])
        self.room.handle(self.update('/stop'))
        self.assertFalse(self.engine.state['active'])

    def test_old_message_cannot_start_session(self):
        update = self.update('/generate')
        update['message']['date'] -= 3600
        self.assertIn('ignored', self.room.handle(update)[0])
        self.assertFalse(self.engine.state['active'])

    def test_fix_is_safe_request_not_reset(self):
        self.engine.state['losses'] = 3
        self.room.handle(self.update('/fix'))
        self.repair.assert_called_once()
        self.assertEqual(self.engine.state['losses'], 3)

    def test_http_error_does_not_expose_token(self):
        import requests
        client = TelegramClient('SECRET-TOKEN', '123')
        with patch('ryuuk.telegram.requests.post', side_effect=requests.ConnectionError('SECRET-TOKEN')):
            with self.assertRaises(RuntimeError) as error:
                client.send('test')
        self.assertNotIn('SECRET-TOKEN', str(error.exception))
