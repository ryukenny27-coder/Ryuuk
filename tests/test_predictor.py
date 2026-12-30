import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from ryuuk.config import Config
from ryuuk.predictor import Predictor
from ryuuk.indicators import Vote
from ryuuk.voting import run_vote
from test_paper import history


class PredictorTests(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, {'RYUUK_ENV_FILE': '/nonexistent'}, clear=True):
            self.cfg = Config(confidence_threshold=.6)
        self.model = Mock(vote_weights={})
        self.predictor = Predictor(self.model, Mock(), respect_session=False, cfg=self.cfg)
        self.predictor.respect_budget = self.predictor.respect_cap = False

    def result(self, direction, probability):
        self.model.predict_proba.return_value = probability
        votes = SimpleNamespace(confirmed=True, direction=direction, margin=.8, votes=[])
        with patch('ryuuk.predictor.detect_regime', return_value=SimpleNamespace(name='trending')), \
             patch('ryuuk.predictor.run_vote', return_value=votes):
            return self.predictor.predict(history(), '1m')

    def test_both_kinds_of_model_disagreement_are_blocked(self):
        self.assertIsNone(self.result(1, .2))
        self.assertIsNone(self.result(-1, .8))

    def test_prediction_points_at_next_candle_not_wall_clock(self):
        signal = self.result(1, .9)
        self.assertEqual(signal.ts, 3000)
        self.assertEqual(signal.direction, 1)

    def test_high_strength_abstention_is_not_an_active_vote(self):
        result = run_vote([Vote('one', 1, .9), Vote('two', 1, .9), Vote('abstain', 0, .9)])
        self.assertFalse(result.confirmed)
        self.assertEqual(result.active_votes, 2)

    def test_no_model_means_no_signal(self):
        self.assertIsNone(self.result(1, None))
