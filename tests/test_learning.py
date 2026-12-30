import tempfile
import unittest
from pathlib import Path
from ryuuk.features import supervised_samples
from ryuuk.model import SignalModel


def candles(n=130):
    return [dict(ts=i*60, open=1., high=1.2, low=.8,
                 close=1.1 if i % 2 else .9, volume=1) for i in range(n)]


class LearningTests(unittest.TestCase):
    def test_labels_are_from_next_candle(self):
        rows = candles()
        samples = list(supervised_samples(rows))
        self.assertEqual(len(samples), len(rows)-30)
        for window, _, label in samples:
            target = rows[len(window)]
            self.assertEqual(label, 1 if target['close'] > target['open'] else -1)
            self.assertNotEqual(window[-1]['close'], target['close'])

    def test_missing_next_candle_is_not_training_sample(self):
        rows = candles()
        rows[31]['ts'] += 1
        samples = list(supervised_samples(rows))
        self.assertLess(len(samples), len(rows)-30)
        for window, _, _ in samples:
            recent = window[-30:]
            self.assertTrue(all(b['ts'] - a['ts'] == 60 for a,b in zip(recent, recent[1:])))

    def test_json_round_trip_and_pickle_rejection(self):
        model = SignalModel()
        model.train(candles())
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'model.json')
            model.save(path)
            restored = SignalModel()
            self.assertTrue(restored.load(path))
            self.assertEqual(model.predict_proba(candles()), restored.predict_proba(candles()))
            self.assertFalse(restored.load(str(Path(directory) / 'legacy.pkl')))
            Path(path).write_text('{bad')
            self.assertFalse(restored.load(path))
