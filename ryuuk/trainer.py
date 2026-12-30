"""Chronological validation followed by forward shadow comparison before upgrades."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from .config import get_config
from .features import build_context, supervised_samples
from .data import Candle, completed_candles
from .indicators import all_indicators
from .model import SignalModel
from .storage import write_json

log = logging.getLogger('ryuuk.trainer')


def _as_dict(c):
    return c if isinstance(c, dict) else vars(c).copy()


def evaluate(model, candles, step=60):
    correct = total = 0
    for window, _, label in supervised_samples(candles, step):
        probability = model.predict_proba(window)
        if probability is not None:
            correct += (1 if probability >= .5 else -1) == label
            total += 1
    return {'accuracy': correct / total if total else 0., 'samples': total}


class Trainer:
    def __init__(self, db, source, cfg=None):
        self.cfg = cfg or get_config()
        self.db, self.source = db, source
        self.model_dir = Path(self.cfg.state_dir) / 'models'
        self.candidate_path = self.model_dir / 'candidate.json'
        self.step = 60 if self.cfg.paper_timeframe == '1m' else 180
        self.mode = 'demo' if self.cfg.use_demo_data else 'live'
        self.last_status = 'Not trained this run'

    def compatible(self, model):
        return (getattr(model, 'data_mode', None) == self.mode
                and getattr(model, 'step', None) == self.step)

    def load_active(self):
        model = SignalModel()
        active = self.db.active_model()
        if active and model.load(active['model_path']) and self.compatible(model):
            return model
        return None

    def compute_vote_weights(self, candles):
        indicators = all_indicators()
        stats = {ind.name: [] for ind in indicators}
        for window, _, label in supervised_samples(candles, self.step):
            context = build_context(window)
            for indicator in indicators:
                vote = indicator.vote(context)
                if vote.strength >= .3 and vote.direction:
                    stats[indicator.name].append(vote.direction == label)
        # Shrink small samples toward neutral weights.
        return {name: max(.2, min(2., 2 * (sum(values) + 10) / (len(values) + 20)))
                for name, values in stats.items()}

    def run(self):
        """Expensive job; call in a worker thread, never on the live event loop."""
        try:
            if self.candidate_path.exists():
                self.last_status = 'Candidate is being shadow-tested; no duplicate training'
                return None
            candles = [_as_dict(c) for c in self.source.fetch_history(self.cfg.paper_timeframe, limit=1500)]
            now = int(time.time())
            candles = [vars(c).copy() for c in completed_candles([Candle(**c) for c in candles], self.step, now)]
            if len(candles) < self.cfg.train_min_samples:
                self.last_status = 'Not enough completed candles'
                return None
            n = int(len(candles) * self.cfg.holdout_ratio)
            train, holdout = candles[:-n], candles[-n:]
            candidate = SignalModel()
            candidate.step, candidate.data_mode = self.step, self.mode
            metrics = candidate.train(train, self.compute_vote_weights(train))
            result = evaluate(candidate, holdout, self.step)
            expectancy = result['accuracy'] * (self.cfg.payout_percent / 100 + 1) - 1
            metrics.update(holdout_accuracy=result['accuracy'], holdout_samples=result['samples'],
                           holdout_expectancy=expectancy, data_mode=self.mode, timeframe=self.cfg.paper_timeframe,
                           label_version=2, train_end=train[-1]['ts'], validation_end=holdout[-1]['ts'])
            if result['samples'] < self.cfg.validation_min_samples or expectancy <= 0:
                self.last_status = 'Candidate rejected: insufficient samples or nonpositive holdout expectancy'
                return None
            active = self.load_active()
            if active and result['accuracy'] <= evaluate(active, holdout, self.step)['accuracy']:
                self.last_status = 'Candidate rejected: did not beat active model on same holdout'
                return None
            path = candidate.save(str(self.model_dir / f'model_{time.time_ns()}.json'))
            if active:
                write_json(self.candidate_path, dict(path=path, metrics=metrics, observed=0,
                           candidate_wins=0, active_wins=0, last_ts=holdout[-1]['ts'],
                           pending=None, active_version=active.trained_at))
                self.last_status = 'Candidate entered unseen forward shadow testing'
                return {'path': path, 'metrics': metrics, 'promoted': False}
            self.db.register_model(metrics, path, note='bootstrap: holdout only; no proven win rate')
            self.last_status = 'Initial model accepted on holdout; paper-only probation'
            return {'path': path, 'metrics': metrics, 'promoted': True}
        except Exception as exc:
            # Never log exception text from HTTP/DB clients: it may contain secrets.
            self.last_status = f'Training failed ({type(exc).__name__})'
            log.warning('%s', self.last_status)
            return None

    def observe(self, candles):
        """Record predictions before their target exists; compare on later ticks only."""
        if not self.candidate_path.exists() or len(candles) < 30:
            return False
        state = json.loads(self.candidate_path.read_text())
        candidate, active = SignalModel(), self.load_active()
        if (not active or not candidate.load(state['path']) or not self.compatible(candidate)
                or state['active_version'] != active.trained_at):
            self.candidate_path.unlink()
            self.last_status = 'Discarded incompatible shadow candidate'
            return False
        latest = candles[-1]
        if latest['ts'] <= state['last_ts']:
            return False
        pending = state['pending']
        if pending and latest['ts'] >= pending['ts']:
            target = next((c for c in candles if c['ts'] == pending['ts']), None)
            if target:
                move = target['close'] - target['open']
                state['observed'] += 1
                state['candidate_wins'] += move * pending['candidate'] > 0
                state['active_wins'] += move * pending['active'] > 0
            state['pending'] = None
        state['last_ts'] = latest['ts']
        if state['observed'] >= self.cfg.shadow_min_samples:
            expectancy = state['candidate_wins'] / state['observed'] * (1 + self.cfg.payout_percent/100) - 1
            promoted = state['candidate_wins'] > state['active_wins'] and expectancy > 0
            if promoted:
                metrics = state['metrics']
                metrics.update(shadow_samples=state['observed'], shadow_wins=state['candidate_wins'],
                               shadow_active_wins=state['active_wins'], shadow_expectancy=expectancy)
                self.db.register_model(metrics, state['path'], note='holdout + forward shadow passed')
            self.candidate_path.unlink()
            self.last_status = 'Shadow candidate promoted' if promoted else 'Shadow candidate rejected'
            return promoted
        pc, pa = candidate.predict_proba(candles), active.predict_proba(candles)
        if pc is not None and pa is not None:
            state['pending'] = dict(ts=latest['ts'] + self.step,
                                    candidate=1 if pc >= .5 else -1, active=1 if pa >= .5 else -1)
        write_json(self.candidate_path, state)
        return False

    def maintenance(self):
        pruned = self.db.prune_candles(self.cfg.candle_retention_days)
        active = self.db.active_model()
        protected = {active['model_path']} if active else set()
        if self.candidate_path.exists():
            protected.add(json.loads(self.candidate_path.read_text())['path'])
        models = sorted(self.model_dir.glob('model_*.json'))
        removed = 0
        for old in models[:-5]:
            if str(old) not in protected:
                old.unlink()
                removed += 1
        return dict(candles_pruned=pruned, models_removed=removed)
