"""Local process heartbeat; does not certify market data or trading performance."""
import json
from pathlib import Path
import sys
import time
from .config import get_config


def healthy(state_dir, now=None):
    try:
        heartbeat = json.loads((Path(state_dir) / 'heartbeat.json').read_text())
        age = (time.time() if now is None else now) - heartbeat['updated_at']
        return 0 <= age < 180
    except (OSError, ValueError, KeyError, TypeError):
        return False


if __name__ == '__main__':
    sys.exit(0 if healthy(get_config().state_dir) else 1)
