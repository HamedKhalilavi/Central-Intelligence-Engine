"""Shared status payload for engines without an operational predictor."""

from datetime import datetime, timezone


def unavailable(name, detail):
    return {'engine': name, 'status': 'unavailable', 'timestamp': datetime.now(timezone.utc).isoformat(), 'signal': None, 'confidence': None, 'detail': detail}
